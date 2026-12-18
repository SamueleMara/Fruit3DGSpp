"""Shared four-class semantic head trained from ONE labelled reference (Phase III).

Model (the MVP named in the specification): a regularised linear residual
head on the frozen DINOv3 features, initialised at zero,

    l_x = l0_x + W f_x + b ,     P_x = softmax(l_x),     W [4, D], b [4]

where f_x is a unit feature (a reference token or a lifted Gaussian feature,
same frozen space) and l0_x = log P_prior(x) the zero-shot / prototype prior
(reasoning.semantic_classes). The same (W, b) is applied to tokens and to
Gaussians; there are no per-Gaussian free parameters and no coordinates, so a
Gaussian unseen in the reference can only change through its own feature.
Geometry, cameras, backbone and text encoder are frozen.

Losses (labels are label sets, features.reference_labels):
  token   L_tok = sum_t w_t [ -sum_s q_ts log sum_{c in s} P_tc ] / sum_t w_t,
          w_t = a_t * balance(dominant set of t) over training-block tokens.
  render  through the frozen full-contributor renderer (gaussian_renderer.
          render_feature_field, detach_geometry=True; differentiable in the
          per-Gaussian values), with k_i in {0, 1} the valid-feature indicator:
              S_c(p) = sum_i a_i(p) k_i P_ic,  K(p) = sum_i a_i(p) k_i,  A(p) = sum_i a_i(p),
              P_hat(p) = S(p) / K(p)  (probabilities are rendered, not logits),
          L_ref = sum_p w_p [ -log sum_{c in s(p)} P_hat_c(p) ] / sum_p w_p over ELIGIBLE
          pixels: valid annotation and K(p) >= min_known_mass. Eligibility depends
          only on geometry / support (K does not depend on the head), never on
          predictions. A - K (unknown mass) and uncovered labelled pixels are
          reported; nothing is supervised outside eligible support.
  prior   L_prior = mean KL(P_prior || P) over a seeded sample of Gaussians that
          are invisible in the reference view and confidently classified by the
          prior (max P_prior >= prior_min_confidence): keeps text / prototype
          knowledge where the reference says nothing.
  total   L = l_tok L_tok + l_ref L_ref + l_prior L_prior + l_reg (||W||^2 + ||b||^2).
Token and render losses observe the SAME annotation (correlated, not two
independent labels).

Selection: the reference image is cut into blocks x blocks spatial blocks;
every val_every-th block (row-major) is a validation block. Training uses the
other blocks' tokens / pixels; the validation loss on the held-back blocks
selects the step (deterministic early stopping, patience in evaluations). This
is selection inside ONE annotated image, not held-out scene validation.
"""

import numpy as np


def _torch():
    import torch
    return torch


def build_head(dim, n_classes, device):
    """Zero-initialised (W [C, D], b [C]) leaf tensors."""
    torch = _torch()
    W = torch.zeros((n_classes, dim), device=device, requires_grad=True)
    b = torch.zeros((n_classes,), device=device, requires_grad=True)
    return W, b


def head_logits(feats, prior_logits, W, b):
    """l = l0 + f W^T + b (torch)."""
    return prior_logits + feats.float() @ W.t() + b


def set_log_likelihood(P, M):
    """[n, S] log sum_{c in s} P_c for every label set (M [S, C] 0/1, torch)."""
    torch = _torch()
    return torch.log((P @ M.t()).clamp_min(1e-12))


def token_loss(logits, q, weight, M):
    """Soft-label set loss over tokens: sum_t w_t (-sum_s q_ts log P(s)) / sum_t w_t (torch scalar)."""
    torch = _torch()
    ll = set_log_likelihood(torch.softmax(logits, dim=1), M)
    per = -(q * ll).sum(dim=1)
    return (weight * per).sum() / weight.sum().clamp_min(1e-12)


def render_class_mass(camera, gaussians, pipe, P, known):
    """(S [C, H, W], K [H, W], A [H, W]) rendered with the frozen renderer (differentiable in P).

    Args:
        P: [N, C] torch per-Gaussian class probabilities (rows of unknown Gaussians are ignored).
        known: [N] torch float 0/1 (valid-feature indicator k_i).
    """
    torch = _torch()
    from gaussian_renderer import render_feature_field
    k = known.float().reshape(-1, 1)
    x = torch.cat([P * k, k, torch.ones_like(k)], dim=1)
    out = render_feature_field(camera, gaussians, pipe, x, detach_geometry=True)["render"]
    C = P.shape[1]
    return out[:C], out[C], out[C + 1]


def render_loss(S, K, set_idx, M, weight):
    """sum_p w_p (-log sum_{c in s(p)} S_c / K) / sum_p w_p over pixels with weight > 0 (torch)."""
    torch = _torch()
    sel = weight > 0
    if not bool(sel.any()):
        return S.sum() * 0.0
    Ph = S[:, sel].t() / K[sel].clamp_min(1e-12)[:, None]                  # [n, C]
    ll = torch.log((Ph @ M.t()).clamp_min(1e-12))                          # [n, S]
    per = -ll.gather(1, set_idx[sel].long()[:, None])[:, 0]
    w = weight[sel]
    return (w * per).sum() / w.sum()


def balance_weights(dominant_set, n_sets, max_ratio):
    """Per-element class-imbalance weight min(max_ratio, max(1/max_ratio, n / (S' n_s))).

    dominant_set: [n] int label-set index (-1 = none: weight 0). S' = number of
    sets present. Bounded so a tiny class cannot dominate.
    """
    d = np.asarray(dominant_set)
    counts = np.bincount(d[d >= 0], minlength=n_sets).astype(np.float64)
    present = max(int((counts > 0).sum()), 1)
    w_set = np.where(counts > 0, counts.sum() / (present * np.maximum(counts, 1)), 0.0)
    w_set = np.clip(w_set, 1.0 / max_ratio, max_ratio)
    return np.where(d >= 0, w_set[np.maximum(d, 0)], 0.0)


def spatial_blocks(H, W, blocks, val_every):
    """(block id [H, W], validation [H, W] bool): blocks x blocks grid, every val_every-th block validation.

    val_every 0 = no validation block.
    """
    by = np.minimum((np.arange(H) * blocks) // max(H, 1), blocks - 1)
    bx = np.minimum((np.arange(W) * blocks) // max(W, 1), blocks - 1)
    bid = by[:, None] * blocks + bx[None, :]
    val = (bid % val_every == 0) if val_every > 0 else np.zeros((H, W), bool)
    return bid, val


def token_blocks(grid, H, W, blocks, val_every):
    """[T] validation flag of every token: the block of its footprint centre (original pixels)."""
    _, val = spatial_blocks(H, W, blocks, val_every)
    r = (np.arange(grid.grid_h) + 0.5) * grid.patch
    c = (np.arange(grid.grid_w) + 0.5) * grid.patch
    # token centres in original-image pixels (inverse of the resize; padding ignored by validity)
    y = np.clip(((r - grid.pad_top) / grid.scale_y).astype(np.int64), 0, H - 1)
    x = np.clip(((c - grid.pad_left) / grid.scale_x).astype(np.int64), 0, W - 1)
    return val[y][:, x].reshape(-1)


def kl_prior(P_prior, logits):
    """mean_i KL(P_prior_i || softmax(logits_i)) (torch)."""
    torch = _torch()
    logp = torch.log_softmax(logits, dim=1)
    return (P_prior * (torch.log(P_prior.clamp_min(1e-12)) - logp)).sum(dim=1).mean()


def train_semantic_head(data, hc, seed, log=print):
    """Train (W, b) with the configured losses; deterministic early stopping on validation blocks.

    Args:
        data: dict of torch tensors / callables:
            tok_feat [T, D], tok_prior [T, C] (log prior), tok_q [T, S], tok_w [T] (training weight),
            tok_w_val [T] (validation weight), M [S, C];
            render (optional): dict camera, gaussians, pipe, g_idx [n] (Gaussians visible in the
            reference), g_feat [n, D], g_prior [n, C], known [N] float, set_idx [H, W],
            w_train [H, W], w_val [H, W];
            prior (optional): g_feat [m, D], g_prior [m, C] (log), P_prior [m, C].
        hc: semantic_field.head config.
        seed: execution seed.

    Returns:
        dict W, b (numpy, selected step), history list, best (step, val loss), trainable_parameters.
    """
    torch = _torch()
    torch.manual_seed(int(seed))
    dev = data["tok_feat"].device
    D, C = data["tok_feat"].shape[1], data["tok_prior"].shape[1]
    W, b = build_head(D, C, dev)
    opt = torch.optim.Adam([W, b], lr=float(hc["lr"]))
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    rd, pr = data.get("render"), data.get("prior")
    N_render = None if rd is None else int(rd["known"].shape[0])

    def losses(val):
        out = {}
        lt = head_logits(data["tok_feat"], data["tok_prior"], W, b)
        w = data["tok_w_val"] if val else data["tok_w"]
        out["token"] = token_loss(lt, data["tok_q"], w, data["M"]) if float(w.sum()) > 0 else lt.sum() * 0
        if rd is not None and hc["lambda_render"] > 0:
            lg = head_logits(rd["g_feat"], rd["g_prior"], W, b)
            Pfull = torch.zeros((N_render, C), device=dev)
            Pfull = Pfull.index_put((rd["g_idx"],), torch.softmax(lg, dim=1))
            S, K, _ = render_class_mass(rd["camera"], rd["gaussians"], rd["pipe"], Pfull, rd["known"])
            out["render"] = render_loss(S, K, rd["set_idx"], data["M"], rd["w_val"] if val else rd["w_train"])
        if pr is not None and hc["lambda_prior"] > 0 and not val:
            m = pr["g_feat"].shape[0]
            pick = torch.randperm(m, generator=gen)[:int(hc["prior_batch"])].to(dev)
            out["prior"] = kl_prior(pr["P_prior"][pick], head_logits(pr["g_feat"][pick], pr["g_prior"][pick], W, b))
        return out

    def total(parts, reg=True):
        t = hc["lambda_token"] * parts["token"]
        if "render" in parts:
            t = t + hc["lambda_render"] * parts["render"]
        if "prior" in parts:
            t = t + hc["lambda_prior"] * parts["prior"]
        if reg:
            t = t + hc["lambda_reg"] * ((W ** 2).sum() + (b ** 2).sum())
        return t

    hist = []
    best = {"step": 0, "val": None}
    best_state = (W.detach().clone(), b.detach().clone())
    bad = 0
    for step in range(int(hc["steps"]) + 1):
        if step % int(hc["eval_every"]) == 0 or step == int(hc["steps"]):
            with torch.no_grad():
                vp = losses(val=True)
                v = float(total(vp, reg=False))
            rec = {"step": step, "val_total": v, **{"val_" + k: float(x) for k, x in vp.items()}}
            if best["val"] is None or v < best["val"] - 1e-9:
                best = {"step": step, "val": v}
                best_state = (W.detach().clone(), b.detach().clone())
                bad = 0
            else:
                bad += 1
            hist.append(rec)
            log("[semantic-fit] step {}: val {:.5f} ({})".format(step, v, ", ".join(
                "{} {:.4f}".format(k, float(x)) for k, x in vp.items())))
            if bad >= int(hc["patience"]) or step == int(hc["steps"]):
                break
        opt.zero_grad()
        parts = losses(val=False)
        loss = total(parts)
        loss.backward()
        if not (torch.isfinite(W.grad).all() and torch.isfinite(b.grad).all()):
            raise FloatingPointError("non-finite head gradient at step {}".format(step))
        opt.step()
        if step % int(hc["eval_every"]) == 0:
            hist[-1].update(train_total=float(loss.detach()),
                            **{"train_" + k: float(x.detach()) for k, x in parts.items()},
                            grad_norm=float(torch.sqrt((W.grad ** 2).sum() + (b.grad ** 2).sum())))
    W_, b_ = best_state
    return {"W": W_.cpu().numpy(), "b": b_.cpu().numpy(), "history": hist, "best": best,
            "trainable_parameters": int(W.numel() + b.numel())}


def apply_head(feats, prior_logits, W, b, chunk=200000):
    """numpy logits l0 + f W^T + b in chunks ([n, C] float64)."""
    out = np.empty(prior_logits.shape, np.float64)
    for s in range(0, len(feats), chunk):
        out[s:s + chunk] = prior_logits[s:s + chunk] + np.asarray(feats[s:s + chunk], np.float64) @ W.T.astype(
            np.float64) + b
    return out
