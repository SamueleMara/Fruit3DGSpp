"""Stage D: feature-only optimisation of a lifted field (frozen geometry).

Per-Gaussian unit features f_i = u_i / ||u_i|| are optimised so that their
rendering matches the 2D tokens. With the full-contributor weights beta,
for every valid token t with footprint P_t (the render pixels associated
with t, fruit3dgspp.features.grid.pixel_token_index):

    N_t = sum_{p in P_t} sum_i beta_i(p) f_i          (numerator, [D])
    Z_t = sum_{p in P_t} sum_i beta_i(p)              (coverage)
    F^_t = N_t / (Z_t + eps)
    m_t = [token valid] * [Z_t / |P_t| >= min_coverage]
    L = sum_t m_t (1 - cos(F^_t, F_t)) / (sum_t m_t + eps)
        + anchor_weight * mean_{valid i} (1 - cos(f_i, f_i^(0)))   (anchor to the initial lift)

i.e. numerator and denominator are pooled over the token footprint BEFORE
normalisation, the same patch-area convention as the lift.

Exact gradient without materialising [H, W, K, D]: the render is linear in
f, so dL/df_i = sum_t (dL/dN_t) * sum_{p in P_t} beta_i(p)
            = transpose_render(G) with G(p) = dL/dN_{t(p)},
computed channel-chunk by channel-chunk with the same renderer transpose
as the lift. dL/dN_t comes from autograd on the small [T, D] token tensor.
The gradient w.r.t. u follows from the normalisation:
dL/du_i = (I - f_i f_i^T) dL/df_i / ||u_i||.

Only the [N, D] feature parameters are optimised (Adam). Geometry, opacity,
cameras and encoders receive no gradient (detach_geometry=True; no camera
tensor is a parameter). Gaussians invalid in the input field are never
updated and stay invalid. A fixed validation split (every val_every-th
camera in name order) is never used for gradients; its loss selects the
best epoch. For that comparison to be fair the initial field must be lifted
from the TRAINING views only (pipeline.stage_optimize does this); epoch 0 is
then the direct-lift baseline on the held-out views. Because the geometry was reconstructed from ALL RGB frames, this
is held-out FEATURE SUPERVISION, not unseen-view reconstruction.
"""

import copy
import time

import numpy as np

EPS = 1e-6


def _token_setup(camera, fmap):
    """Pixel->token map (CUDA, -1 invalid), footprint sizes, targets, token validity."""
    import torch
    from fruit3dgspp.features.grid import pixel_token_index
    H, W = int(camera.image_height), int(camera.image_width)
    tok = pixel_token_index(fmap.grid, H, W).reshape(-1)
    tv = np.asarray(fmap.valid).reshape(-1)
    ok = tok >= 0
    ok[ok] &= tv[tok[ok]]
    T = fmap.grid.grid_h * fmap.grid.grid_w
    tok = np.where(ok, tok, -1)
    footprint = np.bincount(tok[ok], minlength=T).astype(np.float32)
    F = torch.nn.functional.normalize(torch.from_numpy(
        np.asarray(fmap.features, dtype=np.float32).reshape(T, -1)).cuda(), dim=-1)
    return torch.from_numpy(tok).cuda(), torch.from_numpy(footprint).cuda(), F


def token_render(camera, gaussians, pipe, features, tok, n_tokens, channel_chunk=64):
    """Patch-pooled render of a per-Gaussian field.

    Args:
        features: [N, D] torch tensor (any device; chunks are moved to CUDA).
        tok: [H*W] CUDA int64 pixel->token map (-1 = not associated).
        n_tokens: number of tokens T.

    Returns:
        (N_t [T, D] CUDA float32, Z_t [T] CUDA float32).
    """
    import torch
    from gaussian_renderer import render_feature_field
    N, D = features.shape
    use = tok >= 0
    t = tok[use]
    Nt = torch.zeros((n_tokens, D), device="cuda")
    with torch.no_grad():
        ones = torch.ones((N, 1), device="cuda")
        A = render_feature_field(camera, gaussians, pipe, ones, detach_geometry=True)["render"].reshape(-1)
        Zt = torch.zeros(n_tokens, device="cuda").index_add_(0, t, A[use])
        for c0 in range(0, D, channel_chunk):
            c1 = min(D, c0 + channel_chunk)
            x = features[:, c0:c1].to("cuda", dtype=torch.float32).contiguous()
            out = render_feature_field(camera, gaussians, pipe, x, detach_geometry=True)["render"]
            Nt[:, c0:c1].index_add_(0, t, out.reshape(c1 - c0, -1)[:, use].t())
    return Nt, Zt


def token_loss(Nt, Zt, F, footprint, min_coverage):
    """Masked mean (1 - cos) between pooled renders and targets.

    Returns (loss tensor, mask [T] bool, mean cos over masked tokens).
    """
    import torch
    mask = (footprint > 0) & (Zt / footprint.clamp(min=1) >= min_coverage)
    Fh = Nt / (Zt[:, None] + EPS)
    cos = torch.nn.functional.cosine_similarity(Fh, F, dim=-1, eps=1e-8)
    m = mask.float()
    loss = (m * (1 - cos)).sum() / (m.sum() + EPS)
    mc = float(cos[mask].mean().item()) if mask.any() else float("nan")
    return loss, mask, mc


def view_loss_and_grad(camera, gaussians, pipe, f_unit, fmap, min_coverage, channel_chunk=64, need_grad=True):
    """Loss of one view and its exact gradient w.r.t. the unit features.

    Args:
        f_unit: [N, D] torch float32 unit features (any device).

    Returns:
        (loss float, grad [N, D] CUDA float32 or None, stats dict).
    """
    import torch
    from fruit3dgspp.features.lifting import transpose_render
    tok, footprint, F = _token_setup(camera, fmap)
    T = F.shape[0]
    Nt, Zt = token_render(camera, gaussians, pipe, f_unit, tok, T, channel_chunk)
    Nt = Nt.requires_grad_(True)
    loss, mask, mean_cos = token_loss(Nt, Zt, F, footprint, min_coverage)
    stats = {"image_name": camera.image_name, "supervised_tokens": int(mask.sum().item()), "mean_cos": mean_cos}
    if not need_grad or not mask.any():
        return float(loss.item()), None, stats
    (gN,) = torch.autograd.grad(loss, Nt)                       # [T, D]
    H, W = int(camera.image_height), int(camera.image_width)
    use = tok >= 0
    N, D = f_unit.shape
    grad = torch.zeros((N, D), device="cuda")
    for c0 in range(0, D, channel_chunk):
        c1 = min(D, c0 + channel_chunk)
        G = torch.zeros((c1 - c0, H * W), device="cuda")
        G[:, use] = gN[tok[use], c0:c1].t()
        grad[:, c0:c1] = transpose_render(camera, gaussians, pipe, G.reshape(c1 - c0, H, W))
    return float(loss.item()), grad, stats


def split_views(cameras, val_every):
    """(train, val) camera lists: every val_every-th camera (name order) is validation."""
    if val_every <= 0:
        return list(cameras), []
    train = [c for k, c in enumerate(cameras) if (k + 1) % val_every != 0]
    val = [c for k, c in enumerate(cameras) if (k + 1) % val_every == 0]
    return train, val


def optimize_field(cameras, gaussians, field, feature_maps, cfg, log=print):
    """Run Stage D on a direct-lift field.

    Args:
        cameras: ordered camera list.
        gaussians: frozen GaussianModel.
        field: GaussianFeatureField (direct lift) used as initialisation.
        feature_maps: callable image_name -> FeatureMap (the cached 2D tokens).
        cfg: resolved configuration (optimize, lifting sections).

    Returns:
        (optimised GaussianFeatureField, history dict).
    """
    import torch
    from fruit3dgspp.contracts import GaussianFeatureField
    from fruit3dgspp.features.lifting import default_pipe
    oc, lc = cfg["optimize"], cfg["lifting"]
    torch.manual_seed(cfg["execution"]["seed"])
    pipe = default_pipe()
    dev = oc["param_device"]
    valid = torch.from_numpy(field.valid.astype(bool))
    f0 = torch.from_numpy(np.asarray(field.features, dtype=np.float32)).to(dev)
    u = f0.clone().requires_grad_(False)
    vmask = valid.to(dev)
    n_valid = max(int(valid.sum()), 1)
    adam = torch.optim.Adam([u.requires_grad_(True)], lr=oc["lr"])
    train, val = split_views(cameras, oc["val_every"])
    rng = np.random.default_rng(cfg["execution"]["seed"])
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()

    def unit(x):
        n = x.norm(dim=1, keepdim=True)
        return torch.where(n > 0, x / n.clamp(min=1e-12), x)

    def val_loss():
        if not val:
            return None, []
        f = unit(u.detach())
        ls, st = [], []
        for cam in val:
            l, _, s = view_loss_and_grad(cam, gaussians, pipe, f, feature_maps(cam.image_name), oc["min_coverage"],
                                         lc["channel_chunk"], need_grad=False)
            ls.append(l)
            st.append(s)
        return float(np.mean(ls)), st

    v0, vst0 = val_loss()
    with torch.no_grad():
        f_init = unit(u.detach())
        tl0 = [view_loss_and_grad(cam, gaussians, pipe, f_init, feature_maps(cam.image_name), oc["min_coverage"],
                                  lc["channel_chunk"], need_grad=False)[0] for cam in train]
    history = {"train_views": [c.image_name for c in train], "val_views": [c.image_name for c in val],
               "protocol": "held-out feature supervision (geometry was reconstructed from all RGB frames)",
               "init_protocol": field.meta.get("lift_views", "all views"),
               "epochs": [{"epoch": 0, "val_loss": v0, "val_views": vst0,
                           "train_loss": float(np.mean(tl0)) if tl0 else None}],
               "anchor_weight": oc["anchor_weight"], "lr": oc["lr"], "min_coverage": oc["min_coverage"]}
    best = (v0 if v0 is not None else float("inf"), 0, None)
    log("[optimize] epoch 0: train loss {} val loss {}".format(history["epochs"][0]["train_loss"], v0))
    for ep in range(1, int(oc["epochs"]) + 1):
        order = rng.permutation(len(train))
        tl = []
        for k in order:
            cam = train[k]
            with torch.no_grad():
                nrm = u.norm(dim=1, keepdim=True).clamp(min=1e-12)
                f = u / nrm
            loss, g, _ = view_loss_and_grad(cam, gaussians, pipe, f, feature_maps(cam.image_name),
                                            oc["min_coverage"], lc["channel_chunk"])
            if g is None:
                continue
            g = g.to(dev)
            if oc["anchor_weight"] > 0:
                # d/df of anchor_weight * mean_valid (1 - f . f0) (f0 unit rows, zero when invalid)
                g = g - oc["anchor_weight"] * f0 / n_valid
                loss += float(oc["anchor_weight"] * (1.0 - (f * f0).sum(dim=1))[vmask].sum().item() / n_valid)
            # through the normalisation: (I - f f^T) g / ||u||
            g = (g - (g * f).sum(dim=1, keepdim=True) * f) / nrm
            g[~vmask] = 0.0
            if not torch.isfinite(g).all():
                raise FloatingPointError("non-finite feature gradient in view {}".format(cam.image_name))
            adam.zero_grad()
            u.grad = g
            adam.step()
            with torch.no_grad():
                u[~vmask] = 0.0
            tl.append(loss)
        v, vst = val_loss()
        rec = {"epoch": ep, "train_loss": float(np.mean(tl)) if tl else None, "val_loss": v, "val_views": vst}
        history["epochs"].append(rec)
        log("[optimize] epoch {}: train loss {:.5f} val loss {}".format(ep, rec["train_loss"] or float("nan"), v))
        if v is not None and v < best[0]:
            best = (v, ep, unit(u.detach()).cpu().clone())
    if val:
        history["selected_epoch"] = best[1]
        final = best[2] if best[2] is not None else unit(f0).cpu()
    else:
        history["selected_epoch"] = int(oc["epochs"])
        final = unit(u.detach()).cpu()
    feats = final.numpy().astype(np.float32)
    feats[~field.valid] = 0.0
    history.update(seconds=time.time() - t0, peak_gpu_mb=torch.cuda.max_memory_allocated() / 2 ** 20)
    meta = copy.deepcopy(field.meta)
    meta.update(optimized=True, optimization={k: v for k, v in history.items() if k != "epochs"})
    out = GaussianFeatureField(features=feats, support=field.support, n_views=field.n_views,
                               dispersion=field.dispersion, valid=field.valid, space_id=field.space_id,
                               geometry_hash=field.geometry_hash, camera_hash=field.camera_hash, meta=meta,
                               best_view=field.best_view)
    return out, history
