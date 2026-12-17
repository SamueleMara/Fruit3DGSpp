"""Query-independent feature-field training (spec M4, phases F2-F4).

F2  feature-only distillation of the visual field through the cached sparse
    patch contributions A (no renderer needed):
        F^_kq = sum_i A_kqi f_i ,  L_V = sum_kq u_kq (1 - cos(F^_kq, F_kq)) / sum u_kq
    u_kq = [token valid] [b_kq / area_kq >= min_coverage]; the same quantity as
    Stage D's renderer path (features.optimize), tested equal. Plus the anchor
    anchor_weight * mean(1 - cos(f_i, f_i^0)) over the view's supported rows.
    Parameters: u (f = u / ||u||) of supported rows only; invalid rows stay 0.
    Held-out views: every val_every-th camera; the initial field is the EXACT
    lift of the training views computed from A, so epoch 0 is the direct-lift
    baseline on unseen feature supervision (geometry saw all RGB frames).
F3  shared projector on view observations: anchors (i, k), positives other
    reliable views (i, l != k), negatives reliable views of BOUNDARY- partners
    j of i; nothing else (no random negatives, unknowns ignored).
F4  + Gaussian-level loss on e_i with LOCAL+/FRAGMENT+ positives and BOUNDARY-
    negatives from the immutable pair table (training split only).
The visual field is detached from the instance losses (it is not a
parameter of F3/F4); language features are never touched.
"""

import hashlib
import json
import os
import time

import numpy as np

from fruit3dgspp.io import write_json


# ------------------------------------------------------------------ F2: sparse distillation

def token_targets(fmap_features):
    """[T, D] unit float32 CUDA tokens of a cached map."""
    import torch
    D = fmap_features.shape[-1]
    return torch.nn.functional.normalize(torch.from_numpy(
        np.asarray(fmap_features, np.float32).reshape(-1, D)).cuda(), dim=1)


def sparse_view_loss(contrib, F_tok, f_rows, local, min_coverage):
    """Masked token cosine loss of one view through A.

    Args:
        contrib: sparse A (token, gaussian, value, b, area).
        F_tok: [T, D] unit targets (CUDA).
        f_rows: [n, D] unit features of the view's Gaussians (CUDA, may require grad).
        local: [N] int64 map Gaussian id -> row of f_rows (-1 outside).

    Returns:
        (loss tensor, supervised token count).
    """
    import torch
    from fruit3dgspp.features.patch_contributions import weighted_row_sum
    q = torch.from_numpy(contrib["token"]).long().cuda()
    gi = torch.from_numpy(local[contrib["gaussian"]]).cuda()
    a = torch.from_numpy(contrib["value"]).cuda()
    T = F_tok.shape[0]
    Nt = weighted_row_sum(T, q, a, f_rows, gi)              # bounded chunks, differentiable in f_rows
    b = torch.from_numpy(contrib["b"]).float().cuda()
    area = torch.from_numpy(contrib["area"]).float().cuda()
    m = (area > 0) & (b / area.clamp(min=1e-12) >= min_coverage)
    if not bool(m.any()):
        return f_rows.sum() * 0.0, 0
    cos = torch.nn.functional.cosine_similarity(Nt[m], F_tok[m], dim=1, eps=1e-12)
    return (1.0 - cos).mean(), int(m.sum().item())


def exact_lift_from_contributions(obs, feature_maps, views, num_gaussians, dim):
    """Direct pixel-weighted lift over `views` from the stored A (exact; float64 Z).

    Returns (features [N, D] unit float32, Z [N] float64).
    """
    import torch
    from fruit3dgspp.features.patch_contributions import weighted_row_sum
    S = torch.zeros((num_gaussians, dim), dtype=torch.float32)
    Z = np.zeros(num_gaussians)
    for k in views:
        c = obs.contributions(k)
        F = token_targets(feature_maps(obs.views[k]))
        ids, inv = np.unique(c["gaussian"], return_inverse=True)
        acc = weighted_row_sum(ids.size, torch.from_numpy(inv).cuda(), torch.from_numpy(c["value"]).cuda(), F,
                               torch.from_numpy(c["token"]).long().cuda())
        S[torch.from_numpy(ids)] += acc.cpu()
        Z[ids] += np.bincount(inv, weights=c["value"].astype(np.float64), minlength=ids.size)
    f = torch.nn.functional.normalize(S, dim=1).numpy()
    return f, Z


def distill_visual(obs, feature_maps, valid, cfg, log=print):
    """F2 on one visual space (see module docstring).

    Args:
        obs: Observations of the space (provides A per view and view names).
        feature_maps: callable image_name -> [gh, gw, D] tokens.
        valid: [N] bool supported Gaussians (from the direct lift over all views).

    Returns:
        (features [N, D] unit float32 of the selected epoch, history dict).
    """
    import torch
    from fruit3dgspp.features.optimize import split_views
    tc, oc = cfg["training"], cfg["optimize"]
    torch.manual_seed(cfg["execution"]["seed"])
    rng = np.random.default_rng(cfg["execution"]["seed"])
    views = list(range(len(obs.views)))
    train, val = split_views(views, oc["val_every"])
    N = obs.num_gaussians
    D = feature_maps(obs.views[0]).shape[-1]
    f0, Z0 = exact_lift_from_contributions(obs, feature_maps, train, N, D)
    sup = valid & (Z0 > 0)
    f0[~sup] = 0.0
    u = torch.from_numpy(f0.copy())
    f0_t = torch.from_numpy(f0)
    adam = torch.optim.Adam([u.requires_grad_(True)], lr=tc["feature_lr"])
    sup_t = torch.from_numpy(sup)
    t0 = time.time()

    def run_view(k, train_step):
        c = obs.contributions(k)
        rows = np.unique(c["gaussian"])
        rows = rows[sup[rows]]
        keep = np.isin(c["gaussian"], rows)
        c = {**c, "token": c["token"][keep], "gaussian": c["gaussian"][keep], "value": c["value"][keep]}
        local = np.full(N, -1, np.int64)
        local[rows] = np.arange(rows.size)
        sub = u.detach()[torch.from_numpy(rows)].cuda().requires_grad_(train_step)
        f = torch.nn.functional.normalize(sub, dim=1)
        loss, nt = sparse_view_loss(c, token_targets(feature_maps(obs.views[k])), f, local,
                                    float(oc["min_coverage"]))
        if not train_step:
            return float(loss.item()), nt
        # row-wise dot products as a batched matmul: no [n, D] product tensor
        f0r = f0_t[torch.from_numpy(rows)].cuda()
        anchor = (1.0 - torch.bmm(f.unsqueeze(1), f0r.unsqueeze(2)).reshape(-1)).mean()
        del f0r
        total = loss + float(oc["anchor_weight"]) * anchor
        total.backward()
        g = torch.zeros_like(u)
        g[torch.from_numpy(rows)] = sub.grad.cpu()
        g[~sup_t] = 0.0
        if not torch.isfinite(g).all():
            raise FloatingPointError("non-finite distillation gradient in view {}".format(obs.views[k]))
        adam.zero_grad()
        u.grad = g
        adam.step()
        with torch.no_grad():
            u[~sup_t] = 0.0
        return float(loss.item()), nt

    def evaluate(vs):
        r = [run_view(k, False) for k in vs]
        return float(np.mean([x for x, _ in r])) if r else None

    hist = {"train_views": [obs.views[k] for k in train], "val_views": [obs.views[k] for k in val],
            "protocol": "held-out feature supervision; init = exact lift of the training views (from A); "
                        "geometry was reconstructed from all RGB frames",
            "epochs": [{"epoch": 0, "train_loss": evaluate(train), "val_loss": evaluate(val)}],
            "lr": tc["feature_lr"], "anchor_weight": oc["anchor_weight"], "min_coverage": oc["min_coverage"],
            "supported_rows": int(sup.sum())}
    best = (hist["epochs"][0]["val_loss"] if val else float("inf"), 0, f0.copy())
    log("[distill] epoch 0: {}".format(hist["epochs"][0]))
    for ep in range(1, int(tc["distill_epochs"]) + 1):
        tl = [run_view(int(k), True)[0] for k in rng.permutation(train)]
        rec = {"epoch": ep, "train_loss_during": float(np.mean(tl)), "val_loss": evaluate(val)}
        hist["epochs"].append(rec)
        log("[distill] epoch {}: {}".format(ep, rec))
        if val and rec["val_loss"] < best[0]:
            best = (rec["val_loss"], ep, torch.nn.functional.normalize(u.detach(), dim=1).numpy().copy())
    if not val:
        best = (None, int(tc["distill_epochs"]), torch.nn.functional.normalize(u.detach(), dim=1).numpy().copy())
    feats = best[2]
    feats[~sup] = 0.0
    hist.update(selected_epoch=best[1], seconds=time.time() - t0,
                peak_gpu_mb=torch.cuda.max_memory_allocated() / 2 ** 20)
    return feats.astype(np.float32), hist


# ------------------------------------------------------------------ F3 / F4: projector

def pair_csr(n, i, j):
    """Symmetric adjacency lists (offsets [n+1], neighbours) of pairs (i, j)."""
    a = np.concatenate([i, j])
    b = np.concatenate([j, i])
    order = np.argsort(a, kind="stable")
    off = np.zeros(n + 1, np.int64)
    np.add.at(off, a + 1, 1)
    return np.cumsum(off), b[order]


def _sample_from(off, nb, rows, kmax, rng, allowed=None):
    """Up to kmax neighbours (no replacement) of every row; returns ([n, kmax] ids, mask)."""
    out = np.zeros((len(rows), kmax), np.int64)
    mask = np.zeros((len(rows), kmax), bool)
    for r, i in enumerate(rows):
        cand = nb[off[i]:off[i + 1]]
        if allowed is not None:
            cand = cand[allowed[cand]]
        if cand.size == 0:
            continue
        pick = rng.choice(cand, min(kmax, cand.size), replace=False)
        out[r, :pick.size] = pick
        mask[r, :pick.size] = True
    return out, mask


class ProjectorTrainer:
    """F3 / F4 training of the shared projector on fixed inputs and an immutable pair table."""

    def __init__(self, field_blocks, valid_blocks, gamma, obs, pairs, cfg, log=print):
        import torch
        self.tc = cfg["training"]
        self.seed = int(cfg["execution"]["seed"])
        self.rng = np.random.default_rng(self.seed)
        self.blocks, self.vblocks, self.gamma, self.obs, self.log = field_blocks, valid_blocks, gamma, obs, log
        self.N = len(gamma)
        self.valid = valid_blocks[0]
        tr = ~pairs["diagnostic"]
        pos = (pairs["sign"] > 0) & tr
        neg = (pairs["sign"] < 0) & tr
        self.pos = pair_csr(self.N, pairs["i"][pos], pairs["j"][pos])
        self.neg = pair_csr(self.N, pairs["i"][neg], pairs["j"][neg])
        self.diag = {"pos": (pairs["i"][(pairs["sign"] > 0) & ~tr], pairs["j"][(pairs["sign"] > 0) & ~tr]),
                     "neg": (pairs["i"][(pairs["sign"] < 0) & ~tr], pairs["j"][(pairs["sign"] < 0) & ~tr])}
        in_dim = sum(b.shape[1] + 1 for b in field_blocks) + gamma.shape[1]
        from fruit3dgspp.features.instance_projector import make_projector
        self.model = make_projector(in_dim, int(self.tc["projector_hidden"]), int(self.tc["instance_dim"]),
                                    self.seed).cuda()
        self.init_state = {k: v.clone() for k, v in self.model.state_dict().items()}
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=float(self.tc["projector_lr"]),
                                     weight_decay=float(self.tc["projector_weight_decay"]))
        n_obs = obs.count() if obs is not None else np.zeros(self.N, np.int64)
        self.n_obs = n_obs
        has_neg = np.diff(self.neg[0]) > 0
        has_pos = np.diff(self.pos[0]) > 0
        neg_with_obs = np.zeros(self.N, bool)
        for i in np.nonzero(has_neg)[0]:
            neg_with_obs[i] = (n_obs[self.neg[1][self.neg[0][i]:self.neg[0][i + 1]]] > 0).any()
        self.view_anchors = np.nonzero(self.valid & (n_obs >= 2) & neg_with_obs)[0]
        self.inst_anchors = np.nonzero(self.valid & has_pos & has_neg)[0]
        self.history = {"view_anchor_gaussians": int(self.view_anchors.size),
                        "instance_anchor_gaussians": int(self.inst_anchors.size), "steps": []}

    # -- inputs
    def field_x(self, rows):
        from fruit3dgspp.features.instance_projector import field_inputs
        import torch
        return torch.from_numpy(field_inputs(self.blocks, self.vblocks, self.gamma, rows)).cuda()

    def obs_x(self, gauss, view, row):
        """Observation inputs: global-scale observation vector; other scales use the field
        block of the Gaussian with its flag (observations are stored for the global scale)."""
        import torch
        from fruit3dgspp.features.instance_projector import observation_inputs
        X = self.obs.features(view, row)
        blocks, flags = [X], [np.ones(len(gauss), bool)]
        for F, V in zip(self.blocks[1:], self.vblocks[1:]):
            blocks.append(F[gauss])
            flags.append(V[gauss])
        return torch.from_numpy(observation_inputs(blocks, self.gamma, gauss, flags)).cuda()

    def _random_obs(self, gauss, exclude_view=None):
        """One random retained observation (view, row) per Gaussian (-1 when none)."""
        v = np.full(len(gauss), -1, np.int64)
        r = np.full(len(gauss), -1, np.int64)
        for n, i in enumerate(gauss):
            vv, rr = self.obs.of(int(i))
            if exclude_view is not None:
                keep = vv != exclude_view[n]
                vv, rr = vv[keep], rr[keep]
            if vv.size:
                k = self.rng.integers(vv.size)
                v[n], r[n] = vv[k], rr[k]
        return v, r

    # -- losses
    def view_batch_loss(self):
        """F3 loss on a fresh batch of observation anchors."""
        import torch
        from fruit3dgspp.reasoning.contrastive import multi_positive_infonce
        tc = self.tc
        A = min(int(tc["anchors_per_batch"]), self.view_anchors.size)
        gi = self.rng.choice(self.view_anchors, A, replace=False)
        va, ra = self._random_obs(gi)
        P, M = int(tc["max_positives"]), int(tc["max_negatives"])
        pv = np.full((A, P), -1)
        pr = np.full((A, P), -1)
        for n, i in enumerate(gi):
            vv, rr = self.obs.of(int(i))
            keep = vv != va[n]
            vv, rr = vv[keep], rr[keep]
            pick = self.rng.choice(vv.size, min(P, vv.size), replace=False)
            pv[n, :pick.size], pr[n, :pick.size] = vv[pick], rr[pick]
        negs, nmask = _sample_from(*self.neg, gi, M, self.rng, allowed=self.n_obs > 0)
        nv, nr = self._random_obs(negs.reshape(-1))
        nmask &= (nv >= 0).reshape(A, M)
        za = self.model(self.obs_x(gi, va, ra))
        pm = pv >= 0
        zp = torch.zeros((A, P, za.shape[1]), device="cuda")
        if pm.any():
            zp[torch.from_numpy(pm).cuda()] = self.model(self.obs_x(np.repeat(gi, P)[pm.reshape(-1)],
                                                                    pv[pm], pr[pm]))
        zn = torch.zeros((A, M, za.shape[1]), device="cuda")
        if nmask.any():
            zn[torch.from_numpy(nmask).cuda()] = self.model(self.obs_x(negs[nmask], nv.reshape(A, M)[nmask],
                                                                       nr.reshape(A, M)[nmask]))
        return multi_positive_infonce(za, zp, torch.from_numpy(pm.astype(np.float32)).cuda(), zn,
                                      torch.from_numpy(nmask).cuda(), float(tc["temperature"]))

    def instance_batch_loss(self):
        """F4 loss on a fresh batch of Gaussian anchors (pair-table relations only)."""
        import torch
        from fruit3dgspp.reasoning.contrastive import multi_positive_infonce
        tc = self.tc
        A = min(int(tc["anchors_per_batch"]), self.inst_anchors.size)
        gi = self.rng.choice(self.inst_anchors, A, replace=False)
        P, M = int(tc["max_positives"]), int(tc["max_negatives"])
        pos, pm = _sample_from(*self.pos, gi, P, self.rng)
        neg, nm = _sample_from(*self.neg, gi, M, self.rng)
        za = self.model(self.field_x(gi))
        zp = self.model(self.field_x(pos.reshape(-1))).reshape(A, P, -1)
        zn = self.model(self.field_x(neg.reshape(-1))).reshape(A, M, -1)
        return multi_positive_infonce(za, zp, torch.from_numpy(pm.astype(np.float32)).cuda(), zn,
                                      torch.from_numpy(nm).cuda(), float(tc["temperature"]))

    def run_phase(self, name, steps, use_view, use_inst):
        """Optimise for `steps` steps; logs loss terms and gradient norms."""
        import torch
        status = []
        if use_view and self.view_anchors.size == 0:
            status.append("insufficient_contrastive_evidence: no view anchor has a verified negative")
            use_view = False
        if use_inst and self.inst_anchors.size == 0:
            status.append("insufficient_contrastive_evidence: no Gaussian has both a positive and a negative pair")
            use_inst = False
        if not (use_view or use_inst):
            self.log("[train-field] {} SKIPPED: {}".format(name, status))
            return {"phase": name, "status": "SKIPPED", "reasons": status}
        t0 = time.time()
        for s in range(int(steps)):
            self.opt.zero_grad()
            total, rec = 0.0, {"phase": name, "step": s}
            if use_view:
                lv, nv = self.view_batch_loss()
                total = total + float(self.tc["lambda_view"]) * lv
                rec.update(view_loss=float(lv.item()), view_anchors=nv)
            if use_inst:
                li, ni = self.instance_batch_loss()
                total = total + float(self.tc["lambda_instance"]) * li
                rec.update(instance_loss=float(li.item()), instance_anchors=ni)
            total.backward()
            gn = torch.nn.utils.clip_grad_norm_(self.model.parameters(), float("inf"))
            if not torch.isfinite(gn):
                raise FloatingPointError("non-finite projector gradient at {} step {}".format(name, s))
            self.opt.step()
            rec["grad_norm"] = float(gn)
            if s % 50 == 0 or s == int(steps) - 1:
                self.history["steps"].append(rec)
                self.log("[train-field] {}".format(rec))
        return {"phase": name, "status": "DONE" if not status else "PARTIAL", "reasons": status,
                "seconds": time.time() - t0}

    # -- outputs / diagnostics
    def embed_all(self, state=None, chunk=50000):
        """[N, De] float32 embeddings of every supported Gaussian (0 rows elsewhere)."""
        import torch
        if state is not None:
            cur = {k: v.clone() for k, v in self.model.state_dict().items()}
            self.model.load_state_dict(state)
        E = np.zeros((self.N, int(self.tc["instance_dim"])), np.float32)
        rows = np.nonzero(self.valid)[0]
        with torch.no_grad():
            for s in range(0, rows.size, chunk):
                r = rows[s:s + chunk]
                E[r] = self.model(self.field_x(r)).cpu().numpy()
        if state is not None:
            self.model.load_state_dict(cur)
        return E

    def diagnostics(self, E, raw):
        """Held-out pair ranking (diagnostic split), effective rank and collapse checks."""
        from fruit3dgspp.reasoning.contrastive import effective_rank, pair_auc

        def cos(X, i, j):
            return np.einsum("nd,nd->n", X[i], X[j])

        (pi, pj), (ni, nj) = self.diag["pos"], self.diag["neg"]
        rows = np.nonzero(self.valid)[0]
        sample = self.rng.choice(rows, min(20000, rows.size), replace=False)
        a, b = self.rng.choice(sample, 5000), self.rng.choice(sample, 5000)
        mean_cos = float(cos(E, a, b).mean())
        er = effective_rank(E[sample])
        return {"diagnostic_pairs": {"positive": int(pi.size), "negative": int(ni.size)},
                "auc_embedding": pair_auc(cos(E, pi, pj), cos(E, ni, nj)),
                "auc_raw_visual": pair_auc(cos(raw, pi, pj), cos(raw, ni, nj)),
                "effective_rank": er, "mean_random_pair_cos": mean_cos,
                "embedding_variance": float(E[sample].var(0).sum()),
                # collapse = everything maps to (nearly) one point; a low effective rank alone is
                # not collapse (K well-separated instances span at most K - 1 directions)
                "collapsed": bool(mean_cos > 0.95 or float(E[sample].var(0).sum()) < 1e-3)}


def feature_field_id(record):
    """Deterministic id of a trained field from its input/config record."""
    return hashlib.sha256(json.dumps(record, sort_keys=True, default=str).encode()).hexdigest()[:16]


def export_field(run_dir, field_id, E, valid, meta, model_state, optimizer_state):
    """fields/contrastive/<id>/: embeddings.npy (float16, unit rows), valid.npy, meta.json, checkpoint.pt."""
    import torch
    d = os.path.join(run_dir, "fields", "contrastive", field_id)
    os.makedirs(d, exist_ok=True)
    np.save(os.path.join(d, "embeddings.npy"), E.astype(np.float16))
    np.save(os.path.join(d, "valid.npy"), valid)
    torch.save({"projector": model_state, "optimizer": optimizer_state}, os.path.join(d, "checkpoint.pt"))
    write_json(os.path.join(d, "meta.json"), dict(meta, feature_field_id=field_id))
    return d


def load_field(run_dir, field_id, geometry_hash=None, camera_hash=None):
    """(E [N, De] float32, valid [N], meta) of an exported contrastive field; refuses other inputs."""
    from fruit3dgspp.io import read_json
    d = os.path.join(run_dir, "fields", "contrastive", field_id)
    meta = read_json(os.path.join(d, "meta.json"))
    for k, h in (("geometry_hash", geometry_hash), ("camera_hash", camera_hash)):
        if h is not None and meta[k] != h:
            raise ValueError("feature field {} was trained for another {}".format(field_id, k))
    return np.load(os.path.join(d, "embeddings.npy")).astype(np.float32), np.load(os.path.join(d, "valid.npy")), meta
