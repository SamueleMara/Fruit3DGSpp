"""Visibility-aware feature lifting onto frozen Gaussians (Stage C).

For Gaussian i, view k and render pixel p, beta_ki(p) = T_ki(p) * alpha_ki(p)
is the FINAL front-to-back compositing weight (transmittance already
included; it is never multiplied in again). With F_k(p) the (unit) feature of
the token whose footprint contains p and w_kp in {0, 1} its validity:

    S_i = sum_{k,p} w_kp beta_ki(p) F_k(p),   Z_i = sum_{k,p} w_kp beta_ki(p),
    f_i = normalize(S_i / Z_i).

Exact computation without CUDA changes ("full" contributor mode): the
full-contributor feature rasterizer (gaussian_renderer.render_feature_field)
renders out[c, p] = sum_i x[i, c] beta_i(p) (+ a background term independent
of x). The map x -> out is linear, so for any target G[c, p]

    d/dx[i, c] sum_{c,p} G[c, p] out[c, p] = sum_p beta_i(p) G[c, p],

i.e. one backward pass with G = w * F gives S_i and with G = w gives Z_i,
over ALL contributors (no top-K truncation) and without materialising
[H, W, K, D] or [N, H, W]. Feature channels are processed in chunks.

Because rendered pixels take the feature of their token (piecewise constant,
fruit3dgspp.features.grid.pixel_token_index), the sum over pixels equals
patch-area pooling: each token is associated once with the sum of the
compositing weights over its footprint.

lift_reference_cpu is an explicit scatter-add implementation over given
contributor lists, used as the exact reference in tests.
"""

import time

import numpy as np

from fruit3dgspp.contracts import GaussianFeatureField


# ------------------------------------------------------------------ CPU reference

def lift_reference_cpu(contrib_ids, contrib_weights, pixel_features, pixel_valid, num_gaussians):
    """Exact lifting from explicit per-pixel contributor lists.

    Args:
        contrib_ids: [P, K] int, Gaussian id of each contributor (-1 = none).
        contrib_weights: [P, K] float, final compositing weight beta of each
            contributor (T * alpha). Repeated ids in a row are summed.
        pixel_features: [P, D] float, feature associated with each pixel.
        pixel_valid: [P] bool, validity w of each pixel's feature.
        num_gaussians: N.

    Returns:
        (S [N, D] float64, Z [N] float64).
    """
    ids = np.asarray(contrib_ids)
    w = np.asarray(contrib_weights, dtype=np.float64)
    F = np.asarray(pixel_features, dtype=np.float64)
    valid = np.asarray(pixel_valid, dtype=bool)
    P, K = ids.shape
    S = np.zeros((num_gaussians, F.shape[1]))
    Z = np.zeros(num_gaussians)
    use = (ids >= 0) & valid[:, None]
    rows, cols = np.nonzero(use)
    g = ids[rows, cols]
    b = w[rows, cols]
    np.add.at(Z, g, b)
    np.add.at(S, g, b[:, None] * F[rows])
    return S, Z


# ------------------------------------------------------------------ accumulation

class FieldAccumulator:
    """Running sums of the lift over views on the CPU (float32 feature sums,
    float64 scalar support).

    pixel-weighted: S [N, D], Z [N]
    per-view:       n_views [N] (views with Z_k > min_view_support)
    view-balanced (optional): sum over counted views of normalize(S_k), [N, D]
    """

    def __init__(self, num_gaussians, dim, min_view_support, view_balanced=False):
        self.S = np.zeros((num_gaussians, dim), dtype=np.float32)
        self.Z = np.zeros(num_gaussians)
        self.n_views = np.zeros(num_gaussians, dtype=np.int32)
        self.min_view_support = float(min_view_support)
        self.VB = np.zeros((num_gaussians, dim), dtype=np.float32) if view_balanced else None
        # view (camera list index) with the largest support per Gaussian: the
        # camera that saw it best (used to orient surface normals)
        self.best_view = np.full(num_gaussians, -1, dtype=np.int32)
        self.best_Z = np.zeros(num_gaussians)

    def add_rows(self, ids, block, c0=0, chunk_bytes=256 << 20):
        """S[ids, c0:c0 + w] += block ([n] unique ids, [n, w]) in row chunks.

        The fancy-index update gathers, adds and scatters an [n, w] temporary; chunking keeps it below
        chunk_bytes (a whole view of a large scene is several GB at D = 1024). Element-wise float32 adds:
        the result is identical to one unchunked update.
        """
        ids = np.asarray(ids)
        w = block.shape[1]
        step = max(1, int(chunk_bytes) // (4 * max(w, 1)))
        for s in range(0, len(ids), step):
            self.S[ids[s:s + step], c0:c0 + w] += np.asarray(block[s:s + step], np.float32)

    def add_support(self, ids, Z_k, view_index=-1):
        """Add one view's support Z_k [n] of the Gaussians `ids` (support, best view, counted views)."""
        ids = np.asarray(ids)
        self.Z[ids] += Z_k
        better = Z_k > self.best_Z[ids]
        self.best_Z[ids[better]] = Z_k[better]
        self.best_view[ids[better]] = view_index
        counted = Z_k > self.min_view_support
        self.n_views[ids[counted]] += 1
        return counted

    def add_view(self, ids, S_k, Z_k, view_index=-1):
        """Add one view's sums for the Gaussians `ids` ([n], [n, D], [n])."""
        ids = np.asarray(ids)
        self.add_rows(ids, S_k)
        counted = self.add_support(ids, Z_k, view_index)
        if self.VB is not None and counted.any():
            Sc = S_k[counted]
            norm = np.linalg.norm(Sc, axis=1, keepdims=True)
            ok = norm[:, 0] > 0
            self.VB[ids[counted][ok]] += Sc[ok] / norm[ok]

    def finalize(self, space_id, geometry_hash, camera_hash, min_support, min_views, meta=None, in_place=False):
        """Normalised GaussianFeatureField; Gaussians below the support/view
        thresholds are invalid (zero feature rows, valid=False), never negatives.

        in_place: normalise the sums inside the accumulator's own [N, D] buffers (no second [N, D] array;
        12.9 GB at 3.15 M Gaussians x 1024) and detach them from the accumulator, which must not be used
        afterwards. Rows are processed in chunks either way; values are identical.
        """
        Z = self.Z
        valid = (Z >= min_support) & (self.n_views >= min_views)
        norm = _row_norms(self.S).astype(np.float64)
        feats = _normalize_rows(self.S, norm, valid, in_place)
        # weighted mean resultant length of unit vectors: ||S|| / Z in [0, 1]
        resultant = np.where(Z > 0, norm / np.maximum(Z, 1e-12), 0.0)
        dispersion = np.clip(1.0 - resultant, 0.0, 1.0).astype(np.float32)
        vb = None
        if self.VB is not None:
            vb = _normalize_rows(self.VB, _row_norms(self.VB), valid, in_place)
        if in_place:
            self.S, self.VB = None, None
        return GaussianFeatureField(
            features=feats, support=Z.astype(np.float32), n_views=self.n_views.copy(),
            dispersion=dispersion, valid=valid, space_id=space_id, geometry_hash=geometry_hash,
            camera_hash=camera_hash, view_balanced=vb, meta=dict(meta or {}), best_view=self.best_view.copy())


def _row_norms(X, rows=262144):
    """[N] Euclidean row norms of [N, D] float32 X in row chunks (np.linalg.norm(X, axis=1) per chunk:
    identical values without the full [N, D] squared temporary)."""
    out = np.empty(len(X), np.float32 if X.dtype == np.float32 else np.float64)
    for s in range(0, len(X), rows):
        out[s:s + rows] = np.linalg.norm(X[s:s + rows], axis=1)
    return out


def _normalize_rows(X, norm, valid, in_place, rows=262144):
    """float32 X / norm per row (zero rows where norm == 0 or ~valid), chunked; into X when in_place."""
    out = X if in_place else np.zeros_like(X, dtype=np.float32)
    for s in range(0, len(X), rows):
        n = np.asarray(norm[s:s + rows], np.float64)
        blk = np.zeros((len(n), X.shape[1]), np.float32)
        nz = n > 0
        blk[nz] = (X[s:s + rows][nz] / n[nz, None]).astype(np.float32)
        blk[~valid[s:s + rows]] = 0.0
        out[s:s + rows] = blk
    return out


# ------------------------------------------------------------------ renderer transpose (GPU)

def default_pipe():
    """PipelineParams values used for lifting (python covariance off, no AA)."""
    from argparse import Namespace
    return Namespace(convert_SHs_python=False, compute_cov3D_python=False, debug=False, antialiasing=False)


def transpose_render(camera, gaussians, pipe, targets):
    """sum_p beta_i(p) targets[c, p] for every Gaussian i (exact, all contributors).

    Args:
        camera: legacy Camera.
        gaussians: GaussianModel (geometry is detached; it receives no gradient).
        pipe: pipeline namespace.
        targets: [C, H, W] float32 CUDA tensor at the camera's render size.

    Returns:
        [N, C] float32 CUDA tensor.
    """
    import torch
    from gaussian_renderer import render_feature_field
    N = gaussians.get_xyz.shape[0]
    C = targets.shape[0]
    x = torch.zeros((N, C), device=targets.device, dtype=torch.float32, requires_grad=True)
    out = render_feature_field(camera, gaussians, pipe, x, bg_feature=torch.zeros(C, device=targets.device),
                               detach_geometry=True)["render"]
    if out.shape != targets.shape:
        raise ValueError("render {} and target {} sizes differ".format(tuple(out.shape), tuple(targets.shape)))
    (out * targets).sum().backward()
    return x.grad.detach()


def lift_view(camera, gaussians, pipe, fmap, channel_chunk=64, pixel_weight=None, sink=None):
    """Lift one view's feature map onto the Gaussians it renders.

    Args:
        camera: legacy Camera (render size image_height x image_width).
        gaussians: frozen GaussianModel.
        fmap: FeatureMap of the same image (tokens L2-normalised; re-normalised
            here in float32 after the float16 cache).
        channel_chunk: feature channels per render pass.
        pixel_weight: optional [H, W] float32 factor w_kp >= 0 multiplied into
            the validity (e.g. measured-depth consistency); None = 1.
        sink: optional callable(ids [n], c0, c1, block [n, c1 - c0] float32) receiving each channel chunk
            instead of building S_k (bounded memory: a view of a large scene is [n, D] = several GB).

    Returns:
        (ids [n] int64 of Gaussians with Z_k > 0, S_k [n, D] float32 (None with sink),
         Z_k [n] float64, stats dict).
    """
    import torch
    from fruit3dgspp.features.grid import pixel_token_index
    H, W = int(camera.image_height), int(camera.image_width)
    g = fmap.grid
    if abs((W / float(H)) - (g.orig_w / float(g.orig_h))) > 0.01 * (g.orig_w / float(g.orig_h)):
        raise ValueError("render {}x{} and feature image {}x{} have different aspect ratios ({})".format(
            W, H, g.orig_w, g.orig_h, camera.image_name))
    tok = pixel_token_index(g, H, W).reshape(-1)
    tok_valid = np.asarray(fmap.valid).reshape(-1)
    pix_ok = tok >= 0
    pix_ok[pix_ok] &= tok_valid[tok[pix_ok]]
    device = "cuda"
    F_tok = torch.from_numpy(np.asarray(fmap.features, dtype=np.float32).reshape(-1, fmap.features.shape[-1])).to(device)
    F_tok = torch.nn.functional.normalize(F_tok, dim=-1)
    tok_t = torch.from_numpy(np.where(pix_ok, tok, 0)).to(device)
    w_np = pix_ok.astype(np.float32)
    if pixel_weight is not None:
        pw = np.asarray(pixel_weight, dtype=np.float32).reshape(-1)
        if pw.shape[0] != H * W or not np.all(np.isfinite(pw)) or (pw < 0).any():
            raise ValueError("pixel_weight must be a finite non-negative [H, W] map")
        w_np = w_np * pw
    w = torch.from_numpy(w_np).to(device)

    # validity channel -> Z_k
    Z = transpose_render(camera, gaussians, pipe, w.reshape(1, H, W))[:, 0]
    ids = torch.nonzero(Z > 0).reshape(-1)
    ids_np = ids.cpu().numpy()
    D = F_tok.shape[1]
    S = np.zeros((ids.numel(), D), dtype=np.float32) if sink is None else None
    for c0 in range(0, D, channel_chunk):
        c1 = min(D, c0 + channel_chunk)
        G = (F_tok[tok_t, c0:c1] * w[:, None]).t().reshape(c1 - c0, H, W).contiguous()
        block = transpose_render(camera, gaussians, pipe, G)[ids].cpu().numpy()
        if sink is None:
            S[:, c0:c1] = block
        else:
            sink(ids_np, c0, c1, block)
        del G, block
    stats = {"image_name": camera.image_name, "valid_pixel_fraction": float(pix_ok.mean()),
             "mean_pixel_weight": float(w_np[pix_ok].mean()) if pix_ok.any() else None,
             "supported_gaussians": int(ids.numel()), "sum_Z": float(Z.sum().item())}
    return ids_np, S, Z[ids].double().cpu().numpy(), stats


def depth_consistency_weight(camera, gaussians, pipe, depth, depth_valid, sigma_rel, min_alpha=0.5):
    """Per-pixel agreement between the rendered and the measured depth.

    Rendered camera-axis depth z_r(p) = A(p) / sum_i beta_i(p) / z_i (the
    alpha-normalised harmonic mean of the contributors' depths, the same
    convention as the trainer's inverse-depth render); measured z_m(p) in
    scene units (fruit3dgspp.depth.depth_for_render).

        w(p) = exp(-|z_r - z_m| / (sigma_rel * z_m))   where depth is measured and A >= min_alpha
        w(p) = 1                                       elsewhere (no evidence either way)

    Returns:
        ([H, W] float32 weights, stats dict).
    """
    import torch
    from gaussian_renderer import render_feature_field
    N = gaussians.get_xyz.shape[0]
    with torch.no_grad():
        out = render_feature_field(camera, gaussians, pipe, torch.ones((N, 1), device="cuda"),
                                   detach_geometry=True)
        A = out["render"][0].cpu().numpy()
        inv = out["depth"][0].cpu().numpy()
    ok = depth_valid & (A >= min_alpha) & (inv > 0)
    w = np.ones(A.shape, dtype=np.float32)
    zr = A[ok] / inv[ok]
    zm = depth[ok].astype(np.float64)
    w[ok] = np.exp(-np.abs(zr - zm) / (sigma_rel * zm)).astype(np.float32)
    rel = np.abs(zr - zm) / zm
    return w, {"depth_pixels_compared": int(ok.sum()),
               "median_rel_depth_error": float(np.median(rel)) if rel.size else None,
               "mean_depth_weight": float(w[ok].mean()) if ok.any() else None}


def _robust_view_weights(ids, S_k, first_features, first_valid, power, min_cos):
    """View-level robust weights for the second pass.

    For each Gaussian i observed in this view: c = cos(S_k,i, f_i^(1)); weight
    max(c, 0)^power if c >= min_cos and f_i^(1) is valid, else 0.
    """
    norm = np.linalg.norm(S_k, axis=1)
    f = first_features[ids]
    c = np.where(norm > 0, np.einsum("nd,nd->n", S_k, f) / np.maximum(norm, 1e-30), 0.0)
    keep = first_valid[ids] & (c >= min_cos) & (c > 0)
    return np.where(keep, np.power(np.clip(c, 0, 1), power), 0.0), c


def lift_scene(cameras, gaussians, run_dir, space_id, cfg, geometry_hash, camera_hash, log=print):
    """Lift a cached feature space onto the frozen Gaussians over all cameras.

    Args:
        cameras: ordered camera list (fruit3dgspp.reconstruction.load_frozen_scene).
        gaussians: frozen GaussianModel.
        run_dir: run folder holding features/<space_id>.
        space_id: feature space to lift.
        cfg: resolved configuration.
        geometry_hash, camera_hash: hashes of the inputs, stored with the field.

    Options (cfg["lifting"]):
        aggregation "view_balanced" also stores the view-balanced features.
        depth_confidence: multiply each pixel by depth_consistency_weight
            (needs geometry.depth_manifest; views without depth keep w = 1).
        robust "view_cosine": second pass over all views, each view's sums
            for Gaussian i weighted by _robust_view_weights against the
            first-pass mean. Support, view counts and validity stay those of
            the first pass (the robust pass only re-weights evidence); a valid
            Gaussian whose views are all rejected becomes invalid and is counted.

    Returns:
        GaussianFeatureField.
    """
    import torch
    from fruit3dgspp.io import read_feature_map
    lc = cfg["lifting"]
    pipe = default_pipe()
    N = gaussians.get_xyz.shape[0]
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()

    depth_man = None
    if lc["depth_confidence"]:
        from fruit3dgspp.depth import load_manifest
        if not cfg["geometry"]["depth_manifest"]:
            raise ValueError("lifting.depth_confidence needs geometry.depth_manifest")
        depth_man = load_manifest(cfg["geometry"]["depth_manifest"])

    weights = {}

    def view_weight(cam, fmap):
        if depth_man is None:
            return None, {}
        if cam.image_name not in weights:
            from fruit3dgspp.depth import depth_for_render
            d = depth_for_render(depth_man, cam.image_name, int(cam.image_height), int(cam.image_width),
                                 fmap.grid.orig_h, fmap.grid.orig_w)
            if d is None:
                weights[cam.image_name] = (None, {"depth": "not available"})
            else:
                w, st = depth_consistency_weight(cam, gaussians, pipe, d[0], d[1], lc["depth_sigma_rel"])
                weights[cam.image_name] = (w, st)
        return weights[cam.image_name]

    from fruit3dgspp.progress import memory_note, phase, progress
    vb_mode = lc["aggregation"] == "view_balanced"
    acc, per_view = None, []
    log("[lift] {}: {} views, {} Gaussians, {} channels per render pass{}".format(
        space_id, len(cameras), N, lc["channel_chunk"],
        " (view_balanced: per-view [n, D] buffers)" if vb_mode else " (streamed channel chunks)"))
    bar = progress(cameras, "[lift] {}".format(space_id), unit="view")
    for k, cam in enumerate(bar):
        fmap, _ = read_feature_map(run_dir, space_id, cam.image_name)
        if acc is None:
            acc = FieldAccumulator(N, fmap.features.shape[-1], lc["min_view_support"], view_balanced=vb_mode)
            log("[lift] {}: accumulator [{} x {}] float32 = {:.1f} GB | {}".format(
                space_id, N, acc.S.shape[1], acc.S.nbytes / 2 ** 30, memory_note()))
        pw, dstats = view_weight(cam, fmap)
        if vb_mode:                          # view-balanced needs the whole per-view row norm
            ids, S_k, Z_k, stats = lift_view(cam, gaussians, pipe, fmap, lc["channel_chunk"], pixel_weight=pw)
            acc.add_view(ids, S_k, Z_k, view_index=k)
            del S_k
        else:                                # channel chunks go straight into the accumulator
            ids, _, Z_k, stats = lift_view(cam, gaussians, pipe, fmap, lc["channel_chunk"], pixel_weight=pw,
                                           sink=lambda i, c0, c1, b: acc.add_rows(i, b, c0))
            acc.add_support(ids, Z_k, view_index=k)
        stats.update(dstats)
        per_view.append(stats)
        getattr(log, "file", lambda m: None)("[lift] {} view {}/{} {}: {} Gaussians supported, valid pixels {:.3f}"
                                             .format(space_id, k + 1, len(cameras), cam.image_name,
                                                     stats["supported_gaussians"], stats["valid_pixel_fraction"]))
        bar.set_postfix_str("view supports {} | covered {} | {}".format(
            stats["supported_gaussians"], int((acc.Z > 0).sum()), memory_note()))
    meta = {"contributor_mode": "full", "feature_grid_mode": "patch_area", "aggregation": lc["aggregation"],
            "camera_order": [c.image_name for c in cameras],
            "min_view_support": lc["min_view_support"], "min_support": lc["min_support"],
            "min_views": lc["min_views"], "depth_confidence": bool(lc["depth_confidence"]),
            "robust": lc["robust"], "views": per_view}
    with phase("[lift] {} finalize (in place)".format(space_id), log):
        field = acc.finalize(space_id, geometry_hash, camera_hash, lc["min_support"], lc["min_views"], meta,
                             in_place=lc["robust"] != "view_cosine")
    log("[lift] {}: valid {} / {} Gaussians ({:.1%}); median views of valid {}".format(
        space_id, int(field.valid.sum()), N, field.valid.mean() if N else 0.0,
        float(np.median(field.n_views[field.valid])) if field.valid.any() else None))

    if lc["robust"] == "view_cosine":
        first = field
        acc2 = FieldAccumulator(N, first.features.shape[1], lc["min_view_support"],
                                view_balanced=(lc["aggregation"] == "view_balanced"))
        rejected_obs, total_obs, cos_hist = 0, 0, []
        for k, cam in enumerate(cameras):
            fmap, _ = read_feature_map(run_dir, space_id, cam.image_name)
            pw, _ = view_weight(cam, fmap)
            ids, S_k, Z_k, _ = lift_view(cam, gaussians, pipe, fmap, lc["channel_chunk"], pixel_weight=pw)
            wv, c = _robust_view_weights(ids, S_k, first.features, first.valid, lc["robust_power"],
                                         lc["robust_min_cos"])
            obs = first.valid[ids]
            total_obs += int(obs.sum())
            rejected_obs += int((obs & (wv == 0)).sum())
            cos_hist.append(c[obs])
            acc2.add_view(ids, S_k * wv[:, None].astype(np.float32), Z_k * wv)
        second = acc2.finalize(space_id, geometry_hash, camera_hash, 0.0, 0, None)
        all_rejected = first.valid & ~np.any(second.features != 0, axis=1)
        feats = np.where(first.valid[:, None] & ~all_rejected[:, None], second.features, 0.0).astype(np.float32)
        allc = np.concatenate(cos_hist) if cos_hist else np.zeros(0)
        field = GaussianFeatureField(
            features=feats, support=first.support, n_views=first.n_views, dispersion=first.dispersion,
            valid=first.valid & ~all_rejected, space_id=space_id, geometry_hash=geometry_hash,
            camera_hash=camera_hash,
            view_balanced=None if second.view_balanced is None else np.where(
                (first.valid & ~all_rejected)[:, None], second.view_balanced, 0.0).astype(np.float32),
            best_view=first.best_view,
            meta=dict(meta, robust_stats={
                "observations": total_obs, "rejected_observations": rejected_obs,
                "valid_gaussians_with_all_views_rejected": int(all_rejected.sum()),
                "view_cosine_quantiles": np.quantile(allc, [0.05, 0.25, 0.5, 0.75, 0.95]).tolist() if allc.size else None,
                "power": lc["robust_power"], "min_cos": lc["robust_min_cos"],
                "note": "support / n_views / dispersion are those of the first (unweighted) pass"}))
    field.meta.update(seconds=time.time() - t0, peak_gpu_mb=torch.cuda.max_memory_allocated() / 2 ** 20)
    return field
