"""Exact sparse Gaussian-to-patch contribution matrices (spec M2).

For one view k and one feature grid, the patch-level contribution of
Gaussian i to token q is

    A[q, i] = sum_{p in render pixels of q} a(p) * beta_i(p)

with beta_i(p) the final front-to-back compositing mass of the
full-contributor renderer (alpha * transmittance, never multiplied by
transmittance again) and a(p) the pixel weight (1 on valid token pixels, 0 on
padding / invalid tokens, optionally a measured-depth confidence). Rows with
b[q] = sum_i A[q, i] = 0 are "no coverage", not background.

Exactness without per-pixel contributor lists: the renderer transpose
(fruit3dgspp.features.lifting.transpose_render) gives sum_p beta_i(p) G_c(p)
for every Gaussian and channel c. With G_c(p) = a(p) * [class(token(p)) = c]
for a residue colouring class(q) = (q_y mod P) * P + (q_x mod P), the value in
channel c is the sum of A[q, i] over the tokens of class c. A Gaussian whose
footprint touches at most P consecutive tokens in each direction has at most
one token per class, so every channel value IS one A[q, i] and q is recovered
from the class and the footprint window. The footprint window is the tile
rectangle the rasterizer itself uses (centre +- radius, rounded out to 16-px
tiles; see cuda_rasterizer getRect), widened by one tile on every side as a
rounding margin. Gaussians with larger footprints are resolved at a larger
period, and the rest by one-hot passes over the union of their windows'
tokens. A contribution that lands outside its window raises (never silently
reassigned).

Consistency check (check_against_lift): sum_q A[q, i] equals the lift's Z_i
and sum_q A[q, i] F_q equals the lift's S_i for every Gaussian.
"""

import time

import numpy as np

TILE = 16          # BLOCK_X = BLOCK_Y of the CUDA rasterizer (cuda_rasterizer/config.h)


def separable_token_axes(grid, render_h, render_w):
    """Per-column token x index and per-row token y index of a render (-1 invalid).

    pixel_token_index is separable for stretch and pad fits: the token of
    pixel (v, u) is row_ty[v] * grid_w + col_tx[u] wherever both are valid
    (and the token itself is valid). Verified against pixel_token_index.

    Returns:
        (col_tx [render_w] int64, row_ty [render_h] int64, tok [render_h, render_w] int64).
    """
    from fruit3dgspp.features.grid import pixel_token_index
    tok = pixel_token_index(grid, render_h, render_w)
    col_tx = np.full(render_w, -1, dtype=np.int64)
    row_ty = np.full(render_h, -1, dtype=np.int64)
    ok = tok >= 0
    vv, uu = np.nonzero(ok)
    col_tx[uu] = tok[vv, uu] % grid.grid_w
    row_ty[vv] = tok[vv, uu] // grid.grid_w
    rebuilt = row_ty[:, None] * grid.grid_w + col_tx[None, :]
    if not np.array_equal(rebuilt[ok], tok[ok]):
        raise ValueError("pixel->token map is not separable; patch contributions need a separable grid")
    return col_tx, row_ty, tok


def _axis_lookup(axis_tok):
    """For an axis map (-1 invalid): lo[x] = token at the first valid index >= x,
    hi[x] = token at the last valid index <= x (-1 when none)."""
    n = len(axis_tok)
    lo = np.full(n + 1, -1, dtype=np.int64)
    hi = np.full(n + 1, -1, dtype=np.int64)
    cur = -1
    for x in range(n - 1, -1, -1):
        if axis_tok[x] >= 0:
            cur = axis_tok[x]
        lo[x] = cur
    cur = -1
    for x in range(n):
        if axis_tok[x] >= 0:
            cur = axis_tok[x]
        hi[x + 1] = cur
    return lo, hi      # hi is shifted: hi[x1] = last valid token at index <= x1 - 1


def footprint_windows(camera, gaussians, col_tx, row_ty, margin_tiles=1):
    """Conservative token window of every Gaussian's footprint in one view.

    Reproduces the rasterizer's tile rectangle (projected centre, integer
    radius from the renderer, 16-px tiles) and widens it by `margin_tiles`.

    Returns:
        dict of [N] int64 arrays tx0, tx1, ty0, ty1 (inclusive; -1 when the
        window holds no valid token) and visible [N] bool (radius > 0).
    """
    import torch
    from gaussian_renderer import render_feature_field
    from fruit3dgspp.features.lifting import default_pipe
    H, W = int(camera.image_height), int(camera.image_width)
    N = gaussians.get_xyz.shape[0]
    with torch.no_grad():
        radii = render_feature_field(camera, gaussians, default_pipe(), torch.zeros((N, 1), device="cuda"),
                                     detach_geometry=True)["radii"].cpu().numpy().astype(np.int64)
        xyz = gaussians.get_xyz.detach()
        ph = torch.cat([xyz, torch.ones_like(xyz[:, :1])], dim=1) @ camera.full_proj_transform
        pw = 1.0 / (ph[:, 3:4] + 1e-7)
        pp = (ph[:, :2] * pw).cpu().numpy()
    px = ((pp[:, 0] + 1.0) * W - 1.0) * 0.5
    py = ((pp[:, 1] + 1.0) * H - 1.0) * 0.5
    gx, gy = (W + TILE - 1) // TILE, (H + TILE - 1) // TILE
    # C int cast truncates toward zero; clamping as in getRect, then the margin
    rx0 = np.clip(np.trunc((px - radii) / TILE).astype(np.int64) - margin_tiles, 0, gx)
    rx1 = np.clip(np.trunc((px + radii + TILE - 1) / TILE).astype(np.int64) + margin_tiles, 0, gx)
    ry0 = np.clip(np.trunc((py - radii) / TILE).astype(np.int64) - margin_tiles, 0, gy)
    ry1 = np.clip(np.trunc((py + radii + TILE - 1) / TILE).astype(np.int64) + margin_tiles, 0, gy)
    x0, x1 = np.minimum(rx0 * TILE, W), np.minimum(rx1 * TILE, W)     # pixel range [x0, x1)
    y0, y1 = np.minimum(ry0 * TILE, H), np.minimum(ry1 * TILE, H)
    lo_x, hi_x = _axis_lookup(col_tx)
    lo_y, hi_y = _axis_lookup(row_ty)
    tx0, tx1 = lo_x[x0], hi_x[x1]
    ty0, ty1 = lo_y[y0], hi_y[y1]
    visible = (radii > 0) & np.isfinite(px) & np.isfinite(py)
    empty = (tx0 < 0) | (tx1 < 0) | (ty0 < 0) | (ty1 < 0) | (tx1 < tx0) | (ty1 < ty0) | (x1 <= x0) | (y1 <= y0)
    for a in (tx0, tx1, ty0, ty1):
        a[empty] = -1
    return {"tx0": tx0, "tx1": tx1, "ty0": ty0, "ty1": ty1, "visible": visible & ~empty}


def view_patch_contributions(camera, gaussians, pipe, grid, pixel_weight=None, periods=(8, 16, 32),
                             channel_chunk=64, rel_tol=1e-6):
    """Exact sparse A[q, i] of one view (see module docstring).

    Args:
        camera: legacy Camera (render size image_height x image_width).
        gaussians: frozen GaussianModel.
        grid: GridTransform of the view's feature map (same aspect ratio).
        pixel_weight: optional [H, W] float32 >= 0 multiplied into a(p).
        periods: residue-colouring periods tried in order.
        rel_tol: contributions below rel_tol * max(A) outside a window are
            treated as rounding noise (counted), larger ones raise.

    Returns:
        dict: token [M] int64, gaussian [M] int64, value [M] float32 (A > 0),
        b [T] float64 per-token coverage mass, area [T] float64 sum of a(p)
        over the token's pixels, grid_hw, stats.
    """
    import torch
    from fruit3dgspp.features.lifting import transpose_render
    t0 = time.time()
    H, W = int(camera.image_height), int(camera.image_width)
    col_tx, row_ty, tok = separable_token_axes(grid, H, W)
    T = grid.grid_h * grid.grid_w
    a = (tok >= 0).astype(np.float32)
    if pixel_weight is not None:
        pw = np.asarray(pixel_weight, dtype=np.float32)
        if pw.shape != (H, W) or not np.all(np.isfinite(pw)) or (pw < 0).any():
            raise ValueError("pixel_weight must be a finite non-negative [H, W] map")
        a = a * pw
    flat_tok = tok.reshape(-1)
    ok_pix = (flat_tok >= 0) & (a.reshape(-1) > 0)
    pix_idx = np.nonzero(ok_pix)[0]
    pix_tok = flat_tok[pix_idx]
    pix_w = torch.from_numpy(a.reshape(-1)[pix_idx]).cuda()
    pix_idx_t = torch.from_numpy(pix_idx).cuda()
    area = np.bincount(pix_tok, weights=a.reshape(-1)[pix_idx], minlength=T)
    win = footprint_windows(camera, gaussians, col_tx, row_ty)
    span_x = np.where(win["visible"], win["tx1"] - win["tx0"] + 1, 0)
    span_y = np.where(win["visible"], win["ty1"] - win["ty0"] + 1, 0)
    unresolved = win["visible"].copy()
    rows, cols, vals = [], [], []
    stats = {"periods": [], "outside_window_noise": 0, "visible": int(win["visible"].sum())}

    def channel_pass(channel_of_pixel, c0, c1):
        """[N, c1-c0] transpose of G_c(p) = a(p) [channel(p) = c] for c in [c0, c1)."""
        C = c1 - c0
        G = torch.zeros((C, H * W), device="cuda")
        sel = (channel_of_pixel >= c0) & (channel_of_pixel < c1)
        G[channel_of_pixel[sel] - c0, pix_idx_t[sel]] = pix_w[sel]
        return transpose_render(camera, gaussians, pipe, G.reshape(C, H, W))

    def keep(i, q, v):
        rows.append(q)
        cols.append(i)
        vals.append(v)

    vmax = [0.0]
    for P in periods:
        todo = unresolved & (span_x <= P) & (span_y <= P)
        if not todo.any():
            stats["periods"].append({"period": P, "gaussians": 0, "passes": 0})
            continue
        cls = torch.from_numpy(((pix_tok // grid.grid_w) % P) * P + (pix_tok % grid.grid_w) % P).cuda()
        ids = np.nonzero(todo)[0]
        ids_t = torch.from_numpy(ids).cuda()
        n_pass = 0
        for c0 in range(0, P * P, channel_chunk):
            c1 = min(P * P, c0 + channel_chunk)
            R = channel_pass(cls, c0, c1)[ids_t]                       # [n, C]
            n_pass += 1
            nz = torch.nonzero(R > 0)
            if nz.numel() == 0:
                continue
            v = R[nz[:, 0], nz[:, 1]].cpu().numpy()
            gi = ids[nz[:, 0].cpu().numpy()]
            c = nz[:, 1].cpu().numpy() + c0
            cy, cx = c // P, c % P
            tx = win["tx0"][gi] + np.mod(cx - win["tx0"][gi], P)
            ty = win["ty0"][gi] + np.mod(cy - win["ty0"][gi], P)
            inside = (tx <= win["tx1"][gi]) & (ty <= win["ty1"][gi])
            vmax[0] = max(vmax[0], float(v.max()))
            if not inside.all():
                bad = v[~inside]
                if bad.max() > rel_tol * max(vmax[0], 1e-30):
                    raise RuntimeError("{} contributions (max {:.3g}) fall outside their footprint window in {}"
                                       .format(int((~inside).sum()), float(bad.max()), camera.image_name))
                stats["outside_window_noise"] += int((~inside).sum())
            keep(gi[inside], ty[inside] * grid.grid_w + tx[inside], v[inside])
        unresolved[ids] = False
        stats["periods"].append({"period": P, "gaussians": int(ids.size), "passes": n_pass})

    # remaining very large footprints: one-hot passes over the union of their windows
    rest = np.nonzero(unresolved)[0]
    stats["one_hot_gaussians"] = int(rest.size)
    stats["one_hot_passes"] = 0
    if rest.size:
        mask = np.zeros((grid.grid_h, grid.grid_w), dtype=bool)
        for i in rest:
            mask[win["ty0"][i]:win["ty1"][i] + 1, win["tx0"][i]:win["tx1"][i] + 1] = True
        union = np.nonzero(mask.reshape(-1))[0]
        chan = np.full(T, -1, dtype=np.int64)
        chan[union] = np.arange(union.size)
        chan_t = torch.from_numpy(chan[pix_tok]).cuda()
        rest_t = torch.from_numpy(rest).cuda()
        for c0 in range(0, union.size, channel_chunk):
            c1 = min(union.size, c0 + channel_chunk)
            R = channel_pass(chan_t, c0, c1)[rest_t]
            stats["one_hot_passes"] += 1
            nz = torch.nonzero(R > 0)
            if nz.numel():
                keep(rest[nz[:, 0].cpu().numpy()], union[nz[:, 1].cpu().numpy() + c0],
                     R[nz[:, 0], nz[:, 1]].cpu().numpy())
    token = np.concatenate(rows) if rows else np.zeros(0, np.int64)
    gauss = np.concatenate(cols) if cols else np.zeros(0, np.int64)
    value = (np.concatenate(vals) if vals else np.zeros(0)).astype(np.float32)
    b = np.bincount(token, weights=value.astype(np.float64), minlength=T)
    stats.update(entries=int(token.size), seconds=time.time() - t0, covered_tokens=int((b > 0).sum()),
                 tokens=int(T))
    return {"token": token.astype(np.int64), "gaussian": gauss.astype(np.int64), "value": value, "b": b,
            "area": area, "grid_hw": (grid.grid_h, grid.grid_w), "stats": stats}


def weighted_row_sum(n_out, out_idx, weights, rows, row_idx, chunk_bytes=256 << 20):
    """out[out_idx[e]] += weights[e] * rows[row_idx[e]] over all entries e (torch, same device).

    The [entries, D] gather of a whole view's contributions can reach several
    GB, so it is accumulated in chunks whose float32 temporaries stay below
    chunk_bytes. When `rows` requires grad, a custom autograd function computes
    d rows[r] = sum_{e: row_idx[e] = r} weights[e] * d out[out_idx[e]] with the
    same chunking into ONE [R, D] buffer (plain autograd would allocate a full
    [R, D] zero buffer per chunk). Gradients w.r.t. weights are not provided.

    Args:
        n_out: number of output rows.
        out_idx, row_idx: [E] int64 tensors; weights: [E] tensor.
        rows: [R, D] tensor (may require grad).

    Returns:
        [n_out, D] tensor (float32 like rows).
    """
    import torch
    step = max(1, int(chunk_bytes) // (4 * rows.shape[1]))
    if rows.requires_grad:
        return _weighted_row_sum_function()(n_out, out_idx, weights.detach(), rows, row_idx, step)
    with torch.no_grad():
        return _chunked_scatter(n_out, out_idx, weights, rows, row_idx, step)


def _chunked_scatter(n_out, out_idx, weights, rows, row_idx, step):
    """out[out_idx] += weights * rows[row_idx] in chunks of `step` entries (no autograd)."""
    import torch
    out = torch.zeros((n_out, rows.shape[1]), device=rows.device, dtype=rows.dtype)
    for s in range(0, int(out_idx.shape[0]), step):
        out.index_add_(0, out_idx[s:s + step], weights[s:s + step, None].to(rows.dtype) * rows[row_idx[s:s + step]])
    return out


_WRS = None


def _weighted_row_sum_function():
    """torch.autograd.Function for weighted_row_sum (created lazily: torch is optional at import)."""
    global _WRS
    if _WRS is None:
        import torch

        class WeightedRowSum(torch.autograd.Function):
            @staticmethod
            def forward(ctx, n_out, out_idx, weights, rows, row_idx, step):
                ctx.save_for_backward(out_idx, weights, row_idx)
                ctx.n_rows, ctx.step = rows.shape[0], step
                return _chunked_scatter(n_out, out_idx, weights, rows.detach(), row_idx, step)

            @staticmethod
            def backward(ctx, grad_out):
                out_idx, weights, row_idx = ctx.saved_tensors
                # transpose of the scatter: gather grad_out by out_idx, scatter to rows by row_idx
                g = _chunked_scatter(ctx.n_rows, row_idx, weights, grad_out.contiguous(), out_idx, ctx.step)
                return None, None, None, g, None, None

        _WRS = WeightedRowSum.apply
    return _WRS


def contributions_to_view_sums(contrib, token_features, num_gaussians):
    """Per-Gaussian sums of one view from A: (ids, S [n, D] float64, Z [n] float64).

    S_i = sum_q A[q, i] F_q (F unit tokens), Z_i = sum_q A[q, i] -- the same
    quantities lift_view computes by renderer transposes.
    """
    g, q, v = contrib["gaussian"], contrib["token"], contrib["value"].astype(np.float64)
    ids, inv = np.unique(g, return_inverse=True)
    Z = np.bincount(inv, weights=v, minlength=ids.size)
    F = np.asarray(token_features, dtype=np.float64).reshape(-1, token_features.shape[-1])
    S = np.zeros((ids.size, F.shape[1]))
    np.add.at(S, inv, v[:, None] * F[q])
    return ids, S, Z


def check_against_lift(contrib, token_features, lift_ids, lift_S, lift_Z):
    """Max relative deviations of A-derived sums from the renderer lift of the same view.

    Returns dict with max_rel_Z, min_cos_S and missing/extra Gaussian counts.
    """
    ids, S, Z = contributions_to_view_sums(contrib, token_features, None)
    common, ia, ib = np.intersect1d(ids, lift_ids, return_indices=True)
    relz = np.abs(Z[ia] - lift_Z[ib]) / np.maximum(np.abs(lift_Z[ib]), 1e-12)
    a, b = S[ia], np.asarray(lift_S, dtype=np.float64)[ib]
    na, nb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    ok = (na > 0) & (nb > 0)
    cos = np.einsum("nd,nd->n", a[ok], b[ok]) / (na[ok] * nb[ok])
    return {"common": int(common.size), "only_in_A": int(ids.size - common.size),
            "only_in_lift": int(len(lift_ids) - common.size),
            "max_rel_Z": float(relz.max()) if relz.size else None,
            "min_cos_S": float(cos.min()) if cos.size else None}
