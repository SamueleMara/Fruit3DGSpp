"""Overlapping high-resolution tiles on a shared token grid (Stage B2).

The image is resized so its long side is `upscale` times the full-frame
long side (fruit3dgspp.features.grid.make_grid_transform), giving a finer
token grid in shared image coordinates. That grid is covered by square tiles
of `tile_tokens` tokens with `overlap_tokens` overlap; tile boundaries lie on
token boundaries, so every tile token is exactly one token of the shared
grid. Each tile is encoded as an independent image and the tiles are blended:

    F(t) = normalize( sum_tiles w_tile(t) f_tile(t) / sum_tiles w_tile(t) )

with tapered weights w that ramp linearly over the overlap at tile edges
INSIDE the image and are 1 elsewhere (image borders are not tapered). Tokens
on padding stay invalid (grid validity). No fruit detection chooses tiles:
the layout depends on the image size only.

compare_to_coarse pools a fine grid onto a coarse one (integer ratio) to
report agreement with the full-frame baseline.
"""

import numpy as np


def tile_starts(n, tile, overlap):
    """Start indices of tiles of length `tile` covering [0, n) with >= `overlap` overlap."""
    if tile >= n:
        return [0]
    if overlap >= tile:
        raise ValueError("overlap {} must be smaller than the tile {}".format(overlap, tile))
    stride = tile - overlap
    starts = list(range(0, n - tile, stride)) + [n - tile]
    return sorted(set(starts))


def tile_layout(grid_h, grid_w, tile_tokens, overlap_tokens):
    """Token boxes (r0, c0, r1, c1) of all tiles, row-major."""
    th, tw = min(tile_tokens, grid_h), min(tile_tokens, grid_w)
    return [(r, c, r + th, c + tw) for r in tile_starts(grid_h, tile_tokens, overlap_tokens)
            for c in tile_starts(grid_w, tile_tokens, overlap_tokens)]


def _ramp(length, overlap, taper_start, taper_end):
    """1D weights: (k + 0.5) / overlap over the first / last `overlap` tokens of
    a tapered edge, 1 elsewhere (always > 0)."""
    ramp = np.ones(length)
    if overlap <= 0:
        return ramp
    k = np.arange(length)
    if taper_start:
        ramp = np.minimum(ramp, (k + 0.5) / overlap)
    if taper_end:
        ramp = np.minimum(ramp, (length - k - 0.5) / overlap)
    return ramp


def taper_weights(box, grid_h, grid_w, overlap_tokens):
    """[th, tw] blending weights of one tile (> 0 everywhere)."""
    r0, c0, r1, c1 = box
    wy = _ramp(r1 - r0, overlap_tokens, r0 > 0, r1 < grid_h)
    wx = _ramp(c1 - c0, overlap_tokens, c0 > 0, c1 < grid_w)
    return wy[:, None] * wx[None, :]


def stitch(tile_tokens_list, boxes, grid_h, grid_w, overlap_tokens):
    """Blend per-tile token maps ([th, tw, D] numpy each) into [grid_h, grid_w, D] (L2-normalised)."""
    D = tile_tokens_list[0].shape[-1]
    acc = np.zeros((grid_h, grid_w, D), dtype=np.float64)
    wsum = np.zeros((grid_h, grid_w), dtype=np.float64)
    for f, b in zip(tile_tokens_list, boxes):
        r0, c0, r1, c1 = b
        if f.shape[:2] != (r1 - r0, c1 - c0):
            raise ValueError("tile output {} does not match its box {}".format(f.shape, b))
        w = taper_weights(b, grid_h, grid_w, overlap_tokens)
        acc[r0:r1, c0:c1] += w[..., None] * f
        wsum[r0:r1, c0:c1] += w
    if (wsum <= 0).any():
        raise ValueError("tiles do not cover the grid")
    out = acc / wsum[..., None]
    n = np.linalg.norm(out, axis=-1, keepdims=True)
    return (out / np.maximum(n, 1e-12)).astype(np.float32)


def encode_tiled(encode_fn, x, patch, grid_h, grid_w, tile_tokens, overlap_tokens):
    """Run `encode_fn` on every tile of an encoder input and stitch the outputs.

    Args:
        encode_fn: callable(crop [1, 3, th*patch, tw*patch]) -> list of
            [th, tw, D_k] numpy token maps (several heads share one forward).
        x: [1, 3, grid_h*patch, grid_w*patch] normalised encoder input.

    Returns:
        (list of stitched [grid_h, grid_w, D_k] maps, layout info dict).
    """
    boxes = tile_layout(grid_h, grid_w, tile_tokens, overlap_tokens)
    outs = None
    for b in boxes:
        r0, c0, r1, c1 = b
        res = encode_fn(x[:, :, r0 * patch:r1 * patch, c0 * patch:c1 * patch])
        if outs is None:
            outs = [[] for _ in res]
        for k, m in enumerate(res):
            outs[k].append(m)
    maps = [stitch(o, boxes, grid_h, grid_w, overlap_tokens) for o in outs]
    return maps, {"tiles": len(boxes), "tile_tokens": tile_tokens, "overlap_tokens": overlap_tokens,
                  "boxes": [list(b) for b in boxes]}


def compare_to_coarse(fine, fine_valid, coarse, coarse_valid):
    """Agreement of a fine token grid with a coarse one (integer size ratio).

    The fine grid is average-pooled (valid tokens only) onto the coarse one,
    re-normalised, and compared by cosine on tokens valid in both.

    Returns dict with the ratio, compared tokens and cosine statistics.
    """
    gh, gw = coarse.shape[:2]
    fh, fw = fine.shape[:2]
    if fh % gh or fw % gw or fh // gh != fw // gw:
        raise ValueError("fine grid {}x{} is not an integer multiple of {}x{}".format(fh, fw, gh, gw))
    r = fh // gh
    f = np.where(fine_valid[..., None], fine, 0.0).reshape(gh, r, gw, r, -1).sum(axis=(1, 3))
    cnt = fine_valid.reshape(gh, r, gw, r).sum(axis=(1, 3))
    ok = coarse_valid & (cnt > 0)
    f = f[ok] / np.maximum(np.linalg.norm(f[ok], axis=1, keepdims=True), 1e-12)
    c = coarse[ok] / np.maximum(np.linalg.norm(coarse[ok], axis=1, keepdims=True), 1e-12)
    cos = np.einsum("nd,nd->n", f, c)
    return {"ratio": int(r), "compared_tokens": int(ok.sum()),
            "mean_cos": float(cos.mean()) if cos.size else None,
            "p05_cos": float(np.percentile(cos, 5)) if cos.size else None}
