"""Image <-> feature-token grid transforms (pixel-centre convention).

A ViT token covers a patch x patch footprint of the encoder input, it is not
a full-resolution pixel. Rendered pixels are therefore associated with the
token whose footprint contains their centre ("patch_area" mode). Lifting
with this piecewise-constant association is exactly patch-area pooling:
sum_p beta_i(p) F(token(p)) = sum_tokens F_token * sum_{p in footprint} beta_i(p);
no detail is invented by interpolating coarse tokens.
"""

import math

import numpy as np

from fruit3dgspp.contracts import GridTransform


def make_grid_transform(orig_h, orig_w, patch, long_side=0, fit="stretch"):
    """Encoder-input geometry for an image.

    Args:
        orig_h, orig_w: original image size (pixels).
        patch: ViT patch size (pixels of the encoder input).
        long_side: if > 0, the image is first resized (aspect kept) so its
            long side has this many pixels; 0 keeps the original size.
        fit: "stretch" -- resize further to the nearest larger multiple of the
                 patch size on each axis (as the official dino.txt
                 segmentation notebook does; tiny anisotropic scale);
             "pad" -- keep the aspect ratio and pad bottom/right with invalid
                 pixels up to the next patch multiple.

    Returns:
        GridTransform.
    """
    if orig_h <= 0 or orig_w <= 0 or patch <= 0:
        raise ValueError("invalid sizes: {}x{}, patch {}".format(orig_h, orig_w, patch))
    s = 1.0 if long_side <= 0 else float(long_side) / max(orig_h, orig_w)
    h, w = max(1, int(round(orig_h * s))), max(1, int(round(orig_w * s)))
    gh, gw = int(math.ceil(h / float(patch))), int(math.ceil(w / float(patch)))
    if fit == "stretch":
        rh, rw = gh * patch, gw * patch
        return GridTransform(orig_h=orig_h, orig_w=orig_w, resized_h=rh, resized_w=rw,
                             scale_y=rh / float(orig_h), scale_x=rw / float(orig_w),
                             pad_top=0, pad_left=0, pad_bottom=0, pad_right=0,
                             patch=patch, grid_h=gh, grid_w=gw)
    if fit == "pad":
        return GridTransform(orig_h=orig_h, orig_w=orig_w, resized_h=h, resized_w=w,
                             scale_y=h / float(orig_h), scale_x=w / float(orig_w),
                             pad_top=0, pad_left=0, pad_bottom=gh * patch - h, pad_right=gw * patch - w,
                             patch=patch, grid_h=gh, grid_w=gw)
    raise ValueError("fit must be 'stretch' or 'pad', got {!r}".format(fit))


def token_validity(grid):
    """[grid_h, grid_w] bool: token footprint centre inside the resized image."""
    p = grid.patch
    cy = (np.arange(grid.grid_h) + 0.5) * p - grid.pad_top
    cx = (np.arange(grid.grid_w) + 0.5) * p - grid.pad_left
    vy = (cy >= 0) & (cy < grid.resized_h)
    vx = (cx >= 0) & (cx < grid.resized_w)
    return vy[:, None] & vx[None, :]


def original_to_input(grid, u, v):
    """Original-image continuous coords (u = x, v = y) -> encoder-input coords."""
    return (np.asarray(u, dtype=np.float64) * grid.scale_x + grid.pad_left,
            np.asarray(v, dtype=np.float64) * grid.scale_y + grid.pad_top)


def pixel_token_index(grid, render_h, render_w):
    """Token associated with every pixel of a render of the original image.

    The render covers the same field of view as the original image at
    (render_h x render_w) pixels. Pixel (v, u) has centre
    ((u + 0.5) * orig_w / render_w, (v + 0.5) * orig_h / render_h) in
    original-image coordinates; its token is the one whose footprint contains
    that point in encoder-input coordinates.

    Returns:
        [render_h, render_w] int64 flat token index r * grid_w + c, or -1 when
        the pixel centre falls on padding / outside the grid or on an invalid
        token.
    """
    u = (np.arange(render_w) + 0.5) * (grid.orig_w / float(render_w))
    v = (np.arange(render_h) + 0.5) * (grid.orig_h / float(render_h))
    x, y = original_to_input(grid, u, v)
    c = np.floor(x / grid.patch).astype(np.int64)
    r = np.floor(y / grid.patch).astype(np.int64)
    # inside the resized image (not padding) and inside the grid
    in_x = (x >= grid.pad_left) & (x < grid.pad_left + grid.resized_w) & (c >= 0) & (c < grid.grid_w)
    in_y = (y >= grid.pad_top) & (y < grid.pad_top + grid.resized_h) & (r >= 0) & (r < grid.grid_h)
    idx = r[:, None] * grid.grid_w + c[None, :]
    ok = in_y[:, None] & in_x[None, :]
    valid_tok = token_validity(grid).reshape(-1)
    ok &= valid_tok[np.where(ok, idx, 0)]
    return np.where(ok, idx, -1)


def footprint_counts(token_index, n_tokens):
    """Number of render pixels associated with each token ([n_tokens] int64)."""
    t = token_index[token_index >= 0]
    return np.bincount(t, minlength=n_tokens)
