"""Rendered 2D views of 3D predictions (Stage H visualisations, 2D evaluation).

All maps are rendered through the same full-contributor rasterizer as the
lift; they are PREDICTIONS (outputs), never training supervision.

  render_scalar      per-Gaussian value v (known Gaussians only):
                     V(p) = sum_i beta_i v_i k_i / sum_i beta_i k_i, NaN where
                     the known coverage sum_i beta_i k_i < min_known
  render_label_map   per-Gaussian integer label -> per-pixel label with the
                     largest composited weight, -1 where that weight < min_weight
  project_points     world points -> pixel coordinates (3DGS ndc2pix convention)

Colours: deterministic palette for labels (golden-ratio hue), grey = -1;
scalars with matplotlib's viridis, black = NaN (unknown / not covered).
"""

import colorsys

import numpy as np


def render_rgb(camera, gaussians, pipe, bg=(0.0, 0.0, 0.0)):
    """Standard RGB render -> uint8 [H, W, 3]."""
    import torch
    from gaussian_renderer import render
    with torch.no_grad():
        img = render(camera, gaussians, pipe, torch.tensor(bg, dtype=torch.float32, device="cuda"))["render"]
    return (img.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)


def render_channels(camera, gaussians, pipe, values, known, min_known=0.05):
    """Coverage-normalised render of per-Gaussian vectors over known Gaussians.

    V^c(p) = sum_i beta_i(p) k_i x_i^c / sum_i beta_i(p) k_i, with beta the
    compositing weights of the frozen renderer (one feature-field render).

    Args:
        values: [N, C] per-Gaussian values (NaN rows are treated as 0 and
            should be unknown); known: [N] bool / weight.

    Returns:
        (V [C, H, W] float32, NaN where the known coverage < min_known,
        known coverage [H, W], unknown coverage [H, W] = sum_i beta_i (1 - k_i)).
    """
    import torch
    from gaussian_renderer import render_feature_field
    k = np.asarray(known, dtype=np.float32)
    v = np.nan_to_num(np.asarray(values, dtype=np.float32).reshape(len(k), -1)) * k[:, None]
    x = torch.from_numpy(np.concatenate([v, k[:, None], 1.0 - k[:, None]], axis=1)).cuda()
    with torch.no_grad():
        out = render_feature_field(camera, gaussians, pipe, x, detach_geometry=True)["render"].cpu().numpy()
    C = v.shape[1]
    cov = out[C]
    V = np.where(cov[None] >= min_known, out[:C] / np.maximum(cov[None], 1e-12), np.nan).astype(np.float32)
    return V, cov, out[C + 1]


def render_scalar(camera, gaussians, pipe, values, known, min_known=0.05):
    """Coverage-normalised render of a per-Gaussian scalar over known Gaussians.

    Returns (V [H, W] float32 with NaN where not covered, known coverage
    [H, W], unknown coverage [H, W] = sum_i beta_i (1 - k_i)).
    """
    V, cov, unk = render_channels(camera, gaussians, pipe, np.asarray(values, dtype=np.float32)[:, None], known,
                                  min_known)
    return V[0], cov, unk


def render_label_map(camera, gaussians, pipe, labels, min_weight=0.5, chunk=32):
    """Per-pixel label of largest composited weight ([H, W] int64, -1 none)."""
    import torch
    from gaussian_renderer import render_feature_field
    labels = np.asarray(labels)
    ids = np.unique(labels[labels >= 0])
    H, W = int(camera.image_height), int(camera.image_width)
    best_w = torch.zeros((H, W), device="cuda")
    best_id = torch.full((H, W), -1, dtype=torch.long, device="cuda")
    lab_t = torch.from_numpy(labels).cuda()
    with torch.no_grad():
        for s in range(0, ids.size, chunk):
            group = torch.from_numpy(ids[s:s + chunk]).cuda()
            onehot = (lab_t[:, None] == group[None, :]).float()
            out = render_feature_field(camera, gaussians, pipe, onehot, detach_geometry=True)["render"]
            mw, mi = out.max(dim=0)
            better = mw > best_w
            best_w = torch.where(better, mw, best_w)
            best_id = torch.where(better, group[mi], best_id)
    best_id[best_w < min_weight] = -1
    return best_id.cpu().numpy()


def render_label_colors(camera, gaussians, pipe, labels, rgb=None, min_weight=0.5, palette_size=4096):
    """One-render label image for MANY labels: composited per-label colours.

    Each labelled Gaussian carries its label's palette colour (id mod
    palette_size) and weight 1; pixels whose composited label weight is below
    min_weight show the dimmed RGB render (or grey). Colours blend across label
    borders (visualisation only; render_label_map gives exact per-pixel ids).

    Returns [H, W, 3] uint8.
    """
    import torch
    from gaussian_renderer import render_feature_field
    labels = np.asarray(labels)
    pal = label_colors(palette_size).astype(np.float32) / 255.0
    col = np.zeros((len(labels), 4), np.float32)
    m = labels >= 0
    col[m, :3] = pal[labels[m] % palette_size]
    col[m, 3] = 1.0
    with torch.no_grad():
        out = render_feature_field(camera, gaussians, pipe, torch.from_numpy(col).cuda(),
                                   detach_geometry=True)["render"].cpu().numpy()
    w = out[3]
    c = np.transpose(out[:3] / np.maximum(w, 1e-6)[None], (1, 2, 0))
    H, W = w.shape
    img = np.full((H, W, 3), 90, np.uint8) if rgb is None else (rgb * 0.5).astype(np.uint8)
    sel = w >= min_weight
    img[sel] = (np.clip(c[sel], 0, 1) * 255).astype(np.uint8)
    return img


def label_colors(n, seed_offset=0.0):
    """[n, 3] uint8 distinct colours (golden-ratio hues), deterministic."""
    out = np.zeros((n, 3), dtype=np.uint8)
    for k in range(n):
        h = (seed_offset + k * 0.618033988749895) % 1.0
        out[k] = np.array(colorsys.hsv_to_rgb(h, 0.75, 0.95)) * 255
    return out


def colorize_labels(label_map, rgb=None, alpha=0.6):
    """[H, W] labels -> uint8 image; -1 grey (or the RGB render dimmed)."""
    H, W = label_map.shape
    out = np.full((H, W, 3), 90, dtype=np.uint8) if rgb is None else (rgb * 0.5).astype(np.uint8)
    m = label_map >= 0
    if m.any():
        pal = label_colors(int(label_map.max()) + 1)
        col = pal[label_map[m]]
        base = out[m].astype(np.float64)
        out[m] = ((1 - alpha) * base + alpha * col).astype(np.uint8) if rgb is not None else col
    return out


OBJECT_VIEW_MODES = ("class", "instance", "uncertainty", "rgb")


def object_point_colors(mode, data, class_colors, unknown_color):
    """[N, 3] float colours in [0, 1] of an object-extract scene for one display mode.

    Args:
        mode: "class" (four-class colours, unknown / unresolved in unknown_color), "instance"
            (one colour per object, non-members dark grey), "uncertainty" (viridis of the top-1
            class probability; unresolved / no evidence in unknown_color) or "rgb" (the
            Gaussians' view-independent colour, SH DC term).
        data: dict of [N] arrays from scene_labeled.ply: semantic_class, instance_id,
            unresolved_reason, p_<class> per class (-1 = no evidence), rgb [N, 3] in [0, 1].
        class_colors: [4, 3] uint8 in class id order; unknown_color: [3] uint8.
    """
    N = len(data["semantic_class"])
    unk = np.asarray(unknown_color, np.float64) / 255.0
    if mode == "class":
        cls = np.asarray(data["semantic_class"])
        pal = np.asarray(class_colors, np.float64) / 255.0
        out = np.where((cls >= 0)[:, None], pal[np.maximum(cls, 0)], unk)
    elif mode == "instance":
        ids = np.asarray(data["instance_id"])
        out = np.full((N, 3), 0.25)
        if (ids >= 0).any():
            pal = label_colors(int(ids.max()) + 1).astype(np.float64) / 255.0
            out[ids >= 0] = pal[ids[ids >= 0]]
    elif mode == "uncertainty":
        from matplotlib import cm
        P = np.stack([data[k] for k in data if k.startswith("p_")], axis=1)
        top = P.max(axis=1)
        out = cm.viridis(np.clip(top, 0, 1))[:, :3]
        bad = (top < 0) | (np.asarray(data["unresolved_reason"]) > 0)
        out[bad] = unk
    elif mode == "rgb":
        out = np.clip(np.asarray(data["rgb"], np.float64), 0, 1)
    else:
        raise ValueError("unknown view mode {!r}; one of {}".format(mode, OBJECT_VIEW_MODES))
    return out


def colorize_scalar(V, vmin=0.0, vmax=1.0):
    """[H, W] float -> uint8 viridis image; NaN black."""
    from matplotlib import cm
    x = np.clip((np.nan_to_num(V, nan=vmin) - vmin) / max(vmax - vmin, 1e-12), 0, 1)
    out = (cm.viridis(x)[..., :3] * 255).astype(np.uint8)
    out[~np.isfinite(V)] = 0
    return out


def project_points(camera, points):
    """World points [n, 3] -> (pixels [n, 2] (u, v), in_front [n] bool)."""
    P = np.asarray(points, dtype=np.float64)
    hom = np.concatenate([P, np.ones((len(P), 1))], axis=1)
    full = camera.full_proj_transform.detach().cpu().numpy().astype(np.float64)
    view = camera.world_view_transform.detach().cpu().numpy().astype(np.float64)
    clip = hom @ full
    z = (hom @ view)[:, 2]
    ndc = clip[:, :2] / np.where(np.abs(clip[:, 3:4]) > 1e-12, clip[:, 3:4], 1e-12)
    W, H = int(camera.image_width), int(camera.image_height)
    u = ((ndc[:, 0] + 1.0) * W - 1.0) * 0.5
    v = ((ndc[:, 1] + 1.0) * H - 1.0) * 0.5
    return np.stack([u, v], axis=1), z > 0.01


def obb_corners(center, rotation, extent):
    """8 corners [8, 3] of a box (rotation columns = axes, extent = full lengths)."""
    R = np.asarray(rotation, dtype=np.float64)
    e = np.asarray(extent, dtype=np.float64) / 2.0
    signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=np.float64)
    return np.asarray(center, dtype=np.float64)[None] + (signs * e[None]) @ R.T


BOX_EDGES = [(0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3), (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7)]


def draw_obbs(image, camera, boxes, colors):
    """Draw projected OBB wireframes (boxes: dicts with center, R, extent)."""
    from PIL import Image, ImageDraw
    im = Image.fromarray(image)
    dr = ImageDraw.Draw(im)
    for b, col in zip(boxes, colors):
        uv, front = project_points(camera, obb_corners(b["center"], b["R"], b["extent"]))
        for a, c in BOX_EDGES:
            if front[a] and front[c]:
                dr.line([tuple(uv[a]), tuple(uv[c])], fill=tuple(int(x) for x in col), width=2)
    return np.asarray(im)


def caption(image, text):
    """Image with a caption bar on top (labels every panel as PREDICTION / GT)."""
    from PIL import Image, ImageDraw
    H, W = image.shape[:2]
    bar = np.zeros((22, W, 3), dtype=np.uint8)
    im = Image.fromarray(np.concatenate([bar, image], axis=0))
    ImageDraw.Draw(im).text((4, 4), text, fill=(255, 255, 255))
    return np.asarray(im)


def token_label_panel(rgb, grid, token_label, colors, alpha=0.55, outline=None):
    """Photo overlaid with a per-token label map (prompt diagnostics).

    Args:
        rgb: uint8 [H, W, 3] image at the grid's original size.
        grid: GridTransform of the image's feature map.
        token_label: [grid_h * grid_w] int label per token (-1 = no overlay).
        colors: [L, 3] uint8 colour per label.
        alpha: overlay opacity.
        outline: optional [H, W] bool mask whose boundary is drawn in magenta.

    Returns:
        uint8 [H, W, 3].
    """
    from fruit3dgspp.features.grid import pixel_token_index
    H, W = rgb.shape[:2]
    idx = pixel_token_index(grid, H, W)
    lab = np.where(idx >= 0, np.asarray(token_label)[np.maximum(idx, 0)], -1)
    out = rgb.astype(np.float64).copy()
    m = lab >= 0
    out[m] = (1 - alpha) * out[m] + alpha * np.asarray(colors, np.float64)[lab[m]]
    if outline is not None:
        from scipy.ndimage import binary_erosion
        out[outline & ~binary_erosion(outline, iterations=2)] = (255, 0, 255)
    return np.clip(out, 0, 255).astype(np.uint8)

