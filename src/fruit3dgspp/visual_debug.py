"""Pure helpers of the visual debugger (command `debug-field`, fruit3dgspp.debug_field).

No rendering and no GPU here: palette, fixed visualization PCA basis, colourising, binary point PLYs,
validation of written files, the static gallery (index.html) and summary.md. Everything is deterministic:
the same inputs give byte-identical colours, so views, scales and ablation arms are comparable.

Visualization PCA (spec 10.1). One basis per aligned feature space, fitted once on a reproducible sample of
NATIVE teacher token features (unit 2D DINOv3 tokens of the selected views; every scale of one base space is the
same embedding, so all its scales share one basis):
    mu = mean(x),  B = top-3 right singular vectors of (x - mu)        [D, 3]
    sign: each column flipped so its largest-|loading| entry is positive (deterministic)
    ranges: per component the 1st / 99th percentile of the sample projections (robust, global)
    colour(f) = clip(((f / |f|) - mu) B - lo) / (hi - lo), 0, 1) * 255
Rows with |f| = 0 (invalid) are black. No per-image re-normalisation. PCA colours are NOT classes.
"""

import hashlib
import json
import os

import numpy as np

PALETTE_ORDER = ("background", "target_fruit", "leaf", "wood", "unknown", "no_mass")
CLASS_ORDER = PALETTE_ORDER[:4]


def palette_array(palette):
    """[6, 3] uint8 colours in PALETTE_ORDER from the debug.palette config dict."""
    return np.array([palette[k] for k in PALETTE_ORDER], np.uint8)


def class_point_colors(cls, valid, palette):
    """[N, 3] uint8: class colour, UNKNOWN (status, not a class) magenta, no valid evidence no_mass."""
    pal = palette_array(palette)
    cls = np.asarray(cls, np.int64)
    valid = np.asarray(valid, bool)
    idx = np.where(cls >= 0, np.clip(cls, 0, 3), 4)
    idx = np.where(valid, idx, 5)
    return pal[idx]


def sample_indices(n_total, n_samples, seed):
    """Sorted deterministic sample of min(n_total, n_samples) indices (numpy Generator(seed))."""
    if n_total <= n_samples:
        return np.arange(n_total)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n_total, size=int(n_samples), replace=False))


def fit_pca_basis(X, k=3, low=1.0, high=99.0):
    """Visualization basis of unit sample rows X [n, D] (module doc) -> dict mean, basis [D, k], lo, hi, hash.

    Raises ValueError with fewer than k + 1 rows (no basis can be fitted honestly).
    """
    X = np.asarray(X, np.float64)
    X = X[np.linalg.norm(X, axis=1) > 0]
    if len(X) <= k:
        raise ValueError("PCA visualization basis needs more than {} valid samples, got {}".format(k, len(X)))
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    mu = X.mean(0)
    C = (X - mu).T @ (X - mu) / len(X)
    w, V = np.linalg.eigh(C)
    order = np.argsort(w)[::-1][:k]
    B = V[:, order]
    piv = np.argmax(np.abs(B), axis=0)
    B = B * np.sign(B[piv, np.arange(k)])[None]
    P = (X - mu) @ B
    lo, hi = np.percentile(P, low, axis=0), np.percentile(P, high, axis=0)
    hi = np.where(hi > lo, hi, lo + 1e-6)
    out = {"mean": mu.astype(np.float32), "basis": B.astype(np.float32), "lo": lo.astype(np.float32),
           "hi": hi.astype(np.float32), "explained_variance": (w[order] / max(w.sum(), 1e-30)).astype(np.float32),
           "samples": int(len(X)), "percentiles": [low, high]}
    out["hash"] = basis_hash(out)
    return out


def basis_hash(b):
    """sha256 of the basis arrays (mean, basis, lo, hi), the identity of a colour mapping."""
    h = hashlib.sha256()
    for k in ("mean", "basis", "lo", "hi"):
        h.update(np.ascontiguousarray(b[k], np.float32).tobytes())
    return h.hexdigest()


def project(F, b):
    """[n, 3] float32 components of rows F (renormalised to unit; zero rows -> NaN)."""
    F = np.asarray(F, np.float32)
    n = np.linalg.norm(F, axis=1, keepdims=True)
    ok = n[:, 0] > 0
    P = np.full((len(F), b["basis"].shape[1]), np.nan, np.float32)
    if ok.any():
        P[ok] = (F[ok] / n[ok] - b["mean"]) @ b["basis"]
    return P


def components_to_rgb(P, b):
    """[n, 3] components -> uint8 colours on the basis' fixed ranges (NaN rows black)."""
    P = np.asarray(P, np.float32)
    t = (P - b["lo"]) / (b["hi"] - b["lo"])
    rgb = (np.clip(np.nan_to_num(t, nan=0.0), 0, 1) * 255).round().astype(np.uint8)
    rgb[~np.all(np.isfinite(P), axis=1)] = 0
    return rgb


def scalar_rgb(v, vmin, vmax, missing=(0, 0, 0)):
    """[n] values -> [n, 3] uint8 viridis on a FIXED range; NaN -> `missing`."""
    from fruit3dgspp.visualization import colorize_scalar
    v = np.asarray(v, np.float64)
    out = colorize_scalar(v, vmin, vmax)
    out[~np.isfinite(v)] = missing
    return out


def write_point_ply(path, xyz, rgb, fields=()):
    """Binary little-endian point PLY: x, y, z (float32), red, green, blue (uint8) + extra per-vertex fields.

    fields: (name, [n] array) pairs (float -> float32, bool -> uint8, int -> int32). Returns the vertex count.
    """
    from plyfile import PlyData, PlyElement
    xyz = np.asarray(xyz, np.float32)
    n = len(xyz)
    conv = []
    for name, a in fields:
        a = np.asarray(a)
        if len(a) != n:
            raise ValueError("{}: field {} has {} rows, {} points".format(path, name, len(a), n))
        if a.dtype.kind == "f":
            a = a.astype(np.float32)
        elif a.dtype.kind == "b":
            a = a.astype(np.uint8)
        else:
            a = a.astype(np.int32)
        conv.append((name, a))
    dt = [("x", "f4"), ("y", "f4"), ("z", "f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")] + \
        [(nm, a.dtype.str) for nm, a in conv]
    v = np.empty(n, dtype=dt)
    v["x"], v["y"], v["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    rgb = np.asarray(rgb, np.uint8)
    v["red"], v["green"], v["blue"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    for nm, a in conv:
        v[nm] = a
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    PlyData([PlyElement.describe(v, "vertex")], text=False).write(path)
    return n


def write_colored_edge_ply(path, xyz, i, j, rgb, edge_fields=(), point_fields=()):
    """Binary PLY with vertices and coloured edges (vertex1, vertex2, red, green, blue + fields): an Open3D
    line set. Returns (vertices, edges)."""
    from plyfile import PlyData, PlyElement
    xyz = np.asarray(xyz, np.float32)
    vd = [("x", "f4"), ("y", "f4"), ("z", "f4")] + [(n, np.asarray(a).dtype.str) for n, a in point_fields]
    vv = np.empty(len(xyz), dtype=vd)
    vv["x"], vv["y"], vv["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    for n, a in point_fields:
        vv[n] = a
    ed = [("vertex1", "i4"), ("vertex2", "i4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")] + \
        [(n, np.asarray(a).dtype.str) for n, a in edge_fields]
    ee = np.empty(len(i), dtype=ed)
    ee["vertex1"], ee["vertex2"] = i, j
    rgb = np.asarray(rgb, np.uint8)
    ee["red"], ee["green"], ee["blue"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    for n, a in edge_fields:
        ee[n] = a
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    PlyData([PlyElement.describe(vv, "vertex"), PlyElement.describe(ee, "edge")], text=False).write(path)
    return len(xyz), len(i)


# Debug columns appended to the checkpoint's 3DGS vertex records (one gaussians_debug.ply per debug folder instead
# of one point PLY per layer): kind -> (PLY dtype, meaning). rgb columns are stored as <name>_red/_green/_blue.
GAUSSIAN_COLUMN_KINDS = {
    "rgb": ("u1", "visualization colour (3 x uchar)"),
    "class": ("i1", "0 background, 1 target_fruit, 2 leaf, 3 wood, -1 UNKNOWN status, -2 no valid evidence"),
    "id": ("i4", "instance / candidate id, -1 none"),
    "count": ("i4", "non-negative count"),
    "code": ("i1", "small integer code (meaning in the column's quantity)"),
    "flag": ("u1", "0 / 1"),
    "scalar": ("f4", "float32 value, NaN = no value"),
}


def _column_fields(c):
    """[(PLY property name, dtype)] of one debug column."""
    dt = GAUSSIAN_COLUMN_KINDS[c["kind"]][0]
    if c["kind"] == "rgb":
        return [(c["name"] + s, dt) for s in ("_red", "_green", "_blue")]
    return [(c["name"], dt)]


def _column_values(c, n):
    """Values of one debug column in its storage dtype, after range checks (never silently wrapped)."""
    v = np.asarray(c["values"])
    kind = c["kind"]
    if len(v) != n or (kind == "rgb" and v.shape != (n, 3)) or (kind != "rgb" and v.ndim != 1):
        raise ValueError("debug column {}: shape {} for {} Gaussians".format(c["name"], v.shape, n))
    if kind == "scalar":
        return v.astype(np.float32)
    if kind == "flag":
        return v.astype(bool).astype(np.uint8)
    lim = {"rgb": (0, 255), "class": (-2, 3), "code": (-128, 127), "id": (-1, 2 ** 31 - 1),
           "count": (0, 2 ** 31 - 1)}[kind]
    if v.size and (v.min() < lim[0] or v.max() > lim[1]):
        raise ValueError("debug column {} ({}): values outside [{}, {}]".format(c["name"], kind, *lim))
    return v.astype(GAUSSIAN_COLUMN_KINDS[kind][0])


def write_gaussian_debug_ply(src_ply, path, columns):
    """Checkpoint 3DGS PLY with debug columns: every original vertex record and property unchanged (opens in a
    3DGS viewer), plus each column of `columns` ({name, kind, values [N] or [N, 3] for rgb}) appended.

    Returns the vertex count. Refuses a column whose length differs from the checkpoint's Gaussian count or whose
    property name is already in the checkpoint.
    """
    from plyfile import PlyData, PlyElement
    src = PlyData.read(src_ply)["vertex"].data
    n = len(src)
    extra = [f for c in columns for f in _column_fields(c)]
    names = [f[0] for f in extra]
    clash = sorted(set(names) & set(src.dtype.names)) + sorted({x for x in names if names.count(x) > 1})
    if clash:
        raise ValueError("debug columns clash with checkpoint / other columns: {}".format(clash))
    v = np.empty(n, dtype=src.dtype.descr + extra)
    for nm in src.dtype.names:
        v[nm] = src[nm]
    del src
    for c in columns:
        a = _column_values(c, n)
        if c["kind"] == "rgb":
            for k, (nm, _) in enumerate(_column_fields(c)):
                v[nm] = a[:, k]
        else:
            v[c["name"]] = a
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    PlyData([PlyElement.describe(v, "vertex")], text=False).write(path)
    return n


def validate_gaussian_debug_ply(path, src_ply, columns):
    """Reopen gaussians_debug.ply: vertex count, every checkpoint property equal to the checkpoint, every debug
    column equal to its stored values (NaN == NaN for scalars). Returns dict(ok, problems, vertices, columns)."""
    from plyfile import PlyData
    probs = []
    try:
        v = PlyData.read(path)["vertex"].data
    except Exception as e:                                   # noqa: BLE001 - reported, never hidden
        return {"ok": False, "problems": ["parse error: {}".format(e)], "path": path}
    src = PlyData.read(src_ply)["vertex"].data
    if len(v) != len(src):
        probs.append("vertex count {} != checkpoint {}".format(len(v), len(src)))
    else:
        bad = [nm for nm in src.dtype.names if nm not in v.dtype.names or
               not np.array_equal(v[nm], src[nm], equal_nan=src.dtype[nm].kind == "f")]
        if bad:
            probs.append("checkpoint properties changed: {}".format(bad[:5]))
        for c in columns:
            want = _column_values(c, len(src))
            got = np.stack([v[nm] for nm, _ in _column_fields(c)], 1) if c["kind"] == "rgb" else v[c["name"]]
            if not np.array_equal(got, want, equal_nan=c["kind"] == "scalar"):
                probs.append("column {} differs from its source".format(c["name"]))
    return {"ok": not probs, "problems": probs, "vertices": int(len(v)), "columns": len(columns), "path": path}


def column_colors(kind, values, palette, id_palette=None):
    """[N, 3] uint8 display colours of one debug column (viewer): rgb as stored, class with the fixed palette
    (UNKNOWN magenta, no evidence no_mass), id / code with an id palette (-1 dark grey), flag white / grey,
    scalar / count viridis on [p1, p99] (NaN black)."""
    v = np.asarray(values)
    if kind == "rgb":
        return v.astype(np.uint8)
    if kind == "class":
        c = v.astype(np.int64)
        return class_point_colors(np.where(c >= 0, c, -1), c != -2, palette)
    if kind in ("id", "code"):
        pal = id_palette if id_palette is not None else _id_palette()
        out = pal[np.maximum(v.astype(np.int64), 0) % len(pal)].copy()
        out[v < 0] = 60
        return out.astype(np.uint8)
    if kind == "flag":
        return np.where(v.astype(bool)[:, None], np.uint8(255), np.uint8(90)).repeat(3, 1).astype(np.uint8)
    f = v.astype(np.float64)
    ok = np.isfinite(f)
    lo, hi = (np.percentile(f[ok], [1, 99]) if ok.any() else (0.0, 1.0))
    return scalar_rgb(f, float(lo), float(hi) if hi > lo else float(lo) + 1e-6)


def _id_palette(n=4096):
    """Deterministic id colours (the extraction palette)."""
    from fruit3dgspp import visualization as Vz
    return np.asarray(Vz.label_colors(n), np.uint8)


def validate_ply(path, n_vertices=None, xyz=None, ids=None, palette_rgb=None):
    """Parse a written PLY and check vertex count, coordinates, ids, finite floats and (optionally) that every
    colour is one of palette_rgb. Returns dict(ok, problems, vertices, edges, properties)."""
    from plyfile import PlyData
    probs = []
    try:
        ply = PlyData.read(path)
    except Exception as e:                                   # noqa: BLE001 - reported, never hidden
        return {"ok": False, "problems": ["parse error: {}".format(e)], "path": path}
    v = ply["vertex"].data
    names = v.dtype.names
    if n_vertices is not None and len(v) != n_vertices:
        probs.append("vertex count {} != {}".format(len(v), n_vertices))
    if xyz is not None and len(v) == len(xyz):
        got = np.stack([v["x"], v["y"], v["z"]], 1)
        if not np.allclose(got, np.asarray(xyz, np.float32), atol=0, rtol=0):
            probs.append("coordinates differ from the source")
    if ids is not None and "gaussian_id" in names and len(v) == len(ids):
        if not np.array_equal(v["gaussian_id"].astype(np.int64), np.asarray(ids, np.int64)):
            probs.append("gaussian_id differs from the source ids")
    for n in names:
        if v.dtype[n].kind == "f" and n not in ("x", "y", "z") and not np.all(np.isfinite(v[n])):
            # NaN is allowed only in fields whose name says it is an unknown-valued quantity
            if not n.endswith("_or_nan"):
                probs.append("non-finite values in {}".format(n))
    if not np.all(np.isfinite(np.stack([v["x"], v["y"], v["z"]], 1))):
        probs.append("non-finite coordinates")
    if palette_rgb is not None and {"red", "green", "blue"} <= set(names):
        cols = np.unique(np.stack([v["red"], v["green"], v["blue"]], 1), axis=0)
        pal = {tuple(int(x) for x in c) for c in np.asarray(palette_rgb)}
        bad = [tuple(int(x) for x in c) for c in cols if tuple(int(x) for x in c) not in pal]
        if bad:
            probs.append("colours outside the fixed palette: {}".format(bad[:5]))
    edges = len(ply["edge"].data) if "edge" in [e.name for e in ply.elements] else 0
    return {"ok": not probs, "problems": probs, "vertices": int(len(v)), "edges": int(edges),
            "properties": list(names), "path": path}


def validate_png(path, size_hw=None):
    """Open a PNG and check its size (H, W) when given -> dict(ok, problems, size)."""
    from PIL import Image
    try:
        with Image.open(path) as im:
            im.load()
            w, h = im.size
    except Exception as e:                                   # noqa: BLE001 - reported, never hidden
        return {"ok": False, "problems": ["open error: {}".format(e)], "path": path}
    probs = []
    if size_hw is not None and (h, w) != tuple(size_hw):
        probs.append("size {}x{} != render {}x{}".format(h, w, size_hw[0], size_hw[1]))
    return {"ok": not probs, "problems": probs, "size": [h, w], "path": path}


def validate_json(path):
    """Parse a JSON file, or every line of a .jsonl file -> dict(ok, problems)."""
    try:
        with open(path) as fh:
            if path.endswith(".jsonl"):
                n = sum(1 for line in fh if line.strip() and json.loads(line) is not None)
            else:
                json.load(fh)
                n = 1
    except Exception as e:                                   # noqa: BLE001 - reported, never hidden
        return {"ok": False, "problems": ["parse error: {}".format(e)], "path": path}
    return {"ok": True, "problems": [], "records": n, "path": path}


def legend_image(palette, width=640, row=22):
    """uint8 [6 * row, width, 3] legend of the fixed class palette (UNKNOWN is a status, not a class)."""
    from PIL import Image, ImageDraw
    labels = {"background": "background", "target_fruit": "target fruit", "leaf": "leaf", "wood": "trunk / wood",
              "unknown": "UNKNOWN (status, not a class)", "no_mass": "no observed valid mass"}
    img = np.full((row * len(PALETTE_ORDER), width, 3), 32, np.uint8)
    for k, name in enumerate(PALETTE_ORDER):
        img[k * row:(k + 1) * row, :row * 2] = palette[name]
        if name == "no_mass":                        # black swatch: grey frame so it stays visible
            img[k * row, :row * 2] = img[(k + 1) * row - 1, :row * 2] = 128
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    for k, name in enumerate(PALETTE_ORDER):
        dr.text((row * 2 + 6, k * row + max(0, row // 2 - 6)), labels[name], fill=(255, 255, 255))
    return np.asarray(im)


def write_gallery(root, manifest):
    """index.html (static, relative links to every PNG / PLY listed in the manifest) and summary.md."""
    files = manifest.get("files", [])
    pngs = [f for f in files if f["path"].endswith(".png")]
    plys = [f for f in files if f["path"].endswith(".ply")]
    groups = {}
    for f in pngs:
        groups.setdefault(os.path.dirname(f["path"]), []).append(f)
    html = ["<!doctype html><meta charset='utf-8'><title>Fruit3DGS++ debug {}</title>".format(manifest["debug_id"]),
            "<style>body{font-family:sans-serif;background:#111;color:#ddd}img{max-width:100%;border:1px solid #444}"
            "a{color:#8cf}.g{display:grid;grid-template-columns:repeat(auto-fill,minmax(420px,1fr));gap:8px}"
            "</style>",
            "<h1>Fruit3DGS++ visual debug {}</h1>".format(manifest["debug_id"]),
            "<p>status <b>{}</b>; scene {}; semantic {}; objects {}</p>".format(
                manifest["status"], manifest.get("out"), manifest.get("semantic_id"), manifest.get("object_id")),
            "<p>PCA colours are a fixed linear visualization of feature space, not classes. "
            "Point PLYs show Gaussian centres; native_gaussians/*.ply are original 3DGS subsets.</p>",
            "<h2>PLYs</h2><ul>"]
    for f in plys:
        html.append("<li><a href='{0}'>{0}</a> ({1})</li>".format(f["path"], f.get("kind", "")))
    html.append("</ul>")
    for g in sorted(groups):
        html.append("<h3>{}</h3><div class='g'>".format(g))
        for f in groups[g]:
            html.append("<div><a href='{0}'><img src='{0}' loading='lazy'></a><br>{1}</div>".format(
                f["path"], os.path.basename(f["path"])))
        html.append("</div>")
    with open(os.path.join(root, "index.html"), "w") as fh:
        fh.write("\n".join(html))
    lines = ["# Fruit3DGS++ visual debug `{}`".format(manifest["debug_id"]), "",
             "- status: **{}**".format(manifest["status"]),
             "- run folder: `{}`".format(manifest.get("out")),
             "- semantic id: `{}`; object id: `{}`".format(manifest.get("semantic_id"), manifest.get("object_id")),
             "- views: {}".format(", ".join("{} ({})".format(v["image_name"], v["role"])
                                            for v in manifest.get("views", []))),
             "- command: `{}`".format(manifest.get("command")), "", "## Layers", ""]
    for name, layer in manifest.get("layers", {}).items():
        lines.append("- **{}**: {}".format(name, layer.get("status")))
        for note in layer.get("notes", []):
            lines.append("  - {}".format(note))
    lines += ["", "## Validation", "", "- files checked: {}, problems: {}".format(
        manifest.get("validation", {}).get("checked"), len(manifest.get("validation", {}).get("problems", []))), ""]
    for p in manifest.get("validation", {}).get("problems", [])[:50]:
        lines.append("  - {}".format(p))
    lines += ["", "## Per-view feature agreement (rendered vs 2D tokens, high-dimensional cosine)", ""]
    for row in manifest.get("field_view_metrics", []):
        lines.append("- {image_name} scale {scale} {variant}: covered tokens {covered_tokens} / {tokens}, "
                     "median cos {median_cos}, p10 cos {p10_cos}".format(**row))
    lines += ["", "Observations from visual inspection are not written automatically: see the implementation "
              "notes for what was looked at.", ""]
    with open(os.path.join(root, "summary.md"), "w") as fh:
        fh.write("\n".join(lines))


def dumps_basis_meta(b, space, scales, views):
    """JSON-ready metadata of a visualization basis (arrays are stored in pca_basis_<space>.npz)."""
    return {"space": space, "scales": list(scales), "views": list(views), "hash": b["hash"],
            "samples": b["samples"], "percentiles": b["percentiles"], "lo": b["lo"].tolist(), "hi": b["hi"].tolist(),
            "explained_variance": b["explained_variance"].tolist(),
            "sign_rule": "largest-|loading| entry of each component positive",
            "rows": "unit 2D DINOv3 tokens (native teacher space) of the selected feature views",
            "note": "fixed basis and ranges shared by every view, scale and variant of this space"}


def stable_json(obj):
    """Canonical JSON text (sorted keys) for digests."""
    return json.dumps(obj, sort_keys=True, default=str)
