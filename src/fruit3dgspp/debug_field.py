"""Visual debugger stage (command `debug-field`, legacy env): feature field, four classes, association, instances.

Spec: Fruit3DGSpp_CODEX_Multiscale_Semantics_Instance_Affinity_Visual_Debug.md section 10. Reads finished
artifacts only (lifted fields, cached 2D tokens, semantic field, region proposals, object extractions) and
renders through the frozen rasterizer; nothing is trained or re-segmented, no mask is opened.

Output: <debug_dir>/<debug_id>/ (default <out>/debug/dbg_<digest>), written to a hidden partial folder and
moved in place only when the stage finished, so a failed run never leaves stale images under the final name
(a failure keeps the partial folder renamed <debug_id>.FAILED, with its manifest saying so).

3D output: ONE gaussians_debug.ply (debug.gaussian_ply) = the checkpoint's 3DGS vertex records, every original
property unchanged (opens in a 3DGS viewer), plus one compact column per per-Gaussian debug layer (field_*,
sem_*, inst_*; kinds in visual_debug.GAUSSIAN_COLUMN_KINDS, listed in the manifest). tools/view_debug.py
colours the Gaussian centres by any column. Only line sets (OBB boxes / centres, instance affinity edges) are
separate small PLYs.

Layers
  field/      per scale s and variant (full, pca<d>): field_s<s>_<var>_pca colours of the fixed visualization
              PCA basis (visual_debug), field_n_views / field_support / field_dispersion (lift dispersion),
              field_s<s>_<var>_compression_err columns; per view: RGB, 2D DINOv3 tokens in PCA colours, RENDERED
              token features
                  r_t = sum_i A[t, i] f_i        (exact sparse contributions, view_patch_contributions)
              in the same colours, pixel splat of the per-Gaussian PCA coordinates (linear projection of the
              mass-normalised mean, not renormalised; captioned), the high-dimensional cosine cos(r_t, x_t)
              and the valid coverage b_valid(t) / area(t); low-coverage tokens are black. Crops: the
              crop_count lowest-cosine covered tokens (fruit tokens first when a semantic field is given),
              non-overlapping, the same windows for every scale and variant.
  semantics/  sem_global / sem_local<s> / sem_fused class columns and renders with the FIXED palette (UNKNOWN =
              status), sem_p_fruit, sem_status, sem_margin, sem_reliability, sem_class_changed; soft
              probabilities on a fixed [0, 1] range; direct token evidence of the field's own text scorer next
              to the rendered field (zero-shot fields); optional native 3DGS subsets (native_gaussian_subsets).
  association/ region_evidence.jsonl (every region of the extraction), diagnostics.json (error-focused lists
              with their selection rule), per-view panels recomputed with the extraction's own code and
              recorded configuration (mcm_instances.view_regions); a view whose recomputed regions differ from
              the stored ones is drawn without association ids and flagged.
  instances/  inst_parent_core / inst_reconciled_core / inst_final / inst_growth_origin / inst_roi /
              inst_seedless_candidate / inst_score_margin / inst_final_reason columns, OBB / centre points and
              boxes, instance affinity edges (line sets).
Views: debug.view_count evenly spaced feature views (deterministic; default 3), debug.heldout_views held-out
views (default 0), and the
debug.problem_views feature views with the largest direct-vs-rendered class disagreement (zero-shot semantic
field: objective, computed over every feature view, recorded in semantics/problem_views.json).
"""

import os
import shutil
import sys
import time

import numpy as np

from fruit3dgspp import visual_debug as VD

DEBUG_VERSION = "1"
ORIGIN_COLORS = np.array([[90, 90, 90], [40, 110, 255], [0, 200, 90], [255, 120, 0], [255, 255, 255]], np.uint8)


# ------------------------------------------------------------------ selection

def select_views(feat_cams, held_cams, spec, count, n_held=0):
    """Fixed reproducible view selection -> list of (camera, role, reason).

    spec None / "" / integer text: `count` (or that integer) feature views evenly spaced over the feature
    camera order plus up to n_held evenly spaced held-out views; "all": every view; otherwise a comma list of
    image names (feature or held-out). Never chosen by appearance.
    """
    def spaced(cams, k):
        if k <= 0 or not cams:
            return []
        idx = np.unique(np.round(np.linspace(0, len(cams) - 1, min(k, len(cams)))).astype(int))
        return [cams[i] for i in idx]
    if spec == "all":
        return [(c, "feature", "all") for c in feat_cams] + [(c, "heldout", "all") for c in held_cams]
    if spec and not str(spec).isdigit():
        names = [s.strip() for s in str(spec).split(",") if s.strip()]
        by = {c.image_name: (c, "feature") for c in feat_cams}
        by.update({c.image_name: (c, "heldout") for c in held_cams})
        missing = [n for n in names if n not in by]
        if missing:
            raise ValueError("--debug-views: unknown image names {}".format(missing))
        return [(by[n][0], by[n][1], "explicit") for n in names]
    k = int(spec) if spec else int(count)
    return [(c, "feature", "evenly spaced") for c in spaced(feat_cams, k)] + \
        [(c, "heldout", "evenly spaced held-out") for c in spaced(held_cams, n_held)]


def available_scales(out, base_space, wanted):
    """[(scale, space id)] of the wanted scales whose lifted field exists in the run (others reported)."""
    from fruit3dgspp.features.encoders import scale_space_id
    from fruit3dgspp.io import safe_space_dir
    ok, missing = [], []
    for s in wanted:
        sp = scale_space_id(base_space, s)
        (ok if os.path.isfile(os.path.join(out, "lifted", safe_space_dir(sp) + ".json")) else missing).append((s, sp))
    return ok, missing


# ------------------------------------------------------------------ field computations

def rendered_token_features(contrib, fv, n_tokens, block=32768):
    """(R [T, D] float32 = sum_i A[t, i] f_i over the view's contributors, valid mass [T]) in Gaussian-id
    blocks of `block` rows (memory bounded; mmap rows are read in sorted order)."""
    from scipy import sparse
    g = np.asarray(contrib["gaussian"], np.int64)
    t = np.asarray(contrib["token"], np.int64)
    a = np.asarray(contrib["value"], np.float64)
    order = np.argsort(g, kind="stable")
    g, t, a = g[order], t[order], a[order]
    uniq, start = np.unique(g, return_index=True)
    ends = np.r_[start[1:], len(g)]
    valid = np.asarray(fv.valid, bool)
    R, bv = None, np.zeros(n_tokens)
    for s in range(0, len(uniq), block):
        ids = uniq[s:s + block]
        e0, e1 = start[s], ends[min(s + block, len(uniq)) - 1]
        S = sparse.csr_matrix((a[e0:e1], (t[e0:e1], np.searchsorted(ids, g[e0:e1]))), shape=(n_tokens, len(ids)))
        rows = fv.rows(ids).astype(np.float32)
        rows[~valid[ids]] = 0.0
        part = np.asarray(S @ rows, np.float32)
        R = part if R is None else R + part
        bv += S @ valid[ids].astype(np.float64)
    if R is None:
        R = np.zeros((n_tokens, _field_dim(fv)), np.float32)
    return R, bv


def _field_dim(fv):
    """Feature dimension of a FieldView (full or decoded PCA)."""
    return int(fv.features.shape[1]) if fv.kind == "full" else int(fv.model.basis.shape[0])


def field_pass(fv, basis, ref=None, chunk=65536):
    """One streamed pass over a field -> (components [N, 3] float32 (NaN invalid), cos with ref [N] or None).

    ref: the full field when fv is a compressed variant (original-vs-compressed similarity per Gaussian).
    """
    N = len(fv)
    P = np.full((N, basis["basis"].shape[1]), np.nan, np.float32)
    cos = None if ref is None else np.full(N, np.nan, np.float32)
    valid = np.asarray(fv.valid, bool)
    for s in range(0, N, chunk):
        idx = np.arange(s, min(N, s + chunk))
        rows = fv.rows(idx).astype(np.float32)
        rows[~valid[idx]] = 0.0
        P[idx] = VD.project(rows, basis)
        if ref is not None:
            rf = ref.rows(idx).astype(np.float32)
            both = valid[idx] & np.asarray(ref.valid, bool)[idx]
            num = np.sum(rows * rf, 1)
            den = np.linalg.norm(rows, axis=1) * np.linalg.norm(rf, axis=1)
            cos[idx[both]] = (num / np.maximum(den, 1e-12))[both]
    return P, cos


def token_image(values_rgb, tok_pix, fill=(0, 0, 0)):
    """[T, 3] uint8 per-token colours -> [H, W, 3] through the true pixel -> token map (-1: fill)."""
    out = np.empty(tok_pix.shape + (3,), np.uint8)
    out[:] = fill
    m = tok_pix >= 0
    out[m] = values_rgb[tok_pix[m]]
    return out


def token_grid_mask(tok_pix):
    """[H, W] bool token boundaries (pixel whose right / lower neighbour belongs to another token)."""
    b = np.zeros(tok_pix.shape, bool)
    b[:, :-1] |= tok_pix[:, :-1] != tok_pix[:, 1:]
    b[:-1] |= tok_pix[:-1] != tok_pix[1:]
    return b


def crop_windows(cos_tok, covered, tok_pix, priority_tok, count, pitch, H, W):
    """Up to `count` non-overlapping square windows centred on the lowest-cosine covered tokens; tokens with
    priority_tok (e.g. fruit) first. Returns [(y0, y1, x0, x1, token, cos)] and the rule text."""
    half = int(max(24, 3 * pitch))
    T = len(cos_tok)
    ys, xs = np.nonzero(tok_pix >= 0)
    tk = tok_pix[ys, xs]
    cnt = np.bincount(tk, minlength=T).astype(np.float64)
    cy = np.bincount(tk, weights=ys, minlength=T) / np.maximum(cnt, 1)
    cx = np.bincount(tk, weights=xs, minlength=T) / np.maximum(cnt, 1)
    cand = np.nonzero(covered & np.isfinite(cos_tok) & (cnt > 0))[0]
    pr = priority_tok[cand] if priority_tok is not None else np.zeros(len(cand), bool)
    order = cand[np.lexsort((cos_tok[cand], ~pr))]
    wins = []
    for t in order:
        if len(wins) >= count:
            break
        if any(abs(cy[t] - (w[0] + w[1]) / 2) < 2 * half and abs(cx[t] - (w[2] + w[3]) / 2) < 2 * half for w in wins):
            continue
        y0, x0 = int(max(0, cy[t] - half)), int(max(0, cx[t] - half))
        wins.append((y0, int(min(H, y0 + 2 * half)), x0, int(min(W, x0 + 2 * half)), int(t), float(cos_tok[t])))
    rule = "lowest rendered-vs-2D cosine among covered tokens{}; non-overlapping; half size {} px".format(
        " (target-fruit tokens first)" if priority_tok is not None else "", half)
    return wins, rule


# ------------------------------------------------------------------ semantic computations

def class_render(cam, gaussians, pipe, cls, valid, min_known):
    """Hard class map [H, W] in palette indices (0..3 classes, 4 UNKNOWN status, 5 no observed valid mass) and
    the total coverage: per-pixel argmax of the composited one-hot categories (alpha normalised)."""
    from fruit3dgspp.visualization import render_channels
    cls = np.asarray(cls, np.int64)
    N = len(cls)
    cat = np.where(np.asarray(valid, bool), np.where(cls >= 0, np.clip(cls, 0, 3), 4), 5)
    onehot = np.zeros((N, 6), np.float32)
    onehot[np.arange(N), cat] = 1.0
    V, cov, _ = render_channels(cam, gaussians, pipe, onehot, np.ones(N, np.float32), min_known)
    lab = np.argmax(np.nan_to_num(V, nan=-1.0), axis=0)
    lab[~np.isfinite(V[0])] = 5
    return lab, cov


def _legend_tile(palette, H, W):
    """[H, W, 3] legend of the fixed palette (rows shrink to fit the tile height)."""
    row = max(8, min(40, H // len(VD.PALETTE_ORDER)))
    leg = VD.legend_image(palette, W, row)[:H]
    out = np.zeros((H, W, 3), np.uint8)
    out[:len(leg)] = leg
    return out


def overlay(rgb, colors, mask, alpha=0.55):
    """uint8 blend of colours over the photo where mask."""
    out = rgb.astype(np.float64).copy()
    out[mask] = (1 - alpha) * out[mask] + alpha * colors[mask]
    return np.clip(out, 0, 255).astype(np.uint8)


def _tile_grid(tiles, ncol):
    """Concatenate equally sized captioned tiles into a grid (pads the last row)."""
    h, w = tiles[0].shape[:2]
    rows = []
    for r in range(0, len(tiles), ncol):
        row = list(tiles[r:r + ncol])
        row += [np.zeros((h, w, 3), np.uint8)] * (ncol - len(row))
        rows.append(np.concatenate(row, 1))
    return np.concatenate(rows, 0)


def view_disagreement_scores(cams, gaussians, pipe, out, space, sem, scorer, min_known, log=None):
    """Per feature view: fraction of covered valid tokens whose direct token class (the field's own scorer)
    differs from the rendered field's class (token mean of the alpha-normalised class probabilities)."""
    from fruit3dgspp.features.grid import pixel_token_index
    from fruit3dgspp.io import read_feature_map
    from fruit3dgspp.progress import progress
    from fruit3dgspp.visualization import render_channels
    P = np.asarray(sem["p_final"], np.float32)
    known = np.asarray(sem["valid"], bool) & np.all(np.isfinite(P), axis=1)
    rows = []
    for cam in progress(cams, "[debug-field] direct-vs-rendered disagreement per view", unit="view"):
        V, cov, _ = render_channels(cam, gaussians, pipe, P, known, min_known)
        H, W = cov.shape
        try:
            fmap, _ = read_feature_map(out, space, cam.image_name)
        except FileNotFoundError:
            continue
        g = fmap.grid
        T = g.grid_h * g.grid_w
        tok = pixel_token_index(g, H, W)
        m = (tok >= 0) & np.isfinite(V[0])
        cnt = np.bincount(tok[m], minlength=T)
        Vt = np.stack([np.bincount(tok[m], weights=V[c][m], minlength=T) for c in range(4)], 1) / \
            np.maximum(cnt, 1)[:, None]
        F = np.asarray(fmap.features, np.float32).reshape(T, -1)
        F = F / np.maximum(np.linalg.norm(F, axis=1, keepdims=True), 1e-12)
        tv = np.asarray(fmap.valid).reshape(-1) & (cnt > 0)
        if not tv.any():
            continue
        Pd = scorer.all(F[tv])[4]
        dis = np.argmax(Pd, 1) != np.argmax(Vt[tv], 1)
        rows.append({"image_name": cam.image_name, "covered_tokens": int(tv.sum()),
                     "disagreement": float(dis.mean())})
    return rows


# ------------------------------------------------------------------ stage

class _Writer:
    """Files of one debug folder: saves PNGs / PLYs under the partial root and records them for the manifest."""

    def __init__(self, root):
        self.root = root
        self.files = []
        self.columns = []           # per-Gaussian debug columns of gaussians_debug.ply (column(), gaussian_ply())

    def path(self, rel):
        p = os.path.join(self.root, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        return p

    def png(self, rel, img, size_hw=None, **meta):
        from PIL import Image
        Image.fromarray(np.asarray(img, np.uint8)).save(self.path(rel))
        self.files.append(dict(meta, path=rel, kind=meta.get("kind", "png"),
                               size_hw=list(size_hw) if size_hw is not None else None))

    def ply(self, rel, xyz, rgb, fields=(), ids=None, palette=None, **meta):
        n = VD.write_point_ply(self.path(rel), xyz, rgb, fields)
        self.files.append(dict(meta, path=rel, kind=meta.get("kind", "point PLY (Gaussian centres)"), vertices=n,
                               ids_source=meta.get("ids_source", "gaussian_id = checkpoint row"),
                               _check={"ids": ids, "xyz": xyz, "palette": palette}))

    def column(self, name, kind, values, layer, quantity):
        """Register one per-Gaussian debug column (visual_debug.GAUSSIAN_COLUMN_KINDS) over all N Gaussians."""
        self.columns.append({"name": name, "kind": kind, "values": np.asarray(values), "layer": layer,
                             "quantity": quantity})

    def gaussian_ply(self, rel, src_ply):
        """Write the registered columns into one copy of the checkpoint 3DGS PLY (gaussians_debug.ply)."""
        n = VD.write_gaussian_debug_ply(src_ply, self.path(rel), self.columns)
        self.files.append({"path": rel, "kind": "3DGS PLY: checkpoint vertex records + debug columns", "vertices": n,
                           "source_ply": os.path.abspath(src_ply),
                           "columns": [{k: c[k] for k in ("name", "kind", "layer", "quantity")} for c in self.columns],
                           "column_kinds": {k: v[1] for k, v in VD.GAUSSIAN_COLUMN_KINDS.items()},
                           "_gaussian_check": src_ply})

    def edge_ply(self, rel, xyz, i, j, rgb, edge_fields=(), point_fields=(), **meta):
        nv, ne = VD.write_colored_edge_ply(self.path(rel), xyz, i, j, rgb, edge_fields, point_fields)
        self.files.append(dict(meta, path=rel, kind=meta.get("kind", "line-set PLY"), vertices=nv, edges=ne))


def _debug_digest(payload):
    import hashlib
    return hashlib.sha256(VD.stable_json(payload).encode()).hexdigest()


def stage_debug_field(dataset, geometry, out, cfg, semantic_id=None, object_id=None, debug_dir=None, views=None,
                      scales=None, command=None, compare_object_id=None):
    """Run the visual debugger (module doc) -> stage entry dict (status DONE / FAILED, debug folder).
    compare_object_id: a second extraction of the same field shown side by side in the contrastive layer."""
    import torch
    from fruit3dgspp import pipeline as P
    from fruit3dgspp.features.encoders import VISUAL_SPACE_ID, space_scale
    from fruit3dgspp.features.field_access import open_field, stored_variants
    from fruit3dgspp.features.lifting import default_pipe
    from fruit3dgspp.io import write_json
    from fruit3dgspp.progress import phase
    from fruit3dgspp.reconstruction import scene_geometry_arrays
    dbg = cfg["debug"]
    log = P.make_logger(out, "debug_field")
    with P._Stage(cfg) as entry:
        with P._audit(cfg) as hits:
            scene, gaussians, cams, g_hash, c_hash = P._load_geometry(dataset, geometry, cfg, entry=entry)
            _, held, _ = P._view_split(scene, cfg)
            means = scene_geometry_arrays(gaussians)["means"].astype(np.float32)
            N = len(means)
            sem = srec = None
            orec = None
            if object_id:
                from fruit3dgspp.object_extraction import objects_dir
                from fruit3dgspp.io import read_json
                orec = read_json(os.path.join(objects_dir(out, object_id), "objects.json"))
                if semantic_id and semantic_id != orec["semantic_id"]:
                    raise ValueError("--object-id {} was extracted on {}, not --semantic-id {}".format(
                        object_id, orec["semantic_id"], semantic_id))
                semantic_id = orec["semantic_id"]
                if (orec.get("geometry_hash"), orec.get("camera_hash")) != (g_hash, c_hash):
                    raise ValueError("--object-id {} was extracted on other geometry / cameras".format(object_id))
            crec = None
            if compare_object_id:
                if not object_id:
                    raise ValueError("--compare-object-id needs --object-id")
                crec = read_json(os.path.join(objects_dir(out, compare_object_id), "objects.json"))
                if (crec.get("geometry_hash"), crec.get("camera_hash")) != (g_hash, c_hash):
                    raise ValueError("--compare-object-id {} was extracted on other geometry / cameras".format(
                        compare_object_id))
            if semantic_id:
                from fruit3dgspp.object_extraction import load_semantic
                sem, srec = load_semantic(out, semantic_id)
                if len(sem["class"]) != N:
                    raise ValueError("semantic field {} has {} rows, the scene {}".format(semantic_id,
                                                                                         len(sem["class"]), N))
            base_space = space_scale(srec["space_id"])[0] if srec else VISUAL_SPACE_ID
            want = scales or dbg["scales"] or sorted(set([1] + list(cfg["features"].get("scales") or [1])))
            spaces, missing_scales = available_scales(out, base_space, want)
            # [] = full + every stored pca<d> variant of each scale (resolved per scale in _field_layer)
            variants = ["full"] + [v for v in dbg["variants"] if v != "full"] if dbg["variants"] else []
            sel = select_views(cams, held, views, dbg["view_count"], dbg["heldout_views"])
            payload = {"version": DEBUG_VERSION, "geometry_hash": g_hash, "camera_hash": c_hash,
                       "semantic_id": semantic_id, "semantic_digest": srec["input_digest"] if srec else None,
                       "object_id": object_id, "object_digest": orec["input_digest"] if orec else None,
                       "compare_object_id": compare_object_id,
                       "compare_digest": crec["input_digest"] if crec else None,
                       "spaces": spaces, "variants": variants, "views": [c.image_name for c, _, _ in sel],
                       "debug": {k: v for k, v in dbg.items()}, "problem_views": dbg["problem_views"]}
            debug_id = "dbg_" + _debug_digest(payload)[:10]
            root = debug_dir or os.path.join(out, "debug")
            final = os.path.join(root, debug_id)
            partial = os.path.join(root, "." + debug_id + ".partial")
            shutil.rmtree(partial, ignore_errors=True)
            os.makedirs(partial)
            wr = _Writer(partial)
            log("[debug-field] {} -> {} ({} views, scales {}, variants {}, semantic {}, objects {})".format(
                out, final, len(sel), [s for s, _ in spaces], variants, semantic_id, object_id))
            manifest = {"debug_id": debug_id, "version": DEBUG_VERSION, "status": "RUNNING", "out": os.path.abspath(out),
                        "dataset": os.path.abspath(dataset), "geometry": os.path.abspath(geometry),
                        "geometry_hash": g_hash, "camera_hash": c_hash, "semantic_id": semantic_id,
                        "object_id": object_id, "command": command or " ".join(sys.argv),
                        "started": time.strftime("%Y-%m-%d %H:%M:%S"), "palette": dbg["palette"],
                        "camera_order": [c.image_name for c in cams], "layers": {}, "input_payload": payload}
            pipe = default_pipe()
            try:
                problem = []
                scorer = None
                if srec is not None:
                    try:
                        from fruit3dgspp.object_extraction import scorer_from_record
                        scorer = scorer_from_record(out, cfg, srec)
                    except ValueError as e:
                        manifest["direct_evidence_unavailable"] = str(e)
                if scorer is not None and dbg["problem_views"] > 0:
                    rows = view_disagreement_scores(cams, gaussians, pipe, out, srec["space_id"], sem, scorer,
                                                    dbg["min_known"], log)
                    write_json(wr.path("semantics/problem_views.json"), {
                        "rule": "direct token class (semantic field text scorer) != rendered field class, fraction "
                                "of covered valid tokens; top debug.problem_views not already selected",
                        "views": rows})
                    chosen = {c.image_name for c, _, _ in sel}
                    by = {c.image_name: c for c in cams}
                    for r in sorted(rows, key=lambda r: -r["disagreement"]):
                        if len(problem) >= dbg["problem_views"]:
                            break
                        if r["image_name"] not in chosen:
                            problem.append((by[r["image_name"]], "feature",
                                            "problem view: disagreement {:.3f}".format(r["disagreement"])))
                sel = sel + problem
                manifest["views"] = [{"image_name": c.image_name, "role": role, "reason": why,
                                      "folder": _stem(c, role), "render_size": [int(c.image_height), int(c.image_width)]}
                                     for c, role, why in sel]
                photos = {}
                for cam, role, _ in sel:
                    with torch.no_grad():
                        photos[cam.image_name] = (cam.original_image.detach().clamp(0, 1).permute(1, 2, 0)
                                                  .cpu().numpy() * 255).astype(np.uint8)
                fruit_px = {}
                sem_ctx = None
                if sem is not None:
                    sem_ctx = _semantic_layer(wr, manifest, cfg, sem, srec, sel, photos, gaussians, pipe, means,
                                              geometry, scorer, out, log)
                    fruit_px = sem_ctx["fruit_px"]
                if dbg["feature_renders"] or dbg["gaussian_ply"]:
                    _field_layer(wr, manifest, cfg, out, spaces, missing_scales, variants, sel, photos, gaussians,
                                 pipe, means, g_hash, c_hash, sem, fruit_px, open_field, stored_variants, log)
                if orec is not None:
                    _association_layer(wr, manifest, cfg, out, object_id, orec, sel, photos, gaussians, pipe, sem,
                                       srec, log)
                    _instance_layer(wr, manifest, cfg, out, object_id, orec, sel, photos, gaussians, pipe, means,
                                    sem, g_hash, c_hash, log)
                    if orec["backend"] in ("contrastive", "contrastive_mv"):
                        from fruit3dgspp.contrastive_debug import contrastive_layer
                        contrastive_layer(wr, manifest, cfg, out, object_id, orec, sel, photos, cams, gaussians,
                                          pipe, means, sem, compare_object_id, log)
                else:
                    manifest["layers"]["association"] = {"status": "UNAVAILABLE (no --object-id)"}
                    manifest["layers"]["instances"] = {"status": "UNAVAILABLE (no --object-id)"}
                if dbg["gaussian_ply"] and wr.columns:
                    from fruit3dgspp.reconstruction import checkpoint_ply_path
                    with phase("[debug-field] gaussians_debug.ply ({} debug columns)".format(len(wr.columns)), log):
                        wr.gaussian_ply("gaussians_debug.ply",
                                        checkpoint_ply_path(geometry, cfg["geometry"]["iteration"])[0])
                P._check_unchanged(cfg, gaussians, cams, g_hash, c_hash)
                manifest["validation"] = _validate(wr)
                manifest["status"] = "DONE" if not manifest["validation"]["problems"] else "DONE_WITH_PROBLEMS"
            except Exception as e:
                manifest["status"] = "FAILED"
                manifest["error"] = "{}: {}".format(type(e).__name__, e)
                _finish(wr, manifest, write_json)
                failed = final + ".FAILED"
                shutil.rmtree(failed, ignore_errors=True)
                os.replace(partial, failed)
                log("[debug-field] FAILED ({}); partial output kept in {}".format(manifest["error"], failed))
                raise
            _finish(wr, manifest, write_json)
            if os.path.isdir(final):
                shutil.rmtree(final)          # same inputs (same id): the previous output is replaced, never mixed
            os.replace(partial, final)
        entry["mask_files_opened"] = list(hits)
        entry.update(status=manifest["status"], debug_id=debug_id, debug_dir=os.path.abspath(final),
                     validation_problems=len(manifest["validation"]["problems"]))
    P.record_stage(out, "debug_field/" + debug_id, entry)
    log("[debug-field] {}: {} files, validation problems {}; open {}/index.html; 3D layers: "
        "python tools/view_debug.py {}".format(manifest["status"], len(wr.files),
                                               len(manifest["validation"]["problems"]), final, final))
    return entry


def _stem(cam, role):
    """View folder name: image stem (+ _heldout)."""
    return os.path.splitext(cam.image_name)[0] + ("_heldout" if role == "heldout" else "")


def _finish(wr, manifest, write_json):
    """palette.json, manifest.json (files without internal check data), index.html, summary.md."""
    manifest["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    manifest["files"] = [{k: v for k, v in f.items() if not k.startswith("_")} for f in wr.files]
    write_json(os.path.join(wr.root, "palette.json"), {
        "order": list(VD.PALETTE_ORDER), "colors": manifest["palette"],
        "note": "UNKNOWN is a status, not a fifth class; no_mass = no observed valid mass"})
    write_json(os.path.join(wr.root, "manifest.json"), manifest)
    VD.write_gallery(wr.root, manifest)


def _validate(wr):
    """Reopen every written PNG / PLY: sizes, parse, counts, ids, coordinates, palette -> dict."""
    probs, checked = [], 0
    for f in wr.files:
        p = os.path.join(wr.root, f["path"])
        checked += 1
        if f["path"].endswith(".png"):
            r = VD.validate_png(p, f.get("size_hw"))
        elif f["path"].endswith(".ply") and "_gaussian_check" in f:
            r = VD.validate_gaussian_debug_ply(p, f["_gaussian_check"], wr.columns)
        elif f["path"].endswith(".ply"):
            if "_check" in f:
                c = f["_check"]
                r = VD.validate_ply(p, f.get("vertices"), c["xyz"], c["ids"], c["palette"])
            else:
                r = VD.validate_ply(p, f.get("vertices", f.get("gaussians")))
        else:
            r = VD.validate_json(p)
        if not r["ok"]:
            probs.append("{}: {}".format(f["path"], "; ".join(r["problems"])))
    return {"checked": checked, "problems": probs,
            "rule": "PNG opens and single renders match the camera render size; gaussians_debug.ply parses, has "
                    "the checkpoint's vertex count and unchanged properties, every debug column equals its source; "
                    "line-set PLYs parse with finite values; JSON / JSONL parse"}


# ------------------------------------------------------------------ layers

def _semantic_layer(wr, manifest, cfg, sem, srec, sel, photos, gaussians, pipe, means, geometry, scorer, out, log):
    """semantics/: sem_* columns of gaussians_debug.ply, renders, soft probabilities, changes, direct evidence,
    optional native subsets."""
    from fruit3dgspp.features.grid import pixel_token_index
    from fruit3dgspp.io import read_feature_map
    from fruit3dgspp.progress import progress
    from fruit3dgspp.visualization import caption, colorize_scalar, render_channels
    dbg = cfg["debug"]
    pal = dbg["palette"]
    palA = VD.palette_array(pal)
    Pf = np.asarray(sem["p_final"], np.float32)
    valid = np.asarray(sem["valid"], bool) & np.all(np.isfinite(Pf), axis=1)
    cls = np.asarray(sem["class"], np.int64)
    status = np.asarray(sem["status"], np.int64)
    srt = np.sort(np.where(valid[:, None], Pf, 0), axis=1)
    margin = np.where(valid, srt[:, -1] - srt[:, -2], np.nan).astype(np.float32)
    notes = []
    arrays = {}
    scales_s = sorted(int(k[len("class_s"):]) for k in sem if k.startswith("class_s"))
    if 1 in scales_s:
        arrays["global"] = (sem["class_s1"].astype(np.int64), sem["valid_s1"].astype(bool), sem.get("p_s1"))
    else:
        arrays["global"] = (cls, valid, Pf)
        notes.append("single-scale semantic field: global == fused classes (no per-scale arrays stored; only "
                     "sem_fused_class written)")
    for s in scales_s:
        if s > 1:
            arrays["local{}".format(s)] = (sem["class_s{}".format(s)].astype(np.int64),
                                           sem["valid_s{}".format(s)].astype(bool), sem.get("p_s{}".format(s)))
    arrays["fused"] = (cls, valid, Pf)
    if not any(k.startswith("local") for k in arrays):
        notes.append("no local-scale class arrays in this semantic field: no sem_local<s>_class columns")
    for name, (c, v, _) in arrays.items():
        if name == "global" and 1 not in scales_s:
            continue                                     # identical to the fused classes: not stored twice
        wr.column("sem_{}_class".format(name), "class", np.where(v, np.where(c >= 0, np.clip(c, 0, 3), -1), -2),
                  "semantics", "{} hard class".format(name))
    wr.column("sem_p_fruit", "scalar", np.where(valid, Pf[:, 1], np.nan), "semantics",
              "fused P(target_fruit); NaN: no valid evidence")
    wr.column("sem_status", "code", status, "semantics", "semantic status (0 known; other codes: UNKNOWN reasons)")
    wr.column("sem_margin", "scalar", margin, "semantics", "class margin; NaN: no valid evidence")
    if "reliability_view" in sem:
        rel, rel_name = np.asarray(sem["reliability_view"], np.float32), "view-evidence reliability"
    elif "fusion_weight_total" in sem:
        rel, rel_name = np.asarray(sem["fusion_weight_total"], np.float32), "total fusion weight"
    else:
        rel, rel_name = margin, "class margin (no fusion reliability stored)"
    wr.column("sem_reliability", "scalar", np.where(np.isfinite(rel), rel, np.nan), "semantics", rel_name)
    cg, vg = arrays["global"][0], arrays["global"][1]
    changed = np.where(vg, cg, -2) != np.where(valid, cls, -2)
    wr.column("sem_class_changed", "flag", changed, "semantics", "global -> fused class changed")
    notes.append("class changes global -> fused: {} Gaussians".format(int(changed.sum())))
    if dbg["native_gaussian_subsets"]:
        from fruit3dgspp.export import write_gaussian_subsets
        from fruit3dgspp.reconstruction import checkpoint_ply_path
        from plyfile import PlyData
        ply, _ = checkpoint_ply_path(geometry, cfg["geometry"]["iteration"])
        subs = write_gaussian_subsets(ply, os.path.dirname(wr.path("semantics/native_gaussians/fruit.ply")), [
            ("fruit.ply", cls == 1), ("leaf.ply", cls == 2), ("wood.ply", cls == 3),
            ("foreground.ply", np.isin(cls, (1, 2, 3)))])
        ref_props = PlyData.read(ply).elements[0].data.dtype.names
        for name, rec in subs.items():
            back = PlyData.read(rec["path"]).elements[0].data
            ok = len(back) == rec["gaussians"] and back.dtype.names == ref_props
            wr.files.append({"path": "semantics/native_gaussians/" + name, "kind": "native 3DGS subset "
                             "(original checkpoint records, SH / opacity unchanged)", "gaussians": rec["gaussians"],
                             "reload_check": "ok" if ok else "FAILED", "source": "fused class"})
            if not ok:
                notes.append("native subset {} failed the reload check".format(name))
    fruit_px = {}
    if dbg["semantic_renders"]:
        for cam, role, _ in progress(sel, "[debug-field] semantic renders", unit="view"):
            rgb = photos[cam.image_name]
            H, W = rgb.shape[:2]
            vd = "semantics/views/{}/".format(_stem(cam, role))
            labs = {}
            for name, (c, v, _) in arrays.items():
                lab, _ = class_render(cam, gaussians, pipe, c, v, dbg["min_known"])
                labs[name] = lab
                wr.png(vd + "{}_classes.png".format(name), palA[lab], (H, W), layer="semantics", view=cam.image_name,
                       role=role)
            lf = labs["fused"]
            fruit_px[cam.image_name] = lf == 1
            ov = overlay(rgb, palA[lf].astype(np.float64), lf < 5)
            wr.png(vd + "fused_overlay.png", ov, (H, W), layer="semantics", view=cam.image_name, role=role)
            V, cov, _ = render_channels(cam, gaussians, pipe, np.c_[np.nan_to_num(Pf), np.nan_to_num(margin)],
                                        valid, dbg["min_known"])
            soft = [caption(colorize_scalar(V[k], 0, 1), "P({}) probability [0,1]".format(VD.CLASS_ORDER[k]))
                    for k in range(4)]
            soft.append(caption(colorize_scalar(V[4], 0, 1), "class margin top1-top2 [0,1]"))
            soft.append(caption(colorize_scalar(cov, 0, 1), "valid coverage [0,1]"))
            for k in range(4):
                wr.png(vd + "p_{}.png".format(VD.CLASS_ORDER[k]), colorize_scalar(V[k], 0, 1), (H, W),
                       layer="semantics", view=cam.image_name, role=role, range=[0, 1])
            wr.png(vd + "soft_panel.png", _tile_grid(soft, 3), layer="semantics", view=cam.image_name, role=role)
            tiles = [caption(rgb, "RGB {}{}".format(cam.image_name, " (HELD-OUT)" if role == "heldout" else "")),
                     caption(ov, "fused classes over RGB")]
            for name in arrays:
                tiles.append(caption(palA[labs[name]], "{} classes (magenta UNKNOWN, black no mass)".format(name)))
            if "global" in labs and arrays["global"][0] is not cls:
                ch = labs["global"] != lf
                chimg = (rgb * 0.35).astype(np.uint8)
                chimg[ch] = palA[lf][ch]
                tiles.append(caption(chimg, "changed global->fused (fused colour)"))
                wr.png(vd + "change_global_to_fused.png", chimg, (H, W), layer="semantics", view=cam.image_name,
                       role=role)
            if scorer is not None:
                try:
                    fmap, _ = read_feature_map(out, srec["space_id"], cam.image_name)
                    g = fmap.grid
                    T = g.grid_h * g.grid_w
                    F = np.asarray(fmap.features, np.float32).reshape(T, -1)
                    F = F / np.maximum(np.linalg.norm(F, axis=1, keepdims=True), 1e-12)
                    tv = np.asarray(fmap.valid).reshape(-1)
                    Pd = np.zeros((T, 4))
                    Pd[tv] = scorer.all(F[tv])[4]
                    sd = np.sort(Pd, 1)
                    tl = np.where(tv, np.argmax(Pd, 1), 5)
                    tl = np.where(tv & (sd[:, -1] - sd[:, -2] < cfg["semantic_field"]["min_margin"]), 4, tl)
                    tok = pixel_token_index(g, H, W)
                    dimg = token_image(palA[tl], tok)
                    tiles.append(caption(dimg, "direct 2D token evidence (field scorer)"))
                    wr.png(vd + "direct_token_classes.png", dimg, (H, W), layer="semantics", view=cam.image_name,
                           role=role, note="2D token classes of the semantic field's own scorer (not lifted)")
                except FileNotFoundError:
                    tiles.append(caption((rgb * 0.2).astype(np.uint8), "no cached 2D tokens (held-out view)"))
            tiles.append(caption(_legend_tile(pal, H, W), "fixed palette"))
            wr.png(vd + "panel.png", _tile_grid(tiles, 3), layer="semantics", view=cam.image_name, role=role)
    wr.png("semantics/legend.png", VD.legend_image(pal), layer="semantics")
    manifest["layers"]["semantics"] = {"status": "DONE", "semantic_id": srec["semantic_id"],
                                       "space_id": srec["space_id"], "arrays": list(arrays), "notes": notes,
                                       "fusion": srec.get("fusion")}
    return {"fruit_px": fruit_px}


def _field_layer(wr, manifest, cfg, out, spaces, missing_scales, variants, sel, photos, gaussians, pipe, means,
                 g_hash, c_hash, sem, fruit_px, open_field, stored_variants, log):
    """field/: fixed PCA basis, per-(scale, variant) field_* columns of gaussians_debug.ply, per-view token
    comparisons and crops."""
    from fruit3dgspp.features.grid import pixel_token_index
    from fruit3dgspp.features.patch_contributions import view_patch_contributions
    from fruit3dgspp.io import read_feature_map, write_json
    from fruit3dgspp.progress import progress
    from fruit3dgspp.visualization import caption, colorize_scalar, render_channels
    dbg = cfg["debug"]
    notes = ["missing lifted scale {} ({}): not rendered".format(s, sp) for s, sp in missing_scales]
    if not spaces:
        manifest["layers"]["field"] = {"status": "UNAVAILABLE (no lifted field for the requested scales)",
                                       "notes": notes}
        return
    feat_views = [(c, r) for c, r, _ in sel if r == "feature"]
    # ---- one visualization basis for the base space, from 2D tokens of every selected feature view and scale
    seed = int(cfg["execution"]["seed"])
    per = max(1, int(dbg["pca_samples"]) // max(1, len(feat_views) * len(spaces)))
    samples = []
    for s, sp in spaces:
        for k, (cam, _) in enumerate(feat_views):
            try:
                fmap, _ = read_feature_map(out, sp, cam.image_name)
            except FileNotFoundError:
                continue
            F = np.asarray(fmap.features, np.float32).reshape(-1, fmap.features.shape[-1])
            v = np.nonzero(np.asarray(fmap.valid).reshape(-1))[0]
            samples.append(F[v[VD.sample_indices(len(v), per, seed + 1000 * s + k)]])
    if not samples:
        manifest["layers"]["field"] = {"status": "UNAVAILABLE (no cached 2D tokens for the selected views)",
                                       "notes": notes}
        return
    basis = VD.fit_pca_basis(np.concatenate(samples, 0))
    np.savez(wr.path("pca_basis.npz"), mean=basis["mean"], basis=basis["basis"], lo=basis["lo"], hi=basis["hi"])
    write_json(wr.path("pca_visualization.json"), VD.dumps_basis_meta(
        basis, spaces[0][1].split(".local")[0], [s for s, _ in spaces], [c.image_name for c, _ in feat_views]))
    roi = None
    if sem is not None:
        Pf = np.asarray(sem["p_final"], np.float32)
        roi = (np.asarray(sem["class"]) == 1) | ((np.asarray(sem["class"]) < 0) & np.asarray(sem["valid"], bool) &
                                                  (np.argmax(np.nan_to_num(Pf), 1) == 1))
    metrics, crops_by_view = [], {}
    for s, sp in spaces:
        have = ["full"] + stored_variants(out, sp)
        fvs = {}
        for var in (variants or have):
            if var not in have:
                notes.append("scale {}: variant {} not stored (run compress --dims {})".format(s, var, var[3:]))
                continue
            fvs[var] = open_field(out, sp, var, g_hash, c_hash)
        comps = {}
        for var, fv in fvs.items():
            P_, cos = field_pass(fv, basis, ref=fvs["full"] if var != "full" else None)
            comps[var] = P_
            if dbg["gaussian_ply"]:
                wr.column("field_s{}_{}_pca".format(s, var), "rgb", VD.components_to_rgb(P_, basis), "field",
                          "fixed visualization PCA (basis {}) of the lifted feature, scale {}, {} (not classes)".format(
                              basis["hash"], s, var))
                if roi is not None and not any(c["name"] == "field_fruit_roi" for c in wr.columns):
                    wr.column("field_fruit_roi", "flag", roi, "field",
                              "fruit ROI (class target or UNKNOWN with fruit argmax)")
            if cos is not None:
                if dbg["gaussian_ply"]:
                    wr.column("field_s{}_{}_compression_err".format(s, var), "scalar",
                              np.where(np.isfinite(cos), 1.0 - cos, np.nan), "field",
                              "1 - cos(full, decoded {}); NaN: no valid feature".format(var))
                q = np.nanpercentile(cos, [1, 5, 25, 50]) if np.isfinite(cos).any() else [np.nan] * 4
                notes.append("scale {} {}: cos(full, decoded) p01 {:.4f} p05 {:.4f} p25 {:.4f} p50 {:.4f}".format(
                    s, var, *q))
            if var == "full" and s == spaces[0][0] and dbg["gaussian_ply"]:
                wr.column("field_n_views", "count", np.asarray(fv.n_views, np.int64), "field",
                          "feature views supporting the lift")
                wr.column("field_support", "scalar", np.asarray(fv.support, np.float32), "field",
                          "lift support (accumulated contribution weight)")
                wr.column("field_dispersion", "scalar",
                          np.where(np.asarray(fv.valid, bool), np.asarray(fv.dispersion, np.float32), np.nan),
                          "field", "lift dispersion 1 - |weighted resultant| of the per-view features; NaN: invalid")
        if not dbg["feature_renders"]:
            continue
        for cam, role in progress([(c, r) for c, r, _ in sel], "[debug-field] feature renders scale {}".format(s),
                                  unit="view"):
            rgb = photos[cam.image_name]
            H, W = rgb.shape[:2]
            vd = "field/views/{}/scale{}_".format(_stem(cam, role), s)
            try:
                fmap, _ = read_feature_map(out, sp, cam.image_name)
            except FileNotFoundError:
                notes.append("{} scale {}: no cached 2D tokens ({} view): token comparison skipped".format(
                    cam.image_name, s, role))
                for var, P_ in comps.items():
                    V, cov, _ = render_channels(cam, gaussians, pipe, np.nan_to_num(P_), np.isfinite(P_[:, 0]),
                                                dbg["min_known"])
                    sp_img = VD.components_to_rgb(V.reshape(3, -1).T, basis).reshape(H, W, 3)
                    wr.png(vd + "{}_splatted_pca.png".format(var), sp_img, (H, W), layer="field", view=cam.image_name,
                           role=role, scale=s, variant=var)
                continue
            g = fmap.grid
            T = g.grid_h * g.grid_w
            F2 = np.asarray(fmap.features, np.float32).reshape(T, -1)
            v2 = np.asarray(fmap.valid).reshape(-1).astype(bool)
            F2 = F2 / np.maximum(np.linalg.norm(F2, axis=1, keepdims=True), 1e-12)
            F2[~v2] = 0.0
            tok = pixel_token_index(g, H, W)
            grid_b = token_grid_mask(tok)
            c2d = VD.components_to_rgb(VD.project(F2, basis), basis)
            img2d = token_image(c2d, tok)
            contrib = view_patch_contributions(cam, gaussians, pipe, g)
            area = np.asarray(contrib["area"], np.float64)
            wr.png("field/views/{}/rgb.png".format(_stem(cam, role)), rgb, (H, W), layer="field", view=cam.image_name,
                   role=role)
            wr.png(vd + "dino2d_pca.png", img2d, (H, W), layer="field", view=cam.image_name, role=role, scale=s,
                   pitch_px=float(W) / g.grid_w, basis_hash=basis["hash"])
            for var, fv in fvs.items():
                R, bv = rendered_token_features(contrib, fv, T)
                cov_t = bv / np.maximum(area, 1e-12)
                nr = np.linalg.norm(R, axis=1)
                covered = v2 & (cov_t >= dbg["min_known"]) & (nr > 0)
                cos_t = np.full(T, np.nan)
                cos_t[covered] = np.sum(R[covered] * F2[covered], 1) / nr[covered]
                cr = VD.components_to_rgb(VD.project(R, basis), basis)
                cr[~covered] = 0
                img_r = token_image(cr, tok)
                cos_img = colorize_scalar(np.where(tok >= 0, cos_t[np.maximum(tok, 0)], np.nan), 0, 1)
                cov_img = colorize_scalar(np.where(tok >= 0, cov_t[np.maximum(tok, 0)], np.nan), 0, 1)
                V, _, _ = render_channels(cam, gaussians, pipe, np.nan_to_num(comps[var]),
                                          np.isfinite(comps[var][:, 0]), dbg["min_known"])
                sp_img = VD.components_to_rgb(V.reshape(3, -1).T, basis).reshape(H, W, 3)
                for nm, im in (("rendered_token_pca", img_r), ("splatted_pca", sp_img), ("cosine", cos_img),
                               ("coverage", cov_img)):
                    wr.png(vd + "{}_{}.png".format(var, nm), im, (H, W), layer="field", view=cam.image_name,
                           role=role, scale=s, variant=var, basis_hash=basis["hash"])
                tiles = [caption(rgb, "RGB {} ({})".format(cam.image_name, role)),
                         caption(img2d, "2D DINOv3 tokens s{} PCA (pitch {:.1f}px, D={})".format(
                             s, float(W) / g.grid_w, F2.shape[1])),
                         caption(img_r, "rendered 3D field tokens {} (black: cov<{})".format(var, dbg["min_known"])),
                         caption(sp_img, "pixel splat of PCA coords (mean, not renormalised)"),
                         caption(cos_img, "cos(rendered, 2D) high-dim, viridis [0,1]"),
                         caption(cov_img, "valid coverage per token [0,1]")]
                wr.png(vd + "{}_panel.png".format(var), _tile_grid(tiles, 3), layer="field", view=cam.image_name,
                       role=role, scale=s, variant=var)
                cv = cos_t[covered]
                metrics.append({"image_name": cam.image_name, "role": role, "scale": s, "variant": var,
                                "tokens": int(T), "covered_tokens": int(covered.sum()),
                                "median_cos": round(float(np.median(cv)), 4) if cv.size else None,
                                "p10_cos": round(float(np.percentile(cv, 10)), 4) if cv.size else None})
                key = cam.image_name
                if key not in crops_by_view:
                    pr = None
                    if key in fruit_px:
                        m = (tok >= 0)
                        fr = np.bincount(tok[m], weights=fruit_px[key][m].astype(float), minlength=T) / \
                            np.maximum(np.bincount(tok[m], minlength=T), 1)
                        pr = fr >= 0.5
                    crops_by_view[key] = crop_windows(cos_t, covered, tok, pr, int(dbg["crop_count"]),
                                                      float(W) / g.grid_w, H, W)
                wins, _ = crops_by_view[key]
                for ci, (y0, y1, x0, x1, t, cval) in enumerate(wins):
                    sc = max(1, int(256 // max(1, y1 - y0)))
                    parts = []
                    for im in (rgb, img2d, img_r, cos_img):
                        c = im[y0:y1, x0:x1].copy()
                        gb = grid_b[y0:y1, x0:x1]
                        c[gb] = (0.5 * c[gb] + 127).astype(np.uint8)
                        parts.append(np.kron(c, np.ones((sc, sc, 1), np.uint8)))
                    wr.png(vd + "{}_crop{}.png".format(var, ci), np.concatenate(parts, 1), layer="field",
                           view=cam.image_name, role=role, scale=s, variant=var, window=[y0, y1, x0, x1],
                           token=t, cos_at_selection=cval,
                           note="RGB | 2D PCA | rendered PCA | cosine, token grid overlay, x{} nearest".format(sc))
    manifest["field_view_metrics"] = metrics
    manifest["crop_windows"] = {k: {"windows": [list(w) for w in v[0]], "rule": v[1]} for k, v in crops_by_view.items()}
    manifest["layers"]["field"] = {"status": "DONE", "spaces": [sp for _, sp in spaces],
                                   "variants": variants or "full + every stored pca variant",
                                   "basis_hash": basis["hash"], "notes": notes}


def _mcm_dirs(out, object_id, orec):
    """(mcm diagnostics folder, parent mcm object id, growth folder or None) of an mcm / mcm_grow extraction."""
    from fruit3dgspp.object_extraction import objects_dir
    if orec["backend"] == "mcm":
        return os.path.join(objects_dir(out, object_id), "mcm"), object_id, None
    if orec["backend"] == "mcm_grow":
        pid = (orec.get("segmentation") or {}).get("parent_object_id")
        if not pid:
            raise ValueError("mcm_grow extraction {} does not record its parent".format(object_id))
        return os.path.join(objects_dir(out, pid), "mcm"), pid, os.path.join(objects_dir(out, object_id), "growth")
    return None, None, None


def _association_layer(wr, manifest, cfg, out, object_id, orec, sel, photos, gaussians, pipe, sem, srec, log):
    """association/: region evidence, diagnostics, recomputed per-view panels."""
    import json
    from scipy import ndimage
    from fruit3dgspp.io import read_json, write_json
    from fruit3dgspp.progress import progress
    from fruit3dgspp import visualization as Vz
    mdir, pid, _ = _mcm_dirs(out, object_id, orec)
    if mdir is None or not os.path.isfile(os.path.join(mdir, "regions_global.json")):
        manifest["layers"]["association"] = {"status": "UNAVAILABLE (backend {} has no MCM association)".format(
            orec["backend"])}
        return
    rg = read_json(os.path.join(mdir, "regions_global.json"))
    ae = np.load(os.path.join(mdir, "association_edges.npz"))
    votes = np.load(os.path.join(mdir, "votes.npz"))
    n = 0
    with open(wr.path("association/region_evidence.jsonl"), "w") as fh:
        for vw in rg["views"]:
            for r in vw["regions"]:
                fh.write(json.dumps(dict(r, view=vw["view"]), default=str) + "\n")
                n += 1
    wr.files.append({"path": "association/region_evidence.jsonl", "kind": "jsonl", "regions": n})
    regs = [dict(r, view=vw["view"]) for vw in rg["views"] for r in vw["regions"]]
    sv = np.asarray(votes["support_views"]) if "support_views" in votes.files else None
    inst = np.asarray(votes["instance_id"])
    objs = sorted(int(k) for k in np.unique(inst[inst >= 0]))
    per_obj = []
    for k in objs:
        mine = [r for r in regs if r.get("object_id") == k]
        per_obj.append({"object_id": k, "regions": len(mine), "views": len({r["view"] for r in mine}),
                        "gaussians": int((inst == k).sum()),
                        "median_support_views": float(np.median(sv[inst == k])) if sv is not None else None})
    dis = sorted([r for r in regs if r.get("direct_rendered_disagree")],
                 key=lambda r: -float(r.get("conf_direct", 0) or 0))[:20]
    st = ae["status"]
    write_json(wr.path("association/diagnostics.json"), {
        "parent_object_id": pid, "regions": len(regs),
        "target_regions": sum(1 for r in regs if r.get("class") == 1),
        "ambiguous_regions": sum(1 for r in regs if r.get("ambiguous_association")),
        "composite_regions": sum(1 for r in regs if r.get("composite_association")),
        "edges_by_status": {str(k): int((st == k).sum()) for k in np.unique(st)},
        "edge_status_codes": rg.get("edge_status_codes"), "info": rg.get("info"),
        "objects": per_obj,
        "lowest_support_objects": sorted(per_obj, key=lambda o: (o["median_support_views"] or 0, o["gaussians"]))[:5],
        "largest_direct_rendered_disagreements": dis,
        "selection_rules": {"lowest_support_objects": "ascending median votes.support_views over members",
                            "largest_direct_rendered_disagreements": "regions whose direct and rendered winners "
                                                                      "differ, by direct confidence"}})
    wr.files.append({"path": "association/diagnostics.json", "kind": "json"})
    notes = []
    if not cfg["debug"]["association_renders"]:
        manifest["layers"]["association"] = {"status": "DONE (renders disabled)", "parent_object_id": pid}
        return
    # recompute the regions of the selected feature views with the extraction's code and recorded settings
    from fruit3dgspp.features import mcm_regions as MR
    from fruit3dgspp.reasoning import mcm_instances as MI
    man_path = os.path.join(out, "manifest.json")
    stage = read_json(man_path)["stages"].get("object_extract/" + pid, {}) if os.path.isfile(man_path) else {}
    rcfg = {k: dict(v) if isinstance(v, dict) else v for k, v in cfg.items()}
    if stage.get("config"):
        from fruit3dgspp.config import INTRODUCED_DEFAULTS
        for sec in ("mcm", "semantic_field"):
            # keys the recorded configuration predates take their earlier-behaviour value (what the extraction
            # actually ran with), never the value of the current debug configuration
            rcfg[sec] = dict(cfg[sec], **INTRODUCED_DEFAULTS.get(sec, {}))
            rcfg[sec].update(stage["config"].get(sec, {}))
    else:
        notes.append("parent stage configuration not recorded: current mcm settings used (panels flagged)")
    rdir, man = MR.load_regions(out, rg["info"]["region_id"])
    scorer = None
    if rcfg["mcm"].get("proposal_score_mode") == "direct_and_rendered":
        from fruit3dgspp.object_extraction import scorer_from_record
        scorer = scorer_from_record(out, rcfg, srec)
    Pf = np.asarray(sem["p_final"], np.float32)
    known = (np.asarray(sem["valid"], bool) & (np.asarray(sem["status"]) == 0)).astype(np.float32)
    stored = {vw["view"]: vw["regions"] for vw in rg["views"]}
    pal = Vz.label_colors(4096)
    palA = VD.palette_array(cfg["debug"]["palette"])
    to_obj_color = lambda o: pal[int(o) % 4096]               # noqa: E731 - same colours as the extraction panels
    for cam, role, _ in progress([x for x in sel if x[1] == "feature"], "[debug-field] association panels",
                                 unit="view"):
        if cam.image_name not in man["views"]:
            notes.append("{}: not in the proposal cache".format(cam.image_name))
            continue
        vr = MI.view_regions(cam, rdir, man, gaussians, pipe, out, srec, Pf, known, rcfg, scorer)
        res, rgb = vr["res"], photos[cam.image_name]
        lab = res["label"]
        H, W = lab.shape
        recs = stored.get(cam.image_name, [])
        match = len(recs) == len(res["regions"]) and all(
            r.get("class") == reg.cls for r, reg in zip(recs, res["regions"]))
        if not match:
            notes.append("{}: recomputed regions ({}) differ from the stored extraction ({}): association ids "
                         "not drawn".format(cam.image_name, len(res["regions"]), len(recs)))
        dim = (rgb * 0.5).astype(np.uint8)
        p_sam = dim.copy()
        for m in vr["masks"]:
            sl = m.slices()
            p_sam[sl][m.crop & ~ndimage.binary_erosion(m.crop)] = 255
        p_reg = rgb.copy()
        p_reg[MI._outline(lab)] = [255, 255, 0]
        p_rc, p_obj, p_dis = dim.copy(), dim.copy(), dim.copy()
        for k, reg in enumerate(res["regions"]):
            sm = lab == k
            p_rc[sm] = palA[reg.cls] if reg.cls >= 0 else palA[4]
            if reg.stats.get("direct_rendered_disagree"):
                p_dis[sm] = [255, 60, 60]
            if match:
                r = recs[k]
                if r.get("ambiguous_association"):
                    p_obj[sm] = palA[4]
                elif r.get("object_id") is not None:
                    p_obj[sm] = to_obj_color(r["object_id"])
                elif r.get("candidate_cluster") is not None:
                    p_obj[sm] = (0.5 * dim[sm] + 100).astype(np.uint8)
                if r.get("composite_association"):
                    p_obj[sm & MI._outline(sm)] = [0, 255, 255]
        p_obj[MI._outline(lab)] = 0
        direct = rcfg["mcm"].get("proposal_score_mode") == "direct_and_rendered"
        tiles = [Vz.caption(rgb, "RGB {}".format(cam.image_name)),
                 Vz.caption(p_sam, "SAM proposals ({})".format(len(vr["masks"]))),
                 Vz.caption(p_reg, "regions after arbitration + merge ({})".format(len(res["regions"]))),
                 Vz.caption(p_rc, "region class ({}; magenta: not confident)".format(
                     "direct+rendered fused" if direct else "rendered field")),
                 Vz.caption(p_dis, "red: direct vs rendered winner differ" if direct else
                            "direct scoring off in this extraction"),
                 Vz.caption(p_obj, "objects (magenta ambiguous, cyan composite, grey unaccepted)" if match else
                            "MISMATCH with stored extraction: ids not drawn")]
        wr.png("association/views/{}/panel.png".format(_stem(cam, role)), _tile_grid(tiles, 3), layer="association",
               view=cam.image_name, role=role, matches_stored_extraction=bool(match))
    manifest["layers"]["association"] = {"status": "DONE", "parent_object_id": pid, "notes": notes}


def _instance_layer(wr, manifest, cfg, out, object_id, orec, sel, photos, gaussians, pipe, means, sem, g_hash,
                    c_hash, log):
    """instances/: cores, reconciled, grown, origins, candidates, confidence, OBB / centres, affinity edges."""
    from fruit3dgspp.object_extraction import objects_dir
    from fruit3dgspp.progress import progress
    from fruit3dgspp import visualization as Vz
    dbg = cfg["debug"]
    pal = Vz.label_colors(4096)
    odir = objects_dir(out, object_id)
    lab = np.load(os.path.join(odir, "object_labels.npz"))
    final = lab["instance_id"].astype(np.int64)
    N = len(means)
    mdir, pid, gdir = _mcm_dirs(out, object_id, orec)
    notes = []
    sem_cls = np.asarray(sem["class"], np.int64)
    roi = (final >= 0) | (sem_cls == 1) | (sem_cls < 0) & np.asarray(sem["valid"], bool)
    gl = None
    if gdir is not None and os.path.isfile(os.path.join(gdir, "labels.npz")):
        gl = dict(np.load(os.path.join(gdir, "labels.npz")))
    parent_cores = final.copy()
    reconciled = final.copy()
    origin = np.where(final >= 0, 1, 0).astype(np.int64)
    if gl is not None:
        parent_cores = gl.get("parent_seed_instance", gl["seed_instance"]).astype(np.int64)
        reconciled = gl["seed_instance"].astype(np.int64)
        if "growth_origin" in gl:
            origin = gl["growth_origin"].astype(np.int64)
        else:
            origin = np.where(reconciled >= 0, 1, np.where(final >= 0, 2, 0))
            notes.append("growth artifact predates growth_origin: origins derived (core / grown only)")
        roi |= gl["eligible"].astype(bool)
    elif orec["backend"] != "mcm":
        notes.append("backend {}: no MCM cores / growth stages".format(orec["backend"]))
    mcm_like = orec["backend"] in ("mcm", "mcm_grow")
    if dbg["gaussian_ply"] and mcm_like:
        wr.column("inst_parent_core", "id", parent_cores, "instances", "parent MCM accepted core instance (-1 none)")
        wr.column("inst_reconciled_core", "id", reconciled, "instances", "reconciled core instance (-1 none)")
    if dbg["gaussian_ply"]:
        wr.column("inst_final", "id", final, "instances", "final instance of {} (-1 none)".format(object_id))
    if dbg["gaussian_ply"] and mcm_like:
        wr.column("inst_growth_origin", "code", origin, "instances",
                  "0 none, 1 core, 2 grown known, 3 recovered UNKNOWN, 4 merged core")
        wr.column("inst_roi", "flag", roi, "instances", "instance ROI (final members, target fruit, valid UNKNOWN, "
                                                        "growth-eligible)")
        if gl is not None:
            bs, ss = gl["best_score"].astype(np.float32), gl["second_score"].astype(np.float32)
            wr.column("inst_seedless_candidate", "id", gl["candidate_id"].astype(np.int64), "instances",
                      "seedless candidate (hypothesis only, never counted; -1 none)")
            wr.column("inst_score_margin", "scalar",
                      np.where(np.isfinite(bs) & np.isfinite(ss), ss - bs, np.nan), "instances",
                      "geodesic score margin J_second - J_best; NaN: one or no label")
            wr.column("inst_final_reason", "code", gl["final_reason"].astype(np.int64), "instances",
                      "growth final reason code (growth/manifest.json reason_codes)")
        else:
            notes.append("no growth artifact: no seedless-candidate / score-margin columns")
    objs = orec.get("objects", [])
    pts, kinds, oid = [], [], []
    corners, ei, ej, ecol = [], [], [], []
    for o in objs:
        k = int(o["object_id"])
        for kind, p in ((0, o.get("observed_centroid")), (1, (o.get("observed_surface_obb") or {}).get("center")),
                        (2, o.get("physical_center_estimate"))):
            if p is not None:
                pts.append(p)
                kinds.append(kind)
                oid.append(k)
        b = o.get("observed_surface_obb")
        if b:
            base = len(corners) * 8
            corners.append(Vz.obb_corners(b["center"], b["rotation_matrix"], b["extent"]))
            for a, c in Vz.BOX_EDGES:
                ei.append(base + a)
                ej.append(base + c)
                ecol.append(pal[k % 4096])
    if pts:
        kc = np.array([[255, 255, 255], [255, 200, 0], [255, 0, 200]], np.uint8)
        wr.ply("instances/obb_centers.ply", np.asarray(pts, np.float32), kc[np.asarray(kinds)],
               [("object_id", np.asarray(oid)), ("kind", np.asarray(kinds))], layer="instances",
               quantity="0 observed centroid (white), 1 observed OBB centre (gold), 2 physical centre estimate "
                        "from the fitted shape (magenta)", ids_source="object_id")
    if corners:
        wr.edge_ply("instances/obb_boxes.ply", np.concatenate(corners, 0), np.asarray(ei), np.asarray(ej),
                    np.asarray(ecol, np.uint8), layer="instances", quantity="observed-surface OBBs (line set)")
    if not objs:
        notes.append("no accepted object: no OBB / centre exported (empty prediction, reported as such)")
    ia = os.path.join(mdir, "instance_affinity.npz") if mdir else None
    if not mcm_like:
        notes.append("backend {}: cores, origins, signed edges and renders are in the contrastive layer".format(
            orec["backend"]))
    elif ia and os.path.isfile(ia):
        from fruit3dgspp.pipeline import load_graph
        g, _ = load_graph(out, g_hash, c_hash)
        gi, gj = g["i"].astype(np.int64), g["j"].astype(np.int64)
        ev = np.load(ia)
        idx = ev["edge_index"].astype(np.int64)
        a, rr, hard = ev["affinity"], ev["reliability"], ev["hard_instance_boundary"].astype(bool)
        keep = np.nonzero((rr > 0) | hard)[0]
        cap = 200000
        if len(keep) > cap:
            keep = keep[np.lexsort((-rr[keep], ~hard[keep]))][:cap]
            notes.append("instance affinity edges capped at {} (hard first, then reliability)".format(cap))
        e = idx[keep]
        col = np.where((a[keep] > 0.55)[:, None], [0, 200, 0], np.where((a[keep] < 0.45)[:, None], [220, 40, 40],
                                                                            [150, 150, 150]))
        col[hard[keep]] = [0, 220, 255]
        nodes = np.unique(np.r_[gi[e], gj[e]])
        loc = np.full(N, -1, np.int64)
        loc[nodes] = np.arange(len(nodes))
        wr.edge_ply("instances/instance_affinity_edges.ply", means[nodes], loc[gi[e]], loc[gj[e]],
                    col.astype(np.uint8), [("affinity", a[keep].astype(np.float32)),
                                           ("reliability", rr[keep].astype(np.float32)),
                                           ("edge_index", e.astype(np.int32))],
                    [("gaussian_id", nodes.astype(np.int32))], layer="instances",
                    quantity="green SAME (a>0.55), red DIFFERENT (a<0.45), grey uncertain, cyan verified hard "
                             "instance boundary")
    else:
        notes.append("parent has no mcm/instance_affinity.npz (mcm.instance_affinity off): affinity edges not "
                     "exported")
    if dbg["instance_renders"] and mcm_like:
        boxes = [{"center": o["observed_surface_obb"]["center"], "R": o["observed_surface_obb"]["rotation_matrix"],
                  "extent": o["observed_surface_obb"]["extent"]} for o in orec.get("objects", [])
                 if o.get("observed_surface_obb")]
        bcol = [pal[int(o["object_id"]) % 4096] for o in orec.get("objects", []) if o.get("observed_surface_obb")]
        for cam, role, _ in progress(sel, "[debug-field] instance renders", unit="view"):
            rgb = photos[cam.image_name]
            H, W = rgb.shape[:2]
            vd = "instances/views/{}/".format(_stem(cam, role))
            core_img = Vz.render_label_colors(cam, gaussians, pipe, parent_cores, rgb)
            fin_img = Vz.render_label_colors(cam, gaussians, pipe, final, rgb)
            fin_box = Vz.draw_obbs(fin_img, cam, boxes, bcol)
            Vo, cov, _ = Vz.render_channels(cam, gaussians, pipe, np.eye(5, dtype=np.float32)[np.clip(origin, 0, 4)],
                                            np.ones(N, np.float32), dbg["min_known"])
            ol = np.argmax(np.nan_to_num(Vo, nan=-1), 0)
            org = overlay(rgb, ORIGIN_COLORS[ol].astype(np.float64), np.isfinite(Vo[0]) & (ol > 0))
            for nm, im in (("cores", core_img), ("final", fin_img), ("final_obb", fin_box), ("origins", org)):
                wr.png(vd + nm + ".png", im, (H, W), layer="instances", view=cam.image_name, role=role)
            tiles = [Vz.caption(rgb, "RGB {} ({})".format(cam.image_name, role)),
                     Vz.caption(core_img, "parent MCM cores"), Vz.caption(fin_img, "final instances"),
                     Vz.caption(fin_box, "final + observed OBBs"),
                     Vz.caption(org, "origin: blue core, green grown, orange recovered UNKNOWN, white merged")]
            wr.png(vd + "panel.png", _tile_grid(tiles, 3), layer="instances", view=cam.image_name, role=role)
    manifest["layers"]["instances"] = {"status": "DONE", "backend": orec["backend"], "parent_object_id": pid,
                                       "objects": len(orec.get("objects", [])), "notes": notes}
