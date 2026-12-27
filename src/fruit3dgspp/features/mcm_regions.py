"""MCM region proposals (Stage A) and per-view local regions (Stage B) of the MCM integration.

Stage A, `propose-regions` (a SAM-capable environment; no legacy renderer is imported):
    class-agnostic SAM1 automatic-mask proposals for exactly the FEATURE views of a semantic field
    (semantic.json view_roles: features and not held out), one image at a time ->
    <out>/regions/<region_id>/
        regions.json        manifest: SAM model type, checkpoint sha256, segment_anything source fingerprint,
                            settings, pinned MCM upstream, view list with image sha256 / size, per-view
                            file sha256, semantic fields whose view split it was checked against, timing
        views/<stem>.npz    lossless proposals on the ORIGINAL image grid: inclusive bbox [R, 4], bit-packed
                            cropped masks (offsets [R + 1], bits), area, SAM predicted_iou / stability_score
                            (model estimates, not measured IoU), crop_box, point_coords, source_id
    The region id hashes image bytes, view list, model and settings, NOT the semantic field, so one cache
    serves zero-shot and one-shot fields with identical images and view split (validated on use).
    Proposals are SAM outputs on RGB: not class labels, not ground truth, not supervision.

Stage B (object-extract --backend mcm, legacy env; numpy / OpenCV only in this module):
    verified loading (file sha256, path confined to <out>/regions, no mask-folder path), nearest-neighbour
    mapping of the discrete masks to the render grid, region class scores from the rendered four-class
    field, cached-DINO token pooling, deterministic overlap arbitration into disjoint pieces, then the MCM
    hierarchical merge (third_party.mcm.merge legacy rule) with class gates -> a disjoint label image per
    view (-1 = no region) and one record per region.

    Order: overlap arbitration runs BEFORE the merge. Merging raw, overlapping SAM masks lets a nested parent
    absorb its children wholesale (two lemons inside one parent mask would become one region, and the
    "shared boundary" of a nested pair is the whole child, not a boundary); on disjoint pieces the upstream
    boundary / contact evidence measures what it was designed for.
"""

import hashlib
import os
import sys
import time

import numpy as np

from fruit3dgspp.contracts import BlockedError
from fruit3dgspp.io import MASK_PATH_PATTERN, image_stem, read_json, sha256_file, write_json
from fruit3dgspp.run_ids import feature_views  # noqa: F401 - shared with the id resolver
from fruit3dgspp.third_party.mcm import UPSTREAM
from fruit3dgspp.third_party.mcm import merge as M

REGIONS_VERSION = "1"
SAM_SETTINGS = ("sam_model_type", "points_per_side", "points_per_batch", "crop_n_layers", "pred_iou_thresh",
                "stability_score_thresh", "box_nms_thresh", "min_mask_region_area", "min_area_px")
TARGET = 1          # reasoning.semantic_classes.TARGET (kept literal: this module must import in any env)


# ------------------------------------------------------------------ cropped masks

class RegionMask(object):
    """Boolean image mask stored as its inclusive bbox (x0, y0, x1, y1) and the cropped array.

    crop has shape [y1 - y0 + 1, x1 - x0 + 1]; every row and column of it holds at least one True pixel
    (tight bbox) unless built with tight=False.
    """
    __slots__ = ("bbox", "crop")

    def __init__(self, bbox, crop):
        self.bbox = tuple(int(v) for v in bbox)
        self.crop = np.asarray(crop, dtype=bool)

    @classmethod
    def from_window(cls, crop, x0, y0):
        """Tight RegionMask of a boolean window placed at (x0, y0); None when empty."""
        crop = np.asarray(crop, dtype=bool)
        rows, cols = np.nonzero(crop.any(1))[0], np.nonzero(crop.any(0))[0]
        if rows.size == 0:
            return None
        r0, r1, c0, c1 = rows[0], rows[-1], cols[0], cols[-1]
        return cls((x0 + c0, y0 + r0, x0 + c1, y0 + r1), crop[r0:r1 + 1, c0:c1 + 1])

    @classmethod
    def from_full(cls, full):
        """Tight RegionMask of a full-image boolean mask; None when empty."""
        return cls.from_window(full, 0, 0)

    @property
    def area(self):
        return int(self.crop.sum())

    def slices(self):
        """(row slice, column slice) of the bbox in the full image."""
        x0, y0, x1, y1 = self.bbox
        return slice(y0, y1 + 1), slice(x0, x1 + 1)

    def full(self, H, W):
        """[H, W] bool image."""
        out = np.zeros((H, W), bool)
        out[self.slices()] = self.crop
        return out

    def window(self, box):
        """This mask inside window box (x0, y0, x1, y1) (inclusive), as a bool array of the window's shape."""
        wx0, wy0, wx1, wy1 = box
        out = np.zeros((wy1 - wy0 + 1, wx1 - wx0 + 1), bool)
        x0, y0, x1, y1 = self.bbox
        ix0, iy0, ix1, iy1 = max(x0, wx0), max(y0, wy0), min(x1, wx1), min(y1, wy1)
        if ix0 <= ix1 and iy0 <= iy1:
            out[iy0 - wy0:iy1 - wy0 + 1, ix0 - wx0:ix1 - wx0 + 1] = \
                self.crop[iy0 - y0:iy1 - y0 + 1, ix0 - x0:ix1 - x0 + 1]
        return out


def union_box(boxes, margin=0, H=None, W=None):
    """Inclusive box covering `boxes`, grown by `margin` and clamped to the image when H, W are given."""
    b = np.asarray(boxes, dtype=np.int64).reshape(-1, 4)
    x0, y0 = int(b[:, 0].min()) - margin, int(b[:, 1].min()) - margin
    x1, y1 = int(b[:, 2].max()) + margin, int(b[:, 3].max()) + margin
    if H is not None:
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W - 1, x1), min(H - 1, y1)
    return x0, y0, x1, y1


def union_masks(a, b):
    """RegionMask of the pixel union of two masks."""
    box = union_box([a.bbox, b.bbox])
    return RegionMask.from_window(a.window(box) | b.window(box), box[0], box[1])


def pack_masks(masks):
    """Lossless arrays of a list of RegionMask: bbox [R, 4] int32, offsets [R + 1] int64, bits uint8."""
    bbox = np.array([m.bbox for m in masks], dtype=np.int32).reshape(-1, 4)
    chunks = [np.packbits(m.crop.ravel()) for m in masks]
    offsets = np.zeros(len(masks) + 1, np.int64)
    offsets[1:] = np.cumsum([len(c) for c in chunks]) if chunks else []
    bits = np.concatenate(chunks) if chunks else np.zeros(0, np.uint8)
    return {"bbox": bbox, "offsets": offsets, "bits": bits}


def unpack_masks(bbox, offsets, bits):
    """Inverse of pack_masks -> list of RegionMask."""
    out = []
    for k in range(len(bbox)):
        x0, y0, x1, y1 = (int(v) for v in bbox[k])
        h, w = y1 - y0 + 1, x1 - x0 + 1
        crop = np.unpackbits(bits[offsets[k]:offsets[k + 1]])[:h * w].reshape(h, w).astype(bool)
        out.append(RegionMask((x0, y0, x1, y1), crop))
    return out


# ------------------------------------------------------------------ Stage A: SAM proposals

def regions_dir(out, region_id):
    """<out>/regions/<region_id>."""
    return os.path.join(out, "regions", region_id)


def import_sam(sam_repo=""):
    """(segment_anything module, its package folder); sam_repo (a folder holding segment_anything/) goes on sys.path.

    Raises BlockedError when the package cannot be imported, or when another segment_anything than the one
    in sam_repo is already imported (never silently mixed).
    """
    if sam_repo:
        if not os.path.isfile(os.path.join(sam_repo, "segment_anything", "__init__.py")):
            raise BlockedError("mcm.sam_repo {} holds no segment_anything package".format(sam_repo))
        if sam_repo not in sys.path:
            sys.path.insert(0, sam_repo)
    try:
        import segment_anything
    except ImportError as e:
        raise BlockedError("segment_anything (SAM1) is not importable in this environment ({}); set mcm.sam_repo to "
                           "a folder containing the segment_anything package or use an environment that has it"
                           .format(e))
    pkg = os.path.dirname(os.path.abspath(segment_anything.__file__))
    if sam_repo and not pkg.startswith(os.path.abspath(sam_repo) + os.sep):
        raise BlockedError("another segment_anything is already imported ({}), not the one of mcm.sam_repo".format(pkg))
    return segment_anything, pkg


def source_fingerprint(pkg_dir):
    """sha1 over the relative path and bytes of every .py file of a package (the code version actually used)."""
    h = hashlib.sha1()
    for root, dirs, files in os.walk(pkg_dir):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        for f in sorted(files):
            if f.endswith(".py"):
                p = os.path.join(root, f)
                h.update(os.path.relpath(p, pkg_dir).encode())
                with open(p, "rb") as fh:
                    h.update(fh.read())
    return h.hexdigest()


def sam_generator(mc):
    """SAM1 automatic mask generator of the configured checkpoint (adapted from upstream sam_refiner.py).

    No auto-tuning and no device fallback: a missing checkpoint / package / CUDA is BLOCKED.
    """
    sa, _ = import_sam(mc["sam_repo"])
    ckpt = mc["sam_checkpoint"]
    if not ckpt or not os.path.isfile(ckpt):
        raise BlockedError("mcm.sam_checkpoint is not an existing file: {!r}".format(ckpt))
    import torch
    device = mc["sam_device"]
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise BlockedError("mcm.sam_device {} requested but CUDA is not available".format(device))
    sam = sa.sam_model_registry[mc["sam_model_type"]](checkpoint=ckpt)
    sam.to(device)
    sam.eval()
    return sa.SamAutomaticMaskGenerator(
        model=sam, points_per_side=mc["points_per_side"], points_per_batch=mc["points_per_batch"],
        pred_iou_thresh=mc["pred_iou_thresh"], stability_score_thresh=mc["stability_score_thresh"],
        box_nms_thresh=mc["box_nms_thresh"], crop_n_layers=mc["crop_n_layers"],
        min_mask_region_area=mc["min_mask_region_area"], output_mode="binary_mask")


def run_sam(generator, rgb, min_area_px):
    """SAM proposals of one RGB image -> (masks, info arrays, dropped count).

    Every proposal of at least min_area_px pixels is kept, nested / overlapping ones included (the
    semantics decides later); the generator's order is kept and is the source id.
    """
    import torch
    with torch.no_grad():
        raw = generator.generate(np.ascontiguousarray(rgb))
    if isinstance(raw, tuple):
        raw = raw[0]
    masks, iou, stab, crop_box, point = [], [], [], [], []
    dropped = 0
    for d in raw:
        m = RegionMask.from_full(np.asarray(d["segmentation"], bool))
        if m is None or m.area < min_area_px:
            dropped += 1
            continue
        masks.append(m)
        iou.append(float(d.get("predicted_iou", np.nan)))
        stab.append(float(d.get("stability_score", np.nan)))
        crop_box.append(list(d.get("crop_box", [0, 0, 0, 0])))
        pc = d.get("point_coords") or [[np.nan, np.nan]]
        point.append(list(pc[0]))
    info = {"predicted_iou": np.asarray(iou, np.float32), "stability_score": np.asarray(stab, np.float32),
            "area": np.asarray([m.area for m in masks], np.int64),
            "crop_box": np.asarray(crop_box, np.float32).reshape(-1, 4),
            "point_coords": np.asarray(point, np.float32).reshape(-1, 2)}
    return masks, info, dropped


def _check_feature_cache_images(out, space_id, hashes):
    """Compare image sha256 with the feature cache entries of the same views (where they exist)."""
    from fruit3dgspp.io import feature_dir
    checked, missing = [], []
    for name, sha in hashes.items():
        p = os.path.join(feature_dir(out, space_id), image_stem(name) + ".json")
        if not os.path.exists(p):
            missing.append(name)
            continue
        cached = read_json(p).get("image_sha256")
        if cached != sha:
            raise ValueError("image {} differs from the bytes its cached features were extracted from".format(name))
        checked.append(name)
    return {"checked": len(checked), "without_feature_cache": missing}


def manifest_digest(payload):
    """sha1 of a manifest payload (the region id is 'reg_' + its first 10 characters)."""
    import json
    return hashlib.sha1(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def stage_propose_regions(dataset, out, cfg, semantic_id, images_subdir="images", resume=False):
    """propose-regions: SAM proposals of the feature views of `semantic_id` -> <out>/regions/<id> (module doc)."""
    from fruit3dgspp import pipeline as P
    log = P.make_logger(out, "propose_regions")
    with P._Stage(cfg) as entry:
        entry.update(semantic_id=semantic_id)
        with P._audit(cfg) as hits:
            try:
                entry.update(_propose(dataset, out, cfg, semantic_id, images_subdir, resume, log))
                entry["status"] = "DONE"
            except BlockedError as e:
                entry.update(status="BLOCKED", reason=str(e))
                log("[propose-regions] BLOCKED: {}".format(e))
        entry["mask_files_opened"] = list(hits)
    P.record_stage(out, "propose_regions/" + entry.get("region_id", "blocked"), entry)
    return entry


def _propose(dataset, out, cfg, semantic_id, images_subdir, resume, log):
    from fruit3dgspp.features.extract import _load_rgb, registered_images
    from fruit3dgspp.object_extraction import _claim_id, semantic_dir
    from fruit3dgspp.progress import progress
    from fruit3dgspp.provenance import file_fingerprint
    mc = cfg["mcm"]
    spath = os.path.join(semantic_dir(out, semantic_id), "semantic.json")
    if not os.path.exists(spath):
        raise ValueError("no semantic field {} (run semantic-fit first): {}".format(semantic_id, spath))
    srec = read_json(spath)
    views = feature_views(srec)
    if not views:
        raise ValueError("semantic field {} lists no feature views".format(semantic_id))
    reg = dict(registered_images(dataset, images_subdir))
    missing = [v for v in views if v not in reg]
    if missing:
        raise ValueError("feature views not registered in {}: {}".format(dataset, missing))
    foreign = sorted(set(reg) - set(srec["view_roles"]))
    if foreign:
        raise ValueError("registered images without a view role in semantic field {} (another view split?): {}"
                         .format(semantic_id, foreign))
    hashes = {v: sha256_file(reg[v]) for v in views}
    groups = {}
    for v, h in hashes.items():
        groups.setdefault(h, []).append(v)
    cache_check = _check_feature_cache_images(out, srec["space_id"], hashes)
    ck = file_fingerprint(mc["sam_checkpoint"], os.path.join(out, "provenance", "file_sha256.json"))
    if ck is None:
        raise BlockedError("mcm.sam_checkpoint is not an existing file: {!r}".format(mc["sam_checkpoint"]))
    _, pkg = import_sam(mc["sam_repo"])
    payload = {"version": REGIONS_VERSION, "settings": {k: mc[k] for k in SAM_SETTINGS},
               "checkpoint_sha256": ck, "sam_source_sha1": source_fingerprint(pkg), "upstream": UPSTREAM,
               "images_subdir": images_subdir, "views": hashes}
    digest = manifest_digest(payload)
    rid = "reg_" + digest[:10]
    rdir = regions_dir(out, rid)
    mpath = os.path.join(rdir, "regions.json")
    _claim_id(mpath, digest, "region proposals")
    man = read_json(mpath) if os.path.exists(mpath) else {
        "regions_version": REGIONS_VERSION, "region_id": rid, "input_digest": digest, "payload": payload,
        "sam_checkpoint": os.path.abspath(mc["sam_checkpoint"]), "sam_package": pkg, "views": {},
        "semantic_sources": {},
        "note": "class-agnostic SAM proposals generated from RGB (model estimates of quality, not measured IoU); "
                "not class labels, ground truth or supervision"}
    man["semantic_sources"][semantic_id] = {k: srec.get(k) for k in ("input_digest", "geometry_hash", "camera_hash",
                                                                      "space_id")}
    man["duplicate_images"] = [sorted(g) for g in groups.values() if len(g) > 1]
    man["feature_cache_image_check"] = cache_check
    os.makedirs(os.path.join(rdir, "views"), exist_ok=True)
    from fruit3dgspp.progress import memory_note
    gen, computed, skipped, t_load = None, 0, 0, None
    log("[propose-regions] {} feature views -> {} (SAM {} points/side, crop layers {}){}".format(
        len(views), rdir, mc["points_per_side"], mc["crop_n_layers"],
        "; resume: finished views are kept" if resume else ""))
    bar = progress(views, "[propose-regions] SAM", unit="view")
    for v in bar:
        rec = man["views"].get(v)
        f = os.path.join(rdir, "views", image_stem(v) + ".npz")
        if resume and rec and rec["image_sha256"] == hashes[v] and os.path.exists(f) \
                and sha256_file(f) == rec["file_sha256"]:
            skipped += 1
            bar.set_postfix_str("computed {} | kept {}".format(computed, skipped))
            continue
        if gen is None:
            t0 = time.time()
            gen = sam_generator(mc)
            t_load = time.time() - t0
        rgb = _load_rgb(reg[v])
        t0 = time.time()
        masks, info, dropped = run_sam(gen, rgb, mc["min_area_px"])
        dt = time.time() - t0
        np.savez_compressed(f, image_sha256=np.array(hashes[v]), height=rgb.shape[0], width=rgb.shape[1],
                            source_id=np.arange(len(masks), dtype=np.int64), **pack_masks(masks), **info)
        man["views"][v] = {"image_sha256": hashes[v], "height": int(rgb.shape[0]), "width": int(rgb.shape[1]),
                           "file": os.path.relpath(f, rdir), "file_sha256": sha256_file(f),
                           "proposals": len(masks), "dropped_below_min_area": int(dropped), "seconds": dt}
        computed += 1
        write_json(mpath, man)                                  # resumable after every view
        getattr(log, "file", log)("[propose-regions] {}: {} proposals ({} below {} px) in {:.1f}s".format(
            v, len(masks), dropped, mc["min_area_px"], dt))
        bar.set_postfix_str("last {} proposals in {:.0f}s | computed {} | kept {} | {}".format(
            len(masks), dt, computed, skipped, memory_note()))
    man["complete"] = sorted(man["views"]) == views
    man["model_load_seconds"] = t_load
    log("[propose-regions] {} views computed, {} kept from a previous run, {} proposals in total{}".format(
        computed, skipped, int(sum(r["proposals"] for r in man["views"].values())),
        "" if man["complete"] else " (INCOMPLETE: rerun with --resume)"))
    write_json(mpath, man)
    return {"region_id": rid, "output_dir": os.path.abspath(rdir), "views": len(views), "computed": computed,
            "skipped": skipped, "proposals_total": int(sum(r["proposals"] for r in man["views"].values())),
            "checkpoint_sha256": ck}


# ------------------------------------------------------------------ Stage B: verified loading

def load_regions(out, region_id):
    """(folder, manifest) of a proposal cache; refuses an edited manifest (digest of its payload)."""
    rdir = regions_dir(out, region_id)
    p = os.path.join(rdir, "regions.json")
    if not os.path.exists(p):
        raise FileNotFoundError("no region proposals {} (run propose-regions): {}".format(region_id, p))
    man = read_json(p)
    if man.get("region_id") != region_id or man.get("regions_version") != REGIONS_VERSION:
        raise ValueError("region manifest {} is not version {} of {}".format(p, REGIONS_VERSION, region_id))
    if manifest_digest(man["payload"]) != man["input_digest"] or man["input_digest"][:10] != region_id[4:]:
        raise ValueError("region manifest {} does not match its recorded digest".format(p))
    return rdir, man


def check_regions(man, srec, camera_names, dataset):
    """Refuse stale / foreign proposals for a semantic field and camera list; -> {view: image sha256}.

    The proposal views must equal the field's feature views AND the selected cameras, and the dataset
    image bytes must still be the ones the proposals were generated from.
    """
    views = feature_views(srec)
    if not man.get("complete"):
        raise ValueError("region proposals {} are incomplete (rerun propose-regions --resume)".format(man["region_id"]))
    if sorted(man["views"]) != views:
        raise ValueError("region proposals {} cover {} views, the semantic field's feature views are {}".format(
            man["region_id"], len(man["views"]), len(views)))
    if sorted(camera_names) != views:
        raise ValueError("selected cameras differ from the feature views of the semantic field")
    out = {}
    for v in views:
        sha = man["views"][v]["image_sha256"]
        if man["payload"]["views"].get(v) != sha:
            raise ValueError("region manifest entry {} disagrees with its payload".format(v))
        p = os.path.join(dataset, man["payload"]["images_subdir"], v)
        if not os.path.isfile(p) or sha256_file(p) != sha:
            raise ValueError("dataset image {} is not the image the proposals were generated from".format(p))
        out[v] = sha
    return out


def read_view_proposals(rdir, man, name):
    """(masks, info, (H0, W0), file record) of one view, after path and sha256 checks.

    The file must resolve inside the proposal folder (no symlink to anything else, no mask-folder path)
    and have the sha256 recorded when it was generated.
    """
    rec = man["views"][name]
    path = os.path.join(rdir, rec["file"])
    real, root = os.path.realpath(path), os.path.realpath(rdir)
    if not real.startswith(root + os.sep) or MASK_PATH_PATTERN.search(real):
        raise ValueError("proposal file {} resolves outside the generated proposal cache".format(path))
    sha = sha256_file(real)
    if sha != rec["file_sha256"]:
        raise ValueError("proposal file {} changed since propose-regions".format(path))
    with np.load(real) as z:
        if str(z["image_sha256"]) != rec["image_sha256"]:
            raise ValueError("proposal file {} belongs to other image bytes".format(path))
        masks = unpack_masks(z["bbox"], z["offsets"], z["bits"])
        info = {k: z[k] for k in ("predicted_iou", "stability_score", "area", "source_id")}
        H0, W0 = int(z["height"]), int(z["width"])
    return masks, info, (H0, W0), {"path": real, "sha256": sha, "origin": "generated region proposals "
                                   "(propose-regions {})".format(man["region_id"])}


def nearest_index(n_src, n_dst):
    """Source index of every destination pixel centre (nearest neighbour, pixel-centre convention)."""
    return np.minimum(((np.arange(n_dst) + 0.5) * (n_src / float(n_dst))).astype(np.int64), n_src - 1)


def map_masks_nearest(masks, H0, W0, H, W):
    """Discrete masks on the original grid -> the render grid by nearest neighbour (never interpolated).

    Returns (masks, kept source positions); masks that vanish at the render size are dropped.
    """
    r0, r1 = W0 / float(H0), W / float(H)
    if abs(r0 - r1) > 0.01 * r0:
        raise ValueError("proposal image {}x{} and render {}x{} have different aspect ratios".format(W0, H0, W, H))
    if (H0, W0) == (H, W):
        return list(masks), list(range(len(masks)))
    sy, sx = nearest_index(H0, H), nearest_index(W0, W)
    out, kept = [], []
    for k, m in enumerate(masks):
        x0, y0, x1, y1 = m.bbox
        us = np.nonzero((sx >= x0) & (sx <= x1))[0]
        vs = np.nonzero((sy >= y0) & (sy <= y1))[0]
        if us.size == 0 or vs.size == 0:
            continue
        r = RegionMask.from_window(m.crop[np.ix_(sy[vs] - y0, sx[us] - x0)], int(us[0]), int(vs[0]))
        if r is not None:
            out.append(r)
            kept.append(k)
    return out, kept


# ------------------------------------------------------------------ Stage B: per-view evidence

class ViewEvidence(object):
    """Per-pixel evidence of one view at render size (all [H, W] unless noted).

    num: [4, H, W] sum_i beta_i(p) k_i P_i(c) (rendered known-class mass); K: known coverage
    sum_i beta_i k_i; U: unknown coverage; tok: flat cached-token index per pixel (-1 none / invalid);
    F_tok: [T, D] L2-normalised cached tokens; footprint: [T] render pixels per token; depth: robustly
    normalised rendered depth in [0, 1] (NaN = unreliable); depth_grad: its gradient magnitude (NaN =
    no evidence) or None; edge: LoG edge map of the RGB image in [0, 1].
    logp_tok: optional [T, 4] log class probabilities of the view's OWN tokens under the semantic field's text
    scorer (mcm.proposal_score_mode direct_and_rendered); None = rendered evidence only (baseline).
    direct_half: effective pure tokens at which the direct confidence is 1/2.
    fruit_map: optional [H, W] float32 2D fruit decisions of the view (1 fruit, 0 not fruit, -1 no decision), the
    region-fruit stage's self-trained proposal decisions painted smallest-wins (mcm.proposal_score_mode
    region_fruit); None = not used.
    """

    def __init__(self, num, K, U, tok, F_tok, edge, depth=None, depth_grad=None, logp_tok=None, direct_half=4.0,
                 fruit_map=None):
        self.fruit_map = fruit_map
        self.num, self.K, self.U = num, K, U
        self.logp_tok, self.direct_half = logp_tok, float(direct_half)
        self.tok = tok
        self.F_tok = F_tok
        self.footprint = np.bincount(tok[tok >= 0].ravel(), minlength=len(F_tok)) if F_tok is not None else None
        self.edge = edge
        self.depth, self.depth_grad = depth, depth_grad
        self.H, self.W = K.shape


def normalize_depth(D, A, min_alpha):
    """Per-view robust [0, 1] normalisation of the rendered depth on reliable pixels.

    Reliable = accumulated alpha >= min_alpha. Depth is mapped by its 2nd / 98th percentiles and clipped
    (MCM's depth thresholds are on a normalised relative depth); unreliable pixels are NaN. Units stay
    reconstruction units before the normalisation (never converted to metres).

    Returns (depth [H, W] float32 or None, info dict).
    """
    D, A = np.asarray(D, np.float64), np.asarray(A, np.float64)
    ok = (A >= min_alpha) & np.isfinite(D) & (D > 0)
    info = {"reliable_fraction": float(ok.mean()), "min_alpha": min_alpha}
    if ok.sum() < 16:
        info["status"] = "no depth evidence (fewer than 16 reliable pixels)"
        return None, info
    lo, hi = np.percentile(D[ok], [2.0, 98.0])
    info.update(p02=float(lo), p98=float(hi))
    if hi - lo <= 1e-9 * max(abs(hi), 1.0):
        info["status"] = "degenerate depth range: no depth evidence"
        return None, info
    out = np.where(ok, np.clip((D - lo) / (hi - lo), 0.0, 1.0), np.nan).astype(np.float32)
    info["status"] = "ok"
    return out, info


def region_stats(m, ev):
    """Class scores, coverage, pooled DINO descriptor and depth of one region (dict).

    q(c) = sum_p M(p) num_c(p) / sum_p M(p) K(p): the region's known-coverage-weighted mean class
    probability (a 3D field prediction, NOT an independent 2D label). known_frac = sum M K / area (mean
    known coverage), alpha_frac = sum M (K + U) / area. The descriptor pools the cached tokens over the
    region's pixels (weight = covered pixels of each valid token) and is re-normalised; token_purity is
    the pixel-weighted mean fraction of each touched token's footprint inside the region (low for tiny
    regions whose tokens mostly see their surroundings).
    """
    sl = m.slices()
    M_ = m.crop
    area = int(M_.sum())
    k = ev.K[sl][M_].astype(np.float64)
    u = ev.U[sl][M_].astype(np.float64)
    num = ev.num[:, sl[0], sl[1]][:, M_].astype(np.float64)
    kmass = float(k.sum())
    q = num.sum(1) / kmass if kmass > 0 else np.full(4, np.nan)
    st = {"area": area, "bbox": list(m.bbox), "known_mass": kmass, "known_frac": kmass / max(area, 1),
          "alpha_frac": float((k + u).sum()) / max(area, 1), "q": q}
    if np.all(np.isfinite(q)):
        order = np.argsort(-q, kind="stable")
        st.update(winner=int(order[0]), margin=float(q[order[0]] - q[order[1]]))
    else:
        st.update(winner=-1, margin=0.0)
    desc, purity, tok_px = None, 0.0, 0
    if ev.F_tok is not None:
        t = ev.tok[sl][M_]
        t = t[t >= 0]
        tok_px = int(t.size)
        if t.size:
            ids, cnt = np.unique(t, return_counts=True)
            v = (ev.F_tok[ids].astype(np.float64) * cnt[:, None]).sum(0)
            n = np.linalg.norm(v)
            desc = (v / n).astype(np.float32) if n > 0 else None
            purity = float((cnt * (cnt / np.maximum(ev.footprint[ids], 1))).sum() / cnt.sum())
    st.update(descriptor=desc, token_purity=purity, token_pixels=tok_px)
    if getattr(ev, "logp_tok", None) is not None:
        st.update(direct_evidence(st, t if ev.F_tok is not None else np.zeros(0, np.int64), ev))
    if getattr(ev, "fruit_map", None) is not None:
        # share of the region's decided pixels that the 2D region-fruit decisions call fruit (NaN: none decided)
        f = ev.fruit_map[sl][M_]
        f = f[f >= 0]
        st["fruit_2d"] = float(f.mean()) if f.size else float("nan")
    d = ev.depth[sl][M_] if ev.depth is not None else np.zeros(0)
    d = d[np.isfinite(d)]
    st.update(mean_depth=float(d.mean()) if d.size else None, depth_frac=float(d.size) / max(area, 1))
    return st


def direct_evidence(st, t, ev):
    """Direct 2D class evidence of a region from its own tokens, fused with the rendered evidence (opt-in M3).

    t: token index of every region pixel with a valid token. Token k touched by c_k region pixels with footprint
    a_k gets weight c_k (c_k / a_k) (covered pixels x token purity): mixed boundary tokens count less, a small
    fruit without an interior still gets soft weight, never a zero vector. Pooled TOKEN log-probabilities
    (log of the weighted geometric mean; documented choice: pooling logits keeps each token's own decision, a
    pooled descriptor would re-mix the region's background into one feature):
        l_2d = sum_k w_k log p_k / sum_k w_k,  n_pure = sum_k c_k / a_k (effective whole tokens),
        conf_2d = purity * n_pure / (n_pure + direct_half),   conf_3d = known_frac (rendered known coverage).
    The two are complementary, not independent (the 3D field was lifted from the same tokens): a convex pool
    of class-centred logits, q = softmax((conf_3d l_3d + conf_2d l_2d) / (conf_3d + conf_2d)). The rendered q,
    direct q and fused q are kept separately; the fused one decides (winner / margin), so a region whose two
    evidences disagree gets a small margin (not confident) instead of a silent override.

    Returns dict q (fused), q_rendered, q_direct, conf_direct, conf_rendered, n_pure_tokens, direct_rendered_
    disagree, winner, margin.
    """
    from fruit3dgspp.reasoning.multiscale_semantics import centred_logprob
    q3 = np.asarray(st["q"], np.float64)
    out = {"q_rendered": q3, "q_direct": np.full(4, np.nan), "conf_direct": 0.0,
           "conf_rendered": float(st["known_frac"]), "n_pure_tokens": 0.0, "direct_rendered_disagree": False}
    if t.size:
        ids, cnt = np.unique(t, return_counts=True)
        frac = cnt / np.maximum(ev.footprint[ids], 1)
        w = cnt * frac
        lp = ev.logp_tok[ids]
        ok = np.all(np.isfinite(lp), axis=1) & (w > 0)
        if ok.any():
            l2 = (w[ok, None] * lp[ok]).sum(0) / w[ok].sum()
            q2 = np.exp(l2 - l2.max())
            out["q_direct"] = q2 / q2.sum()
            n_pure = float(frac[ok].sum())
            out["n_pure_tokens"] = n_pure
            out["conf_direct"] = float(st["token_purity"] * n_pure / (n_pure + ev.direct_half))
    c3, c2 = out["conf_rendered"] if np.all(np.isfinite(q3)) else 0.0, out["conf_direct"]
    if c3 + c2 <= 0:
        q = np.full(4, np.nan)
    else:
        L = np.zeros(4)
        if c3 > 0:
            L += c3 * centred_logprob(q3[None])[0]
        if c2 > 0:
            L += c2 * centred_logprob(out["q_direct"][None])[0]
        L /= (c3 + c2)
        q = np.exp(L - L.max())
        q /= q.sum()
    if np.all(np.isfinite(q3)) and np.all(np.isfinite(out["q_direct"])):
        out["direct_rendered_disagree"] = bool(np.argmax(q3) != np.argmax(out["q_direct"]))
    out["q"] = q
    if np.all(np.isfinite(q)):
        order = np.argsort(-q, kind="stable")
        out.update(winner=int(order[0]), margin=float(q[order[0]] - q[order[1]]))
    else:
        out.update(winner=-1, margin=0.0)
    return out


def confident(st, mc, min_margin):
    """True when a region has a confident four-class winner (known coverage, winner probability, margin)."""
    return bool(st["winner"] >= 0 and st["known_frac"] >= mc["region_min_known"]
                and st["q"][st["winner"]] >= mc["region_min_target"] and st["margin"] >= min_margin)


def region_class(st, mc, min_margin):
    """Confident winner class id or -1.

    With 2D region-fruit decisions (st["fruit_2d"], mcm.proposal_score_mode region_fruit) they decide the target
    class: share >= mcm.region_fruit_min_share -> target fruit; a region the rendered field calls fruit but the
    2D decisions do not -> -1 (no confident class); otherwise the rendered rule (non-fruit classes).
    """
    f2 = st.get("fruit_2d")
    if f2 is not None and np.isfinite(f2):
        if f2 >= mc.get("region_fruit_min_share", 0.5):
            return TARGET
        if st["winner"] == TARGET:
            return -1
    return int(st["winner"]) if confident(st, mc, min_margin) else -1


# ------------------------------------------------------------------ Stage B: overlap arbitration

def arbitrate(masks, cls, quality, H, W, containment, min_area):
    """Deterministic overlap resolution of (possibly nested) proposals into disjoint pieces.

    Order: confidently classified proposals first, then the others; within each group smaller first (a
    small pure region beats a large parent containing it; a parent keeps only what no child claimed),
    then higher SAM quality, then source position. Each proposal claims its still-free pixels. When two
    confidently classified proposals of DIFFERENT classes overlap without nesting (overlap / smaller area <
    containment) the shared pixels are a true ambiguity: they are released and stay unassigned. The
    claimed pixels of a proposal are split into 8-connected pieces; pieces under min_area pixels are
    dropped (pixels unassigned, recorded).

    Args:
        masks: list of RegionMask (render grid); cls: [R] confident class or -1; quality: [R] SAM quality.

    Returns:
        (label [H, W] int32 piece index or -1, pieces [(RegionMask, source position)], report dict).
    """
    from scipy import ndimage
    R = len(masks)
    areas = np.array([m.area for m in masks], np.int64)
    order = sorted(range(R), key=lambda r: (cls[r] < 0, areas[r], -quality[r], r))
    claim = np.full((H, W), -1, np.int32)
    amb = np.zeros((H, W), bool)
    for r in order:
        sl, Mr = masks[r].slices(), masks[r].crop
        cur = claim[sl]
        taken = Mr & (cur >= 0)
        if taken.any() and cls[r] >= 0:
            for s in np.unique(cur[taken]):
                if cls[s] < 0 or cls[s] == cls[r]:
                    continue
                ov = Mr & (cur == s)
                if ov.sum() / float(min(areas[r], areas[s])) < containment:
                    amb[sl] |= ov
                    cur[ov] = -1                    # released by s as well
        cur[Mr & (cur < 0) & ~amb[sl]] = r
    pieces, dropped, suppressed = [], 0, 0
    eight = np.ones((3, 3), int)
    for r in range(R):
        sl = masks[r].slices()
        own = claim[sl] == r
        if not own.any():
            suppressed += 1
            continue
        lab, n = ndimage.label(own, structure=eight)
        x0, y0 = masks[r].bbox[0], masks[r].bbox[1]
        for c in range(1, n + 1):
            comp = lab == c
            if comp.sum() < min_area:
                dropped += 1
                continue
            pieces.append((RegionMask.from_window(comp, x0, y0), r))
    label = np.full((H, W), -1, np.int32)
    for k, (m, _) in enumerate(pieces):
        sl = m.slices()
        label[sl][m.crop] = k
    rep = {"proposals": R, "pieces": len(pieces), "pieces_dropped_below_min_area": dropped,
           "proposals_fully_suppressed": suppressed, "ambiguous_pixels": int(amb.sum()),
           "unassigned_pixels": int((label < 0).sum()), "min_piece_area": int(min_area)}
    return label, pieces, rep


# ------------------------------------------------------------------ Stage B: MCM merge with class gates

class Region(object):
    """A local region during merging: mask, raw source proposal ids, statistics, confident class."""
    __slots__ = ("rid", "mask", "sources", "stats", "cls", "quality")

    def __init__(self, rid, mask, sources, stats, cls, quality):
        self.rid, self.mask, self.sources, self.stats, self.cls, self.quality = rid, mask, sources, stats, cls, quality


def pair_evidence(a, b, ev, mp):
    """MergeEvidence of two disjoint regions, or None when not adjacent (upstream _build_evidence).

    Adjacent = bbox gap <= max_bbox_gap and a non-empty 1-pixel shared boundary. Computed in the union
    window only (same result as the upstream full-image version: masks are False outside their boxes).
    """
    gap = M.bbox_gap(a.mask.bbox, b.mask.bbox)
    if gap > mp["max_bbox_gap"]:
        return None
    dil = int(mp["adjacency_dilation"])
    box = union_box([a.mask.bbox, b.mask.bbox], max(dil, 1) + 1, ev.H, ev.W)
    A, B = a.mask.window(box), b.mask.window(box)
    boundary = M.binary_dilation(A, 1) & M.binary_dilation(B, 1)
    if not boundary.any():
        return None
    wsl = (slice(box[1], box[3] + 1), slice(box[0], box[2] + 1))
    contact = (M.binary_dilation(A, dil) & M.binary_dilation(B, dil)).sum() / float(max(1, min(a.stats["area"],
                                                                                               b.stats["area"])))
    da, db = a.stats["descriptor"], b.stats["descriptor"]
    cos = float(np.dot(da, db)) if da is not None and db is not None else -1.0
    dd_avail = a.stats["mean_depth"] is not None and b.stats["mean_depth"] is not None
    dbs, dbs_avail = 0.0, False
    if ev.depth_grad is not None:
        g = ev.depth_grad[wsl][boundary]
        g = g[np.isfinite(g)]
        if g.size:
            dbs, dbs_avail = float(g.mean()), True
    return M.MergeEvidence(
        feature_similarity=cos, edge_strength=float(ev.edge[wsl][boundary].mean()), contact_ratio=contact,
        bbox_gap=gap, area_balance=min(a.stats["area"], b.stats["area"]) / float(max(a.stats["area"],
                                                                                    b.stats["area"], 1)),
        depth_difference=abs(a.stats["mean_depth"] - b.stats["mean_depth"]) if dd_avail else 0.0,
        depth_boundary_strength=dbs, depth_available=dd_avail, depth_boundary_available=dbs_avail)


def class_gate(a, b):
    """Reason a pair may not merge on semantic grounds, or None.

    Confidently different classes never merge; a confident target_fruit region merges only with another
    confident target_fruit region (an unknown / unsupported region is never promoted into a fruit).
    """
    if a.cls >= 0 and b.cls >= 0 and a.cls != b.cls:
        return "class_conflict"
    if (a.cls == TARGET) != (b.cls == TARGET):
        return "target_needs_confident_target_partner"
    return None


def merge_decision(a, b, ev, mp):
    """(merge?, score, reason) of the legacy MCM rule plus the target-target geometric gates."""
    if a.cls == TARGET and b.cls == TARGET:
        if ev.contact_ratio < mp["min_contact_ratio"]:
            return False, None, "target_no_contact"
        if ev.depth_boundary_available and ev.depth_boundary_strength > mp["depth_boundary_threshold"]:
            return False, None, "target_depth_separation"
    ok, score = M.legacy_should_merge(
        ev, mp["feature_sim_threshold"], mp["feature_margin"], mp["edge_strength_threshold"], mp["edge_penalty"],
        mp["feature_weight"], mp["depth_diff_threshold"], mp["depth_weight"], mp["depth_boundary_threshold"],
        mp["depth_boundary_weight"])
    return ok, (score if ok else None), (None if ok else "legacy_rule")


def merge_regions(regions, ev, mc, min_margin, max_records=500):
    """MCM hierarchical merge (adapted HierarchicalMaskMerger.merge): best-scoring admissible pair first.

    Pair evidence is cached and recomputed only for pairs involving the newest region; a merged region's
    statistics are recomputed from its pixel union (no double counting). Accepted merges keep their raw
    source ids and evidence; rejections are counted by reason (first `max_records` kept with evidence).

    Returns (regions, report).
    """
    mp = mc["merge"]
    active = {r.rid: r for r in regions}
    next_id = max(active) + 1 if active else 0
    cand, rejected, rej_records, accepted = {}, {}, [], []

    def consider(a, b):
        reason = class_gate(a, b)
        ev_ab = None
        if reason is None:
            ev_ab = pair_evidence(a, b, ev, mp)
            if ev_ab is None:
                return
            ok, score, reason = merge_decision(a, b, ev_ab, mp)
            if ok:
                cand[(min(a.rid, b.rid), max(a.rid, b.rid))] = (score, ev_ab)
                return
        elif M.bbox_gap(a.mask.bbox, b.mask.bbox) > mp["max_bbox_gap"]:
            return                                        # not adjacent: not a rejected candidate
        rejected[reason] = rejected.get(reason, 0) + 1
        if len(rej_records) < max_records:
            rej_records.append({"left_sources": list(a.sources), "right_sources": list(b.sources), "reason": reason,
                                "evidence": None if ev_ab is None else ev_ab.to_dict()})

    ids = sorted(active)
    for x in range(len(ids)):
        for y in range(x + 1, len(ids)):
            consider(active[ids[x]], active[ids[y]])
    it = 0
    while cand and it < mp["max_merge_iterations"]:
        (i, j), (score, ev_ij) = max(cand.items(), key=lambda kv: (kv[1][0], -kv[0][0], -kv[0][1]))
        a, b = active.pop(i), active.pop(j)
        mask = union_masks(a.mask, b.mask)
        st = region_stats(mask, ev)
        new = Region(next_id, mask, a.sources + b.sources, st, region_class(st, mc, min_margin),
                     max(a.quality, b.quality))
        next_id += 1
        accepted.append({"iteration": it, "score": score, "left_sources": list(a.sources),
                         "right_sources": list(b.sources), "evidence": ev_ij.to_dict(),
                         "classes": [a.cls, b.cls, new.cls]})
        for key in [k for k in cand if i in k or j in k]:
            del cand[key]
        for o in sorted(active):
            consider(active[o], new)
        active[new.rid] = new
        it += 1
    out = [active[k] for k in sorted(active)]
    return out, {"initial_regions": len(regions), "final_regions": len(out), "num_merges": len(accepted),
                 "accepted_merges": accepted, "rejected_by_reason": rejected, "rejected_examples": rej_records,
                 "hit_max_iterations": bool(cand)}


def build_view_regions(masks, quality, ev, mc, min_margin, min_area):
    """Stage B of one view: classify proposals, arbitrate overlaps, (optionally) merge -> disjoint regions.

    Args:
        masks: proposals on the render grid (RegionMask); quality: [R] SAM quality (iou * stability);
        ev: ViewEvidence; min_area: minimum piece area in render pixels.

    Returns dict: label [H, W] int32 (region index or -1), regions (list of Region, index = label value),
    proposal_classes [R], arbitration and merge reports.
    """
    st0 = [region_stats(m, ev) for m in masks]
    cls0 = np.array([region_class(s, mc, min_margin) for s in st0], np.int64)
    label0, pieces, arb = arbitrate(masks, cls0, np.asarray(quality, np.float64), ev.H, ev.W, mc["containment"],
                                    min_area)
    regions = []
    for k, (m, src) in enumerate(pieces):
        st = region_stats(m, ev)
        regions.append(Region(k, m, [int(src)], st, region_class(st, mc, min_margin), float(quality[src])))
    mrep = {"enabled": False}
    if mc["local_merge"] and regions:
        regions, mrep = merge_regions(regions, ev, mc, min_margin)
        mrep["enabled"] = True
    label = np.full((ev.H, ev.W), -1, np.int32)
    for k, r in enumerate(regions):
        sl = r.mask.slices()
        label[sl][r.mask.crop] = k
    return {"label": label, "regions": regions, "proposal_classes": cls0, "arbitration": arb, "merge": mrep}


def region_record(r, local_id):
    """JSON-ready record of a final local region (no mask, no descriptor)."""
    s = r.stats
    return {"local_id": int(local_id), "sources": [int(v) for v in r.sources], "area": s["area"], "bbox": s["bbox"],
            "q": [None if not np.isfinite(v) else float(v) for v in s["q"]], "known_frac": s["known_frac"],
            "alpha_frac": s["alpha_frac"], "winner": s["winner"], "margin": s["margin"], "class": int(r.cls),
            "token_purity": s["token_purity"], "token_pixels": s["token_pixels"], "mean_depth": s["mean_depth"],
            "sam_quality": r.quality, **_direct_record(s)}


def _direct_record(s):
    """JSON fields of the direct / rendered / fused region evidence (empty in the baseline rendered mode)."""
    if "q_direct" not in s:
        return {}

    def js(q):
        return [None if not np.isfinite(v) else float(v) for v in q]
    return {"q_rendered": js(s["q_rendered"]), "q_direct": js(s["q_direct"]), "q_fused": js(s["q"]),
            "conf_direct": s["conf_direct"], "conf_rendered": s["conf_rendered"],
            "n_pure_tokens": s["n_pure_tokens"], "direct_rendered_disagree": s["direct_rendered_disagree"]}
