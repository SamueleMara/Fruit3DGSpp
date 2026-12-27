"""Stage orchestration for run_fruit3dgspp.py (I/O and bookkeeping only).

Every stage records into <out>/manifest.json: resolved configuration, Git
revision and dirty files, Python / library versions, input hashes, status
(DONE / BLOCKED / SKIPPED / FAILED with reason), and into <out>/timing.json
its wall time, peak GPU memory and peak process RSS. Messages go to stdout
and <out>/logs/<stage>.log. Stages that touch the frozen geometry verify its
hash before and after running; the mask-free stages run inside
fruit3dgspp.io.mask_access_audit (strict by default). Only `evaluate` reads
ground truth, and it records every file it opened.

Environment per stage:
  inspect, lift, compress, optimize-features, query, instances,
  visualize, evaluate                         -> legacy Fruit3DGS env
  extract, encode-text                        -> modern env (DINOv3)
  encode-image-prompt                         -> any env when every prompt image is a cached
                                                 view, else modern env (DINOv3)
"""

import hashlib
import json
import os
import platform
import resource
import subprocess
import sys
import time

import numpy as np

from fruit3dgspp import SCHEMA_VERSION
from fruit3dgspp.contracts import BlockedError
from fruit3dgspp.io import mask_access_audit, read_json, write_json

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ------------------------------------------------------------------ bookkeeping

def git_state():
    """Revision, dirty files and submodule revisions of the repository."""
    def run(*a):
        try:
            return subprocess.check_output(["git", "-C", REPO] + list(a), stderr=subprocess.DEVNULL).decode().strip()
        except Exception:  # noqa: BLE001 - not a git checkout
            return None
    return {"revision": run("rev-parse", "HEAD"), "dirty": (run("status", "--porcelain") or "").splitlines(),
            "submodules": (run("submodule", "status") or "").splitlines()}


def environment():
    """Python and key library versions of the running interpreter."""
    env = {"python": sys.version.split()[0], "executable": sys.executable, "platform": platform.platform()}
    for m in ("numpy", "scipy", "torch", "plyfile", "hdbscan"):
        try:
            mod = __import__(m)
            env[m] = getattr(mod, "__version__", "?")
        except Exception:  # noqa: BLE001
            pass
    try:
        import torch
        env["cuda"] = torch.version.cuda
        if torch.cuda.is_available():
            env["gpu"] = torch.cuda.get_device_name(0)
    except Exception:  # noqa: BLE001
        pass
    return env


def _peak_gpu_mb():
    try:
        import torch
        return torch.cuda.max_memory_allocated() / 2 ** 20 if torch.cuda.is_available() else None
    except Exception:  # noqa: BLE001
        return None


def record_stage(out, name, entry):
    """Merge a stage entry into <out>/manifest.json and its timing into <out>/timing.json."""
    path = os.path.join(out, "manifest.json")
    man = read_json(path) if os.path.exists(path) else {"schema_version": SCHEMA_VERSION, "stages": {}}
    man["stages"][name] = dict(entry, recorded=time.strftime("%Y-%m-%d %H:%M:%S"))
    write_json(path, man)
    tpath = os.path.join(out, "timing.json")
    timing = read_json(tpath) if os.path.exists(tpath) else {"schema_version": SCHEMA_VERSION, "stages": {}}
    timing["stages"][name] = {"status": entry.get("status"), "seconds": entry.get("seconds"),
                              "peak_gpu_mb": entry.get("peak_gpu_mb"), "peak_rss_mb": entry.get("peak_rss_mb"),
                              "machine": entry.get("environment", {}).get("gpu"),
                              "recorded": time.strftime("%Y-%m-%d %H:%M:%S")}
    write_json(tpath, timing)


def make_logger(out, stage):
    """print + append to <out>/logs/<stage>.log.

    The returned log(msg) also has log.file(msg): append to the log file only (per-item detail lines that
    would break the progress bars on the terminal; the bar shows a live summary instead) and log.path.
    """
    os.makedirs(os.path.join(out, "logs"), exist_ok=True)
    path = os.path.join(out, "logs", stage.replace("/", "__") + ".log")

    def to_file(msg):
        with open(path, "a") as f:
            f.write("{} {}\n".format(time.strftime("%H:%M:%S"), msg))

    def log(msg):
        print(msg, flush=True)
        to_file(msg)
    log.file, log.path = to_file, path
    return log


class _Stage:
    """Context: base entry, timer, GPU peak reset; fills seconds / peaks on exit."""

    def __init__(self, cfg):
        self.entry = {"config": cfg, "git": git_state(), "environment": environment()}

    def __enter__(self):
        self.t0 = time.time()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
        except Exception:  # noqa: BLE001
            pass
        return self.entry

    def __exit__(self, *exc):
        self.entry.update(seconds=time.time() - self.t0, peak_gpu_mb=_peak_gpu_mb(),
                          peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0)
        return False


def _audit(cfg):
    return mask_access_audit(strict=bool(cfg["execution"]["require_no_mask_access"]))


# ------------------------------------------------------------------ geometry helpers (legacy env)

def _load_geometry(dataset, geometry, cfg, split="features", entry=None):
    """Frozen scene and the cameras of one view split (fruit3dgspp.views).

    split: "features" (default, used by every feature stage: held-out views are
    never seen there), "heldout" or "all". The camera hash is that of the
    returned list, so outputs of a held-out run (keyed by it) can never be mixed
    with a full-view run. Without a hold-out rule the feature split is every
    camera and the hash is unchanged. `entry` (a stage record) receives the
    resolved split.

    Returns:
        (scene, gaussians, cameras, geometry hash, camera hash).
    """
    from fruit3dgspp.reconstruction import cameras_hash, geometry_hash, load_frozen_scene
    scene, gaussians, cams = load_frozen_scene(dataset, geometry, cfg["geometry"]["iteration"],
                                               cfg["geometry"]["resolution"])
    feat, held, info = _view_split(scene, cfg)
    if entry is not None:
        entry["views"] = info
    cams = {"features": feat, "heldout": held, "all": cams}[split]
    return scene, gaussians, cams, geometry_hash(gaussians), cameras_hash(cams)


def _view_split(scene, cfg):
    """(feature cameras, held-out cameras, info) of a loaded frozen scene."""
    from fruit3dgspp.reconstruction import scene_cameras
    from fruit3dgspp.views import split_cameras
    return split_cameras(scene_cameras(scene), cfg["views"])


def _check_unchanged(cfg, gaussians, cams, g_hash, c_hash):
    from fruit3dgspp.reconstruction import cameras_hash, geometry_hash
    g2, c2 = geometry_hash(gaussians), cameras_hash(cams)
    if cfg["execution"]["fail_on_geometry_change"] and g2 != g_hash:
        raise RuntimeError("Gaussian tensors changed during the stage (hash mismatch)")
    if cfg["execution"]["fail_on_camera_change"] and c2 != c_hash:
        raise RuntimeError("cameras changed during the stage (hash mismatch)")
    return {"geometry_hash_after": g2, "camera_hash_after": c2}


def available_spaces(out):
    """Feature spaces present in <out>/features (from their index.json)."""
    root = os.path.join(out, "features")
    spaces = []
    if os.path.isdir(root):
        for d in sorted(os.listdir(root)):
            idx = os.path.join(root, d, "index.json")
            if os.path.exists(idx):
                spaces.append(read_json(idx)["space_id"])
    return spaces


def _lifted_spaces(out, variant=""):
    from fruit3dgspp.io import lifted_paths
    return [s for s in available_spaces(out) if os.path.exists(lifted_paths(out, s, variant)[1])]


# ------------------------------------------------------------------ stages: features

def stage_inspect(dataset, geometry, out, cfg):
    """Record the checkpoint, cameras, hashes and dataset layout (no mask is opened)."""
    from fruit3dgspp.reconstruction import checkpoint_ply_path
    with _Stage(cfg) as entry, _audit(cfg) as hits:
        scene, gaussians, cams, g_hash, c_hash = _load_geometry(dataset, geometry, cfg, entry=entry)
        ply, it = checkpoint_ply_path(geometry, cfg["geometry"]["iteration"])
        entry.update(status="DONE", dataset=os.path.abspath(dataset), geometry=os.path.abspath(geometry),
                     checkpoint_ply=ply, iteration=it, num_gaussians=int(gaussians.get_xyz.shape[0]),
                     num_cameras=len(cams), render_size=[int(cams[0].image_height), int(cams[0].image_width)],
                     geometry_hash=g_hash, camera_hash=c_hash,
                     checkpoint_has_semantic_field=bool(gaussians.semantic_mask is not None),
                     dataset_folders=sorted(os.listdir(dataset)),
                     parameterisation={"scale": "log (physical = exp)", "rotation": "quaternion w,x,y,z",
                                       "opacity": "logit (physical = sigmoid)", "color": "SH DC + rest"})
    entry["mask_files_opened"] = list(hits)
    record_stage(out, "inspect", entry)
    return entry


def stage_extract(dataset, out, cfg, images_subdir="images", resume=False):
    """Dense feature extraction (modern env)."""
    from fruit3dgspp.features.extract import extract_dataset
    log = make_logger(out, "extract")
    with _Stage(cfg) as entry, _audit(cfg) as hits:
        try:
            status = extract_dataset(dataset, out, cfg, images_subdir=images_subdir, resume=resume, log=log)
            entry.update(status="DONE", result=status)
        except BlockedError as e:
            entry.update(status="BLOCKED", reason=str(e))
    entry["mask_files_opened"] = list(hits)
    record_stage(out, "extract", entry)
    return entry


def class_set_prompts(cfg, class_set):
    """Every prompt of a class set: "semantic_debugger" (3 classes) or "semantic_field" (4 classes plus the
    background sub-classes of semantic_field.background_subclasses, plus the foreground family with decision
    "threshold"; species filled in from semantic_field.fruit_type)."""
    if class_set == "semantic_debugger":
        from fruit3dgspp.reasoning.semantic_debug import all_prompts
        return all_prompts(cfg["semantic_debugger"]["prompts"])
    if class_set == "semantic_field":
        from fruit3dgspp.reasoning.threshold_detection import scoring_prompts
        return scoring_prompts(cfg["semantic_field"])
    raise ValueError("unknown class set {!r}".format(class_set))


def stage_encode_classes(out, cfg, class_set="semantic_debugger"):
    """Verbatim dino.txt embeddings of a class set's prompt families (modern env).

    Every prompt of the set (class_set_prompts) is encoded as written
    (template "{}"), through the same encode_queries as encode-text; the file
    also records dino.txt's trained logit scale.
    """
    import copy
    from fruit3dgspp.features.extract import encode_queries
    c2 = copy.deepcopy(cfg)
    c2["query"]["prompt_templates"] = ["{}"]
    with _Stage(cfg) as entry:
        entry["class_set"] = class_set
        try:
            emb, base = encode_queries(out, c2, class_set_prompts(cfg, class_set))
            entry.update(status="DONE", path=base, labels=emb.labels, space_id=emb.space_id, templates=["{}"])
        except BlockedError as e:
            entry.update(status="BLOCKED", reason=str(e))
    record_stage(out, "encode_classes" if class_set == "semantic_debugger" else "encode_classes/" + class_set, entry)
    return entry


def stage_encode_text(out, cfg, targets, competitors):
    """Text embeddings for a query (modern env, dino.txt)."""
    from fruit3dgspp.features.extract import encode_queries
    with _Stage(cfg) as entry:
        try:
            emb, base = encode_queries(out, cfg, list(targets) + list(competitors))
            entry.update(status="DONE", path=base, labels=emb.labels, space_id=emb.space_id)
        except BlockedError as e:
            entry.update(status="BLOCKED", reason=str(e))
    record_stage(out, "encode_text", entry)
    return entry


def prompt_dir(out, prompt_id):
    """<out>/prompts/<prompt_id> (labelled-image prompt record)."""
    return os.path.join(out, "prompts", prompt_id)


def load_image_prompt(out, prompt_id):
    """Record (prompt.json) of an encode-image-prompt result; FileNotFoundError if absent."""
    p = os.path.join(prompt_dir(out, prompt_id), "prompt.json")
    if not os.path.exists(p):
        raise FileNotFoundError("no image prompt {} (run encode-image-prompt first): {}".format(prompt_id, p))
    return read_json(p)


def encoder_identity(out, encoder):
    """'<arch>@sha256:<weights hash>' of the DINOv3 backbone that produced a feature map.

    The weights file is hashed once per (path, size, mtime) and memoised in
    <out>/provenance/file_sha256.json; a missing file gives '<arch>@missing:<path>'.
    """
    from fruit3dgspp.provenance import file_fingerprint
    arch = str(encoder.get("arch", "?")).split("_dinotxt")[0]
    path = encoder.get("backbone_weights") or encoder.get("weights")
    sha = file_fingerprint(path, os.path.join(out, "provenance", "file_sha256.json"))
    return "{}@{}".format(arch, "sha256:" + sha if sha else "missing:" + str(path))


def _check_prompt_id_free(out, prompt_id, image_sha256, label_sha256, settings):
    """Refuse to overwrite prompt `prompt_id` with different inputs or settings.

    Re-encoding the same images, labels and settings under the same id is
    allowed (identical content); anything else must get a new id, so stale
    prototypes can never be read under a reused name.
    """
    try:
        old = load_image_prompt(out, prompt_id)
    except FileNotFoundError:
        return
    same = ([r["image_sha256"] for r in old["images"]] == list(image_sha256)
            and old.get("label_image_sha256") == list(label_sha256) and old.get("settings") == settings)
    if not same:
        raise ValueError("prompt id {} already holds a prompt with other images, labels or settings ({}); "
                         "choose another --image-prompt id".format(prompt_id, prompt_dir(out, prompt_id)))


def stage_encode_image_prompt(out, cfg, images, masks, prompt_id=None):
    """Class prototypes from labelled prompt images (fruit3dgspp.features.visual_prompt).

    The label images are the declared input of this stage: they are read
    (and recorded with their hashes) outside the strict mask audit, while the
    prompt-image features are obtained inside it. Writes the prototypes with
    the text-embedding contract (<out>/text) and <out>/prompts/<id>/
    (prompt.json, token samples, a fit check on the prompt images themselves
    and diagnostic panels).

    Args:
        images, masks: equally long lists of prompt image / label image paths.
        prompt_id: id to use (default: hash of image bytes, label bytes and settings).
    """
    from PIL import Image
    from fruit3dgspp import visualization as V
    from fruit3dgspp.contracts import TextEmbeddings
    from fruit3dgspp.features import visual_prompt as VP
    from fruit3dgspp.features.encoders import VISUAL_SPACE_ID
    from fruit3dgspp.features.extract import _load_rgb, prompt_image_features
    from fruit3dgspp.io import sha256_file, write_text_embeddings
    vp = cfg["visual_prompt"]
    if not images or len(images) != len(masks):
        raise ValueError("encode-image-prompt needs as many --prompt-mask as --prompt-image (>= 1)")
    log = make_logger(out, "encode_image_prompt")
    classes = {c["name"]: c["values"] for c in vp["classes"]}
    settings = {k: vp[k] for k in ("classes", "rest_label", "ignore_values", "target", "min_purity",
                                   "other_min_purity", "target_precedence", "target_prototypes", "other_prototypes",
                                   "kmeans_iters")}
    settings.update(seed=cfg["execution"]["seed"], preprocessing=None)
    with _Stage(cfg) as entry:
        # 1. labelled prompt images: the declared, recorded exception to the mask-free audit
        with mask_access_audit(strict=False) as label_files:
            label_maps = [VP.read_label_image(m, classes, vp["rest_label"], vp["ignore_values"]) for m in masks]
            mask_sha = [sha256_file(m) for m in masks]
        names = label_maps[0][1]
        purity = [vp["min_purity"] if n == vp["target"] else vp["other_min_purity"] for n in names]
        # 2. prompt-image features (strict audit: nothing else under a mask folder is opened)
        enc = {}
        with _audit(cfg) as hits:
            feats = [prompt_image_features(p, out, cfg, enc) for p in images]
        from fruit3dgspp.features.extract import preprocessing_record
        settings["preprocessing"] = dict(preprocessing_record(cfg), scale=1)
        # backbone identity: architecture + weights bytes (a prompt from other weights gets another id)
        settings["encoder"] = sorted({encoder_identity(out, f[0].encoder) for f in feats})
        pid = prompt_id or VP.make_prompt_id([f[1]["image_sha256"] for f in feats], mask_sha, settings)
        _check_prompt_id_free(out, pid, [f[1]["image_sha256"] for f in feats], mask_sha, settings)
        samples = {n: [] for n in names}
        per_image, tok_cls = [], []
        for path, mpath, (lab, _), (fmap, src) in zip(images, masks, label_maps, feats):
            D = fmap.features.shape[-1]
            tok = np.asarray(fmap.features, np.float64).reshape(-1, D)
            tok /= np.maximum(np.linalg.norm(tok, axis=1, keepdims=True), 1e-12)
            cov, _ = VP.token_class_coverage(lab, len(names), fmap.grid)
            cls = VP.assign_tokens(cov, fmap.valid.reshape(-1), purity,
                                   names.index(vp["target"]) if vp["target_precedence"] else None)
            tok_cls.append((tok, cls, cov, fmap, lab))
            for k, n in enumerate(names):
                samples[n].append(tok[cls == k])
            per_image.append({"image": os.path.abspath(path), "label_image": os.path.abspath(mpath),
                              "image_name": os.path.basename(path), "feature_source": src["source"],
                              "image_sha256": src["image_sha256"],
                              "label_pixels": {n: int((lab == k).sum()) for k, n in enumerate(names)},
                              "ignored_pixels": int((lab < 0).sum()),
                              "samples": {n: int((cls == k).sum()) for k, n in enumerate(names)}})
        samples = {n: np.concatenate(v) if v else np.zeros((0, 1)) for n, v in samples.items()}
        proto = VP.build_prototypes(samples, names, vp["target"], vp["target_prototypes"], vp["other_prototypes"],
                                    cfg["execution"]["seed"], vp["kmeans_iters"], prefix=pid)
        is_target = np.array([l in proto["targets"] for l in proto["labels"]])
        # fit check on the prompt images themselves (their own labels: training data, NOT an evaluation)
        pdir = prompt_dir(out, pid)
        os.makedirs(pdir, exist_ok=True)
        t_index = names.index(vp["target"])
        colors = np.array([(255, 170, 0) if n == vp["target"] else (60, 110, 230) for n in names], np.uint8)
        for rec, (tok, cls, cov, fmap, lab) in zip(per_image, tok_cls):
            pred = VP.nearest_prototype_target(tok, proto["vectors"], is_target) & fmap.valid.reshape(-1)
            ref = cov[:, t_index] > 0.5
            tp, fp, fn = int((pred & ref).sum()), int((pred & ~ref).sum()), int((~pred & ref).sum())
            rec["fit_on_prompt_tokens"] = {"note": "nearest-prototype target tokens vs the prompt's own majority "
                                                   "labels: a fit check on training data, not an evaluation",
                                           "iou": tp / max(tp + fp + fn, 1), "tp": tp, "fp": fp, "fn": fn}
            rgb = _load_rgb(rec["image"])
            stem = os.path.splitext(rec["image_name"])[0]
            a = V.caption(V.token_label_panel(rgb, fmap.grid, cls, colors, outline=lab == t_index),
                          "prompt samples: orange {} / blue other classes; magenta = label edge".format(vp["target"]))
            b = V.caption(V.token_label_panel(rgb, fmap.grid, np.where(pred, 0, -1), colors[:1], outline=lab == t_index),
                          "FIT on the prompt itself: nearest prototype is {}".format(vp["target"]))
            Image.fromarray(np.concatenate([a, b], axis=1)[::2, ::2]).save(os.path.join(pdir, stem + "_prompt.png"))
        np.savez(os.path.join(pdir, "prototypes.npz"), vectors=proto["vectors"], labels=np.array(proto["labels"]),
                 is_target=is_target)
        emb = TextEmbeddings(labels=proto["labels"], vectors=proto["vectors"], space_id=VISUAL_SPACE_ID,
                             prompts={l: ["labelled image prompt {}".format(pid)] for l in proto["labels"]})
        base = write_text_embeddings(out, emb, pid, {"prompt_source": VP.PROMPT_SOURCE, "prompt_id": pid,
                                                     "targets": proto["targets"], "competitors": proto["competitors"]})
        record = {"prompt_id": pid, "prompt_source": VP.PROMPT_SOURCE, "space_id": VISUAL_SPACE_ID, "scale": 1,
                  "class_names": names, "target_class": vp["target"], "targets": proto["targets"],
                  "competitors": proto["competitors"], "classes": proto["classes"], "settings": settings,
                  "images": per_image, "label_image_sha256": mask_sha, "embeddings": base,
                  "query_requirements": {"query.target_reduce": "max" if len(proto["targets"]) > 1 else "mean or max",
                                         "features.scales": [1]}}
        write_json(os.path.join(pdir, "prompt.json"), record)
        log("[encode-image-prompt] {}: {} target / {} competitor prototypes from {} image(s); samples {}".format(
            pid, len(proto["targets"]), len(proto["competitors"]), len(images),
            {n: c["samples"] for n, c in proto["classes"].items()}))
        entry.update(status="DONE", prompt_id=pid, targets=proto["targets"], competitors=proto["competitors"],
                     classes=proto["classes"], prompt_images=[r["image"] for r in per_image],
                     prompt_label_images=[r["label_image"] for r in per_image], label_image_sha256=mask_sha,
                     feature_sources=[r["feature_source"] for r in per_image])
    entry["prompt_label_files_opened"] = list(dict.fromkeys(label_files))   # decoded + hashed: list once
    entry["mask_files_opened"] = list(hits)
    record_stage(out, "encode_image_prompt/" + pid, entry)
    return entry


def stage_lift(dataset, geometry, out, cfg, resume=False):
    """Lift every cached feature space onto the frozen Gaussians (legacy env).

    With resume, a space whose lifted field exists for the same geometry,
    cameras and lifting configuration is not recomputed.
    """
    from fruit3dgspp.features.lifting import lift_scene
    from fruit3dgspp.io import lifted_paths, write_lifted_field
    from fruit3dgspp.progress import phase
    log = make_logger(out, "lift")
    with _Stage(cfg) as entry:
        spaces = available_spaces(out)
        if not spaces:
            entry.update(status="FAILED", reason="no cached features in {}/features; run extract first".format(out))
            record_stage(out, "lift", entry)
            return entry
        with _audit(cfg) as hits:
            scene, gaussians, cams, g_hash, c_hash = _load_geometry(dataset, geometry, cfg, entry=entry)
            results = {}
            for space in spaces:
                js = lifted_paths(out, space)[1]
                if resume and os.path.exists(js):
                    m = read_json(js)
                    if (m.get("geometry_hash"), m.get("camera_hash"), m.get("lifting_config")) == \
                            (g_hash, c_hash, cfg["lifting"]):
                        results[space] = {"status": "SKIPPED (resume: up to date)"}
                        log("[lift] {} up to date, skipped".format(space))
                        continue
                fld = lift_scene(cams, gaussians, out, space, cfg, g_hash, c_hash, log=log)
                fld.meta["lifting_config"] = cfg["lifting"]
                with phase("[lift] {} write {}".format(space, lifted_paths(out, space)[0]), log):
                    write_lifted_field(out, fld)
                results[space] = {"valid": int(fld.valid.sum()), "num_gaussians": int(len(fld.valid)),
                                  "median_support_valid": float(np.median(fld.support[fld.valid])) if fld.valid.any() else None,
                                  "median_views_valid": float(np.median(fld.n_views[fld.valid])) if fld.valid.any() else None,
                                  "seconds": fld.meta["seconds"], "peak_gpu_mb": fld.meta["peak_gpu_mb"],
                                  "robust_stats": fld.meta.get("robust_stats")}
            entry.update(_check_unchanged(cfg, gaussians, cams, g_hash, c_hash))
        entry.update(status="DONE", geometry_hash=g_hash, camera_hash=c_hash, spaces=results,
                     mask_files_opened=list(hits))
    record_stage(out, "lift", entry)
    return entry


def stage_compress(out, cfg, dims=None, source_variant=""):
    """Fit PCA per feature space (separately) and store compressed fields.

    Args:
        dims: list of latent sizes (default [features.compression_dim]).
        source_variant: "" (direct lift) or "optimized".
    """
    from fruit3dgspp.features.compression import compression_quality, encode, fit_pca
    from fruit3dgspp.io import read_lifted_field, write_compressed_field
    log = make_logger(out, "compress")
    dims = list(dims or [int(cfg["features"]["compression_dim"])])
    with _Stage(cfg) as entry:
        res = {}
        for space in _lifted_spaces(out, source_variant):
            # memory-mapped [N, D] (fit_pca samples rows, encode / quality read in chunks): never a resident
            # full teacher field (12.8 GB at tree scale)
            fld = read_lifted_field(out, space, variant=source_variant, mmap=True)
            res[space] = {}
            for d in dims:
                t0 = time.time()
                model = fit_pca(fld.features, fld.valid, d, space, cfg["features"]["compression_max_samples"],
                                cfg["execution"]["seed"])
                Z = encode(model, fld.features, fld.valid)
                q = compression_quality(model, fld.features, fld.valid, Z, seed=cfg["execution"]["seed"])
                q["seconds"] = time.time() - t0
                v = write_compressed_field(out, fld, model, Z, q, source_variant)
                res[space][v] = q
                log("[compress] {} {}: mean cos {:.4f}, explained {:.3f}".format(space, v,
                                                                                 q["mean_cos_reconstruction"],
                                                                                 q["explained_variance"]))
        entry.update(status="DONE" if res else "FAILED", results=res,
                     **({} if res else {"reason": "no lifted field to compress"}))
    record_stage(out, "compress", entry)
    return entry


def stage_observe(dataset, geometry, out, cfg):
    """M2: exact sparse patch contributions and per-view observations (legacy env).

    observations.spaces "training" = the visual scales of training.visual_scales
    (the records train-field reads), "visual" = every scale of the raw DINOv3
    space, "all" adds the aligned language spaces.
    """
    from fruit3dgspp.features.encoders import VISUAL_SPACE_ID, space_scale
    from fruit3dgspp.features.observations import observe_space
    log = make_logger(out, "observe")
    with _Stage(cfg) as entry:
        mode = cfg["observations"]["spaces"]
        scales = {int(s) for s in cfg["training"]["visual_scales"]}
        spaces = [s for s in available_spaces(out)
                  if mode == "all" or (space_scale(s)[0] == VISUAL_SPACE_ID
                                       and (mode == "visual" or space_scale(s)[1] in scales))]
        if not spaces:
            entry.update(status="FAILED", reason="no cached features in {}/features".format(out))
            record_stage(out, "observe", entry)
            return entry
        with _audit(cfg) as hits:
            scene, gaussians, cams, g_hash, c_hash = _load_geometry(dataset, geometry, cfg, entry=entry)
            res = {}
            for space in spaces:
                s = observe_space(cams, gaussians, out, space, cfg, g_hash, c_hash, log=log,
                                  verify_views=cfg["observations"]["verify_views"])
                res[space] = {k: v for k, v in s.items() if k not in ("per_view", "views")}
            entry.update(_check_unchanged(cfg, gaussians, cams, g_hash, c_hash))
        entry.update(status="DONE", spaces=res, geometry_hash=g_hash, camera_hash=c_hash,
                     mask_files_opened=list(hits))
    record_stage(out, "observe", entry)
    return entry


def graph_dir(out):
    """<out>/graph."""
    return os.path.join(out, "graph")


def stage_build_graph(dataset, geometry, out, cfg):
    """M3: query-independent surface graph with cues and multi-view evidence (legacy env).

    Uses only frozen geometry, cameras and the lifted global visual field.
    Writes <out>/graph/surface_graph.npz and surface_graph.json.
    """
    from fruit3dgspp.features.encoders import VISUAL_SPACE_ID
    from fruit3dgspp.features.lifting import default_pipe
    from fruit3dgspp.geometry.surface_graph import (build_surface_graph, connected_components_count,
                                                    view_boundary_evidence)
    from fruit3dgspp.io import read_lifted_field
    from fruit3dgspp.reconstruction import scene_geometry_arrays
    log = make_logger(out, "build_graph")
    with _Stage(cfg) as entry, _audit(cfg) as hits:
        scene, gaussians, cams, g_hash, c_hash = _load_geometry(dataset, geometry, cfg, entry=entry)
        from fruit3dgspp.progress import phase
        fld = read_lifted_field(out, VISUAL_SPACE_ID, g_hash, c_hash, mmap=True)   # [N, D] read on access
        geo = scene_geometry_arrays(gaussians)
        t0 = time.time()
        with phase("[graph] mutual kNN surface graph on {} supported of {} Gaussians".format(
                int(fld.valid.sum()), len(fld.valid)), log):
            g = build_surface_graph(geo["means"], geo["color"], fld.valid, cfg["graph"])
        log("[graph] {} edges, median degree {}, median spacing {:.4g}".format(
            g["diagnostics"]["edges"], g["diagnostics"]["median_degree"], g["diagnostics"]["median_spacing"] or 0))
        from fruit3dgspp.features.field_access import pair_cosine
        with phase("[graph] DINO edge cosines ({} edges)".format(len(g["i"])), log):
            g["v"] = 1.0 - pair_cosine(fld.features, g["i"], g["j"])
        g["v_valid"] = fld.valid[g["i"]] & fld.valid[g["j"]]
        g["means"] = geo["means"]
        g["node_valid"] = fld.valid
        t_geo = time.time() - t0
        ev = view_boundary_evidence(cams, gaussians, g["i"], g["j"], g["node_h"], cfg["graph"], default_pipe(),
                                    log=log)
        g.update(ev)
        entry.update(_check_unchanged(cfg, gaussians, cams, g_hash, c_hash))
        diag = g.pop("diagnostics")
        diag.update(components=connected_components_count(len(fld.valid), g["i"], g["j"]) - int((~fld.valid).sum()),
                    geometry_seconds=t_geo, evidence_seconds=time.time() - t0 - t_geo,
                    evidence_grade="rendered 3DGS depth (RGB-only; lower grade than measured depth)",
                    edges_with_free_space_2plus=int((g["free"] >= 2).sum()),
                    edges_with_continuous_view=int((g["continuous"] >= 1).sum()),
                    edges_with_shared_front_view=int((g["shared_front"] >= 1).sum()),
                    edges_resolved_in_any_view=int((g["resolved"] >= 1).sum()))
        os.makedirs(graph_dir(out), exist_ok=True)
        with phase("[graph] write {}".format(graph_dir(out)), log):
            np.savez(os.path.join(graph_dir(out), "surface_graph.npz"), **{k: v for k, v in g.items()})
        write_json(os.path.join(graph_dir(out), "surface_graph.json"),
                   {"geometry_hash": g_hash, "camera_hash": c_hash, "visual_space": VISUAL_SPACE_ID,
                    "config": cfg["graph"], "diagnostics": diag})
        log("[graph] {}".format(diag))
        entry.update(status="DONE", diagnostics=diag, geometry_hash=g_hash, camera_hash=c_hash)
    entry["mask_files_opened"] = list(hits)
    record_stage(out, "build_graph", entry)
    return entry


def graph_feature_cues(out, cfg, geometry_hash, camera_hash, graph, log=print):
    """Opt-in DINO edge cue of the stored surface graph from configurable scales / variant (spec M2), or None.

    With graph.visual_feature_scales == [1] and visual_feature_variant == "full" the stored build-graph cue is
    the cue (None is returned; nothing is computed). Otherwise, per edge (i, j) and listed scale s whose field
    is valid at both endpoints, r_s = min(rel_s(i), rel_s(j)) with the lift reliability of
    reasoning.multiscale_semantics (support and view saturation, dispersion penalty; semantic_field.reliability)
    and
        v = sum_s r_s (1 - cos_s(i, j)) / sum_s r_s,   v_valid = sum_s r_s > 0,
    where cos is FieldView.edge_cos (exact decoded cosine for pca<d>). A missing cue is omitted, never set
    favourable. Topology and view evidence are never rebuilt. Cached under <out>/graph/feature_cues/<digest>.npz
    (+ .json with the graph file sha256, field metadata hashes, PCA provenance and settings); a stale cache
    (other digest) is never read.

    Returns dict v [E], v_valid [E], record, prototype_field (FieldView of the first listed scale: growth core
    descriptors use the same choice).
    """
    from fruit3dgspp.features.encoders import VISUAL_SPACE_ID, scale_space_id
    from fruit3dgspp.features.field_access import open_field
    from fruit3dgspp.provenance import file_fingerprint
    from fruit3dgspp.reasoning.multiscale_semantics import lift_reliability, quantiles
    g = cfg["graph"]
    scales, variant = list(g["visual_feature_scales"]), g["visual_feature_variant"]
    if scales == [1] and variant == "full":
        return None
    memo = os.path.join(out, "provenance", "file_sha256.json")
    fields, src = [], {}
    for s in scales:
        space = scale_space_id(VISUAL_SPACE_ID, s)
        fv = open_field(out, space, variant, geometry_hash, camera_hash)
        fields.append(fv)
        src[str(s)] = {"space_id": space, "variant": variant, "num_gaussians": len(fv.valid),
                       "pca_provenance": fv.meta.get("pca_provenance"),
                       "field_meta_hashes": {k: fv.meta.get(k) for k in ("geometry_hash", "camera_hash")}}
    rel = cfg["semantic_field"]["reliability"]
    payload = {"graph_files": {n: file_fingerprint(os.path.join(graph_dir(out), n), memo)
                               for n in ("surface_graph.json", "surface_graph.npz")},
               "scales": scales, "variant": variant, "reliability": rel, "sources": src, "version": "1"}
    digest = hashlib.sha1(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:12]
    d = os.path.join(graph_dir(out), "feature_cues")
    path = os.path.join(d, digest + ".npz")
    rec = dict(payload, digest=digest, path=os.path.abspath(path),
               rule="v = reliability-weighted mean of (1 - cos) over scales valid at both endpoints")
    if os.path.isfile(path) and os.path.isfile(os.path.join(d, digest + ".json")):
        z = np.load(path)
        log("[object-extract] graph feature cue: cached {}".format(path))
        return {"v": z["v"], "v_valid": z["v_valid"], "record": rec, "prototype_field": fields[0]}
    i, j = graph["i"], graph["j"]
    num, den = np.zeros(len(i)), np.zeros(len(i))
    for s, fv in zip(scales, fields):
        r = lift_reliability(fv.valid, fv.support, fv.n_views, fv.dispersion, rel)
        re = np.minimum(r[i], r[j])
        ok = re > 0
        cos = np.zeros(len(i))
        if ok.any():
            cos[ok] = fv.edge_cos(i[ok], j[ok])
        num += np.where(ok, re * (1.0 - cos), 0.0)
        den += np.where(ok, re, 0.0)
        src[str(s)]["edges_valid"] = int(ok.sum())
        log("[object-extract] graph feature cue scale {} ({}): {} of {} edges valid".format(
            s, variant, int(ok.sum()), len(i)))
    v_valid = den > 0
    v = np.where(v_valid, num / np.where(v_valid, den, 1.0), np.nan)
    rec.update(edges=int(len(i)), edges_valid=int(v_valid.sum()), v_quantiles=quantiles(v[v_valid]),
               stored_v_quantiles=quantiles(np.asarray(graph["v"])[np.asarray(graph["v_valid"], bool)])
               if "v" in graph else None)
    os.makedirs(d, exist_ok=True)
    np.savez(path, v=v, v_valid=v_valid)
    write_json(os.path.join(d, digest + ".json"), rec)
    return {"v": v, "v_valid": v_valid, "record": rec, "prototype_field": fields[0]}


def load_graph(out, geometry_hash=None, camera_hash=None):
    """Surface graph arrays + metadata; refuses a graph built for other inputs."""
    meta = read_json(os.path.join(graph_dir(out), "surface_graph.json"))
    for k, h in (("geometry_hash", geometry_hash), ("camera_hash", camera_hash)):
        if h is not None and meta[k] != h:
            raise ValueError("surface graph was built for another {}".format(k))
    z = np.load(os.path.join(graph_dir(out), "surface_graph.npz"))
    return {k: z[k] for k in z.files}, meta


def stage_mine_pairs(out, cfg):
    """M3: query-independent PairTable from the stored graph (no geometry reload, no text)."""
    from fruit3dgspp.features.encoders import VISUAL_SPACE_ID
    from fruit3dgspp.features.observations import Observations, observation_dir
    from fruit3dgspp.io import read_lifted_field
    from fruit3dgspp.reasoning.pair_mining import pair_table_hash, mine_pairs
    log = make_logger(out, "mine_pairs")
    with _Stage(cfg) as entry, _audit(cfg) as hits:
        g, gmeta = load_graph(out)
        fld = read_lifted_field(out, VISUAL_SPACE_ID, gmeta["geometry_hash"], gmeta["camera_hash"])
        if os.path.exists(os.path.join(observation_dir(out, VISUAL_SPACE_ID), "index.json")):
            obs_count = Observations(out, VISUAL_SPACE_ID, gmeta["geometry_hash"], gmeta["camera_hash"]).count()
        else:
            obs_count = np.zeros(len(fld.valid), np.int64)
        means = g.pop("means")
        pairs = mine_pairs(g, means, fld.features, fld.valid, obs_count, cfg["pairs"], cfg["execution"]["seed"])
        stats = pairs.pop("stats")
        ph = pair_table_hash(pairs)
        np.savez(os.path.join(graph_dir(out), "pair_table.npz"), **pairs)
        write_json(os.path.join(graph_dir(out), "pair_table.json"),
                   {"pair_table_hash": ph, "geometry_hash": gmeta["geometry_hash"], "camera_hash": gmeta["camera_hash"],
                    "config": cfg["pairs"], "seed": cfg["execution"]["seed"], "stats": stats,
                    "observations_available": bool(obs_count.any())})
        log("[pairs] {}".format(stats["counts"]))
        entry.update(status="DONE", pair_table_hash=ph, stats=stats)
    entry["mask_files_opened"] = list(hits)
    record_stage(out, "mine_pairs", entry)
    return entry


def stage_train_field(out, cfg):
    """M4: F2 sparse distillation + F3/F4 projector training -> immutable fields/contrastive/<id>.

    Needs lift (all training.visual_scales), observe (global visual), build-graph
    and mine-pairs. No geometry, camera or text tensor is an input of any loss.
    """
    from fruit3dgspp.features.encoders import VISUAL_SPACE_ID, scale_space_id
    from fruit3dgspp.features.instance_projector import geometry_descriptor
    from fruit3dgspp.features.observations import Observations
    from fruit3dgspp.io import read_feature_map, read_lifted_field, write_lifted_field
    from fruit3dgspp.training.field_trainer import (ProjectorTrainer, distill_visual, export_field,
                                                    feature_field_id)
    log = make_logger(out, "train_field")
    tc = cfg["training"]
    with _Stage(cfg) as entry, _audit(cfg) as hits:
        g, gmeta = load_graph(out)
        gh, ch = gmeta["geometry_hash"], gmeta["camera_hash"]
        pmeta = read_json(os.path.join(graph_dir(out), "pair_table.json"))
        z = np.load(os.path.join(graph_dir(out), "pair_table.npz"))
        pairs = {k: z[k] for k in z.files}
        direct = read_lifted_field(out, VISUAL_SPACE_ID, gh, ch)
        obs = Observations(out, VISUAL_SPACE_ID, gh, ch)
        result = {}
        fV = direct.features
        if tc["optimize_visual"]:
            fmaps = (lambda name: read_feature_map(out, VISUAL_SPACE_ID, name)[0].features)
            feats, hist = distill_visual(obs, fmaps, direct.valid, cfg, log=log)
            import copy
            dist = copy.copy(direct)
            dist.features = feats
            dist.meta = dict(direct.meta, distilled=True, distillation={k: v for k, v in hist.items()})
            write_lifted_field(out, dist, variant="distilled")
            result["distillation"] = {k: hist[k] for k in ("selected_epoch", "epochs", "seconds", "peak_gpu_mb")}
            if tc["instance_input"] == "distilled":
                fV = feats
        elif tc["instance_input"] == "distilled":
            raise ValueError("training.instance_input distilled needs training.optimize_visual true")
        blocks, vblocks = [fV], [direct.valid]
        for s in tc["visual_scales"]:
            if int(s) != 1:
                f = read_lifted_field(out, scale_space_id(VISUAL_SPACE_ID, int(s)), gh, ch)
                blocks.append(f.features)
                vblocks.append(f.valid)
        gamma, gstd = geometry_descriptor(g, direct.n_views)
        tr = ProjectorTrainer(blocks, vblocks, gamma, obs, pairs, cfg, log=log)
        diag = {"raw_and_untrained": tr.diagnostics(tr.embed_all(), direct.features)}
        phases = [tr.run_phase("F3_view", tc["steps_per_phase"], True, False)]
        diag["after_F3"] = tr.diagnostics(tr.embed_all(), direct.features)
        phases.append(tr.run_phase("F4_view_plus_instance", tc["steps_per_phase"], True, True))
        E = tr.embed_all()
        diag["after_F4"] = tr.diagnostics(E, direct.features)
        record = {"geometry_hash": gh, "camera_hash": ch, "pair_table_hash": pmeta["pair_table_hash"],
                  "visual_space": VISUAL_SPACE_ID, "lifting_config": direct.meta.get("lifting_config"),
                  "training": tc, "seed": cfg["execution"]["seed"]}
        fid = feature_field_id(record)
        meta = dict(record, phases=phases, diagnostics=diag, gamma_standardisation=gstd,
                    anchors={"view": tr.history["view_anchor_gaussians"],
                             "instance": tr.history["instance_anchor_gaussians"]},
                    loss_log=tr.history["steps"], distillation=result.get("distillation"),
                    gradient_routing="projector only (visual field detached, language untouched)")
        d = export_field(out, fid, E, direct.valid, meta, tr.model.state_dict(), tr.opt.state_dict())
        log("[train-field] exported {} ({})".format(fid, d))
        entry.update(status="DONE", feature_field_id=fid, diagnostics=diag, phases=phases,
                     anchors=meta["anchors"], distillation=result.get("distillation"))
    entry["mask_files_opened"] = list(hits)
    record_stage(out, "train_field", entry)
    return entry


def signed_inputs(out, field_id=None, geometry_hash=None, camera_hash=None):
    """Graph, PairTable, global visual field and (optionally) a contrastive field for M6.

    Returns dict graph, gmeta, pairs, visual, visual_valid, embedding (None
    without field_id: the named direct-feature baseline), embedding_valid, field_meta.
    Refuses a field trained on another graph / pair table.
    """
    from fruit3dgspp.features.encoders import VISUAL_SPACE_ID
    from fruit3dgspp.io import read_lifted_field
    from fruit3dgspp.training.field_trainer import load_field
    g, gmeta = load_graph(out, geometry_hash, camera_hash)
    gh, ch = gmeta["geometry_hash"], gmeta["camera_hash"]
    pmeta = read_json(os.path.join(graph_dir(out), "pair_table.json"))
    z = np.load(os.path.join(graph_dir(out), "pair_table.npz"))
    pairs = {k: z[k] for k in z.files}
    fld = read_lifted_field(out, VISUAL_SPACE_ID, gh, ch)
    res = {"graph": g, "gmeta": gmeta, "pairs": pairs, "pair_table_hash": pmeta["pair_table_hash"],
           "visual": fld.features, "visual_valid": fld.valid, "embedding": None, "embedding_valid": None,
           "field_meta": None}
    if field_id:
        E, valid, meta = load_field(out, field_id, gh, ch)
        if meta.get("pair_table_hash") != pmeta["pair_table_hash"]:
            raise ValueError("feature field {} was trained on another pair table".format(field_id))
        res.update(embedding=E, embedding_valid=valid.astype(bool), field_meta=meta)
    return res


def stage_partition(out, cfg, field_id=None):
    """Category-independent signed partition of ALL supported graph nodes (no text, no query).

    Runs M6 steps 1-4 (signed_partition) on the whole scene: object proposals
    whose number emerges from the evidence. Output: <out>/partitions/<field id
    or "direct">/partition.npz + partition.json.
    """
    from fruit3dgspp.reasoning.signed_partition import signed_partition
    log = make_logger(out, "partition")
    name = field_id or "direct"
    pdir = os.path.join(out, "partitions", name)
    with _Stage(cfg) as entry, _audit(cfg) as hits:
        inp = signed_inputs(out, field_id)
        g = inp["graph"]
        nodes = g["node_valid"].astype(bool) & inp["visual_valid"]
        part = signed_partition(g, inp["pairs"], nodes, cfg["signed"], cfg["pairs"], inp["visual"],
                                inp["visual_valid"], inp["embedding"], inp["embedding_valid"])
        os.makedirs(pdir, exist_ok=True)
        np.savez(os.path.join(pdir, "partition.npz"), instance=part["instance"],
                 ambiguous_region=part["ambiguous_region"], small=part["small"], fragment=part["fragment"],
                 a=part["evidence"]["a"].astype(np.float32), b=part["evidence"]["b"].astype(np.float32),
                 hard=part["evidence"]["hard"], nodes=nodes)
        inst = part["instance"]
        sizes = np.bincount(inst[inst >= 0]) if (inst >= 0).any() else np.zeros(0, np.int64)
        summary = {"nodes": int(nodes.sum()), "proposals_confirmed": int(len(sizes)),
                   "assigned_fraction": float((inst[nodes] >= 0).mean()) if nodes.any() else 0.0,
                   "proposal_size_quantiles": {q: float(np.quantile(sizes, q)) for q in (0.0, 0.5, 0.9, 1.0)}
                   if len(sizes) else None,
                   "field_id": field_id, "pair_table_hash": inp["pair_table_hash"],
                   "geometry_hash": inp["gmeta"]["geometry_hash"], "camera_hash": inp["gmeta"]["camera_hash"],
                   "config": cfg["signed"], "info": part["info"], "merges_logged": part["merges"][:2000]}
        write_json(os.path.join(pdir, "partition.json"), summary)
        log("[partition] {}: {} confirmed proposals over {} nodes, {} ambiguous regions".format(
            name, summary["proposals_confirmed"], summary["nodes"], part["info"]["resolution"]["ambiguous_regions"]))
        entry.update(status="DONE", partition=name, **{k: summary[k] for k in (
            "nodes", "proposals_confirmed", "assigned_fraction", "proposal_size_quantiles")},
            resolution=part["info"]["resolution"], merge=part["info"]["merge"])
    entry["mask_files_opened"] = list(hits)
    record_stage(out, "partition/" + name, entry)
    return entry


def train_view_lift(train, cams, gaussians, out, space, cfg, g_hash, c_hash, log=print):
    """Direct lift of `space` from the cameras in `train` only.

    best_view is re-indexed into the full camera list `cams`, so the field is
    interchangeable with a lift over all views; meta["lift_views"] lists the
    views used.
    """
    from fruit3dgspp.features.lifting import lift_scene
    fld = lift_scene(train, gaussians, out, space, cfg, g_hash, c_hash, log=log)
    if fld.best_view is not None:
        full = {c.image_name: k for k, c in enumerate(cams)}
        lut = np.array([full[c.image_name] for c in train] + [-1])
        fld.best_view = lut[np.where(fld.best_view >= 0, fld.best_view, len(train))]
    fld.meta["lift_views"] = [c.image_name for c in train]
    return fld


def stage_optimize(dataset, geometry, out, cfg):
    """Stage D on every lifted space; writes variant "optimized".

    With a validation split (optimize.val_every > 0) the initial field is
    re-lifted from the training views only (train_view_lift).
    """
    from fruit3dgspp.features.optimize import optimize_field, split_views
    from fruit3dgspp.io import read_feature_map, read_lifted_field, write_lifted_field
    log = make_logger(out, "optimize")
    with _Stage(cfg) as entry:
        spaces = _lifted_spaces(out)
        if not spaces:
            entry.update(status="FAILED", reason="no lifted field; run lift first")
            record_stage(out, "optimize", entry)
            return entry
        with _audit(cfg) as hits:
            scene, gaussians, cams, g_hash, c_hash = _load_geometry(dataset, geometry, cfg, entry=entry)
            res = {}
            train, val = split_views(cams, cfg["optimize"]["val_every"])
            for space in spaces:
                fld = read_lifted_field(out, space, g_hash, c_hash)
                if val:
                    # Held-out protocol: initial field (= epoch-0 baseline) lifted from
                    # the training views only, so validation views are unseen by it.
                    fld = train_view_lift(train, cams, gaussians, out, space, cfg, g_hash, c_hash, log)
                opt, hist = optimize_field(cams, gaussians, fld,
                                           lambda name, s=space: read_feature_map(out, s, name)[0], cfg, log=log)
                write_lifted_field(out, opt, variant="optimized")
                write_json(os.path.join(out, "lifted", "optimization_history_{}.json".format(
                    space.replace("/", "_"))), hist)
                res[space] = {"selected_epoch": hist["selected_epoch"],
                              "val_loss": [e["val_loss"] for e in hist["epochs"]],
                              "train_loss": [e["train_loss"] for e in hist["epochs"]],
                              "seconds": hist["seconds"], "peak_gpu_mb": hist["peak_gpu_mb"]}
            entry.update(_check_unchanged(cfg, gaussians, cams, g_hash, c_hash))
        entry.update(status="DONE", spaces=res, geometry_hash=g_hash, camera_hash=c_hash,
                     mask_files_opened=list(hits))
    record_stage(out, "optimize", entry)
    return entry


# ------------------------------------------------------------------ stages: query

def default_query_id(targets, competitors):
    """Readable, collision-safe id of a query (targets + hash of the label sets)."""
    import hashlib
    key = "|".join(targets) + "||" + "|".join(competitors)
    return "{}__{}".format("-".join(t.replace(" ", "_") for t in targets)[:40], hashlib.sha1(key.encode()).hexdigest()[:8])


def _load_text(out, space_id, labels, verbatim=False, with_meta=False):
    """TextEmbeddings for `labels` from <out>/text (written by encode-text / encode-classes).

    verbatim: accept only a file in which every label was encoded as itself
    (no prompt templates), as encode-classes writes them.
    with_meta: return (TextEmbeddings, file metadata) instead.
    """
    from fruit3dgspp.contracts import TextEmbeddings
    root = os.path.join(out, "text")
    if os.path.isdir(root):
        for f in sorted(os.listdir(root)):
            if f.endswith(".json"):
                meta = read_json(os.path.join(root, f))
                if meta["space_id"] == space_id and all(l in meta["labels"] for l in labels) and (
                        not verbatim or all(meta["prompts"].get(l) == [l] for l in labels)):
                    vec = np.load(os.path.join(root, f[:-5] + ".npz"))["vectors"]
                    emb = TextEmbeddings(labels=meta["labels"], vectors=vec, space_id=space_id, prompts=meta["prompts"])
                    return (emb, meta) if with_meta else emb
    raise BlockedError("no text embeddings for {} in space {} under {}; run encode-text (modern env, needs "
                       "dino.txt weights)".format(labels, space_id, root))


def resolve_image_prompt(out, cfg, prompt_id):
    """(targets, competitors, space id, prompt record) of an image prompt, checked against cfg.

    Image prototypes are global-scale DINOv3 vectors; several target
    prototypes need query.target_reduce "max" (nearest prototype). Anything
    else fails explicitly instead of silently changing the decision rule.
    """
    rec = load_image_prompt(out, prompt_id)
    if cfg["query"]["score_mode"] != "margin_sigmoid":
        raise ValueError("image prompts need query.score_mode margin_sigmoid")
    if list(cfg["features"]["scales"]) != [1]:
        raise ValueError("image prompts are global-scale prototypes: set features.scales=[1] (got {})".format(
            cfg["features"]["scales"]))
    if len(rec["targets"]) > 1 and cfg["query"]["target_reduce"] != "max":
        raise ValueError("image prompt {} has {} target prototypes: set query.target_reduce=max".format(
            prompt_id, len(rec["targets"])))
    return rec["targets"], rec["competitors"], rec["space_id"], rec


def stage_query(dataset, geometry, out, cfg, targets, competitors, query_id=None, image_prompt=None):
    """Raw 3D relevance + graph diffusion for one query (legacy env).

    The query vectors are dino.txt text embeddings (targets / competitors are
    labels) or, with image_prompt=<prompt id>, the prototypes of a labelled
    image prompt (targets / competitors then come from its record and must
    not be given).
    """
    from fruit3dgspp.features.encoders import VISUAL_SPACE_ID, language_space_id
    from fruit3dgspp.features.field_access import load_field_view, variant_name
    from fruit3dgspp.features.encoders import scale_space_id
    from fruit3dgspp.features.query import query_fields
    from fruit3dgspp.geometry.neighbors import radius_knn_edges
    from fruit3dgspp.geometry.surface_support import pca_normals
    from fruit3dgspp.reasoning.graph import AFFINITY_CUES, edge_affinities
    from fruit3dgspp.reasoning.semantic import diffuse, support_confidence
    from fruit3dgspp.reconstruction import scene_geometry_arrays

    prompt_rec = None
    lang_space = language_space_id(cfg["features"]["language_patch_source"])
    if image_prompt:
        if targets or competitors:
            raise ValueError("give either text labels or an image prompt, not both")
        targets, competitors, lang_space, prompt_rec = resolve_image_prompt(out, cfg, image_prompt)
    qid = query_id or (image_prompt if image_prompt else default_query_id(targets, competitors))
    qdir = os.path.join(out, "queries", qid)
    log = make_logger(out, "query__" + qid)
    with _Stage(cfg) as entry:
        entry["query_id"] = qid
        if prompt_rec is not None:
            entry["image_prompt"] = image_prompt
        try:
            text = _load_text(out, lang_space, list(targets) + list(competitors))
        except BlockedError as e:
            entry.update(status="BLOCKED", reason=str(e))
            record_stage(out, "query/" + qid, entry)
            return entry
        with _audit(cfg) as hits:
            scene, gaussians, cams, g_hash, c_hash = _load_geometry(dataset, geometry, cfg, entry=entry)
            lang = load_field_view(out, lang_space, g_hash, c_hash, cfg)
            fields = [lang]
            if cfg["query"]["score_mode"] == "margin_sigmoid":
                # per-scale language fields (local crops) fused over valid scales
                fields += [load_field_view(out, scale_space_id(lang_space, s), g_hash, c_hash, cfg)
                           for s in cfg["features"]["scales"] if s != 1]
            scores, info = query_fields(fields, text, targets, competitors, cfg)
            geo = scene_geometry_arrays(gaussians)
            N = len(geo["means"])
            sc = cfg["semantic"]
            affinity = sc["affinity"] if sc["diffusion"] else "off"
            edges = radius_knn_edges(geo["means"], sc["k_neighbors"], sc["radius_factor"], sc["mutual"])
            vis_cos, vis_valid = None, None
            if "v" in AFFINITY_CUES[affinity]:
                vf = load_field_view(out, VISUAL_SPACE_ID, g_hash, c_hash, cfg)
                vis_valid = vf.valid
                vis_cos = vf.edge_cos(edges["i"], edges["j"])
            normals, planarity, reliable = pca_normals(geo["means"], edges["knn_idx"], sc["normal_min_planarity"])
            w, gdiag = edge_affinities(edges, affinity, visual_valid=vis_valid, color=geo["color"], normals=normals,
                                       normals_reliable=reliable, sigma_feature=sc["sigma_feature"],
                                       sigma_color=sc["sigma_color"], sigma_normal=sc["sigma_normal"],
                                       visual_edge_cos=vis_cos)
            conf = support_confidence(lang.valid, lang.n_views, sc["confidence_half_views"])
            lam = sc["lambda_graph"] if (sc["diffusion"] and affinity != "off") else 0.0
            refined, sdiag = diffuse(N, edges["i"], edges["j"], w, scores["p_target"], conf, scores["state"], lam,
                                     sc["cg_tol"], sc["cg_maxiter"])
            entry.update(_check_unchanged(cfg, gaussians, cams, g_hash, c_hash))
        os.makedirs(qdir, exist_ok=True)
        np.savez(os.path.join(qdir, "raw_relevance.npz"), cos=scores["cos"], p_target=scores["p_target"],
                 margin=scores["margin"], state=scores["state"], labels=np.array(text.labels))
        np.savez(os.path.join(qdir, "refined_semantics.npz"), refined=refined.astype(np.float32),
                 confidence=conf.astype(np.float32))
        write_json(os.path.join(qdir, "graph_diagnostics.json"), {
            "graph": gdiag, "solver": sdiag, "normals_reliable_fraction": float(reliable.mean()),
            "edges": int(len(edges["i"])), "k_effective": int(edges["k"]),
            "refined_known_fraction": float(np.isfinite(refined).mean()),
            "raw_fg_fraction_valid": float(np.nanmean(scores["p_target"] >= sc["foreground_threshold"])),
            "refined_fg_fraction_known": float(np.nanmean(refined[np.isfinite(refined)] >= sc["foreground_threshold"]))
            if np.isfinite(refined).any() else None})
        prompt_info = {"prompt_source": "text"}
        if prompt_rec is not None:
            prompt_info = {"prompt_source": prompt_rec["prompt_source"], "prompt_id": image_prompt,
                           "prompt_images": [r["image_name"] for r in prompt_rec["images"]],
                           "prompt_image_sha256": [r["image_sha256"] for r in prompt_rec["images"]],
                           "prompt_samples": {n: c["samples"] for n, c in prompt_rec["classes"].items()}}
        write_json(os.path.join(qdir, "query.json"), dict(info, query_id=qid, prompts=text.prompts,
                                                           field_variant=variant_name(cfg), affinity=affinity,
                                                           geometry_hash=g_hash, camera_hash=c_hash, **prompt_info))
        log("[query] {}: {} ({} foreground seeds)".format(qid, info["status"], info["counts"]["foreground_seeds"]))
        entry.update(status="DONE" if info["status"] == "OK" else info["status"], info=info, solver=sdiag,
                     mask_files_opened=list(hits))
    record_stage(out, "query/" + qid, entry)
    return entry


# ------------------------------------------------------------------ stages: instances

def instance_inputs(gaussians, cams, out, cfg, refined, g_hash, c_hash):
    """Arrays shared by the instance stage, visualisation and ablations."""
    from fruit3dgspp.features.encoders import VISUAL_SPACE_ID
    from fruit3dgspp.features.field_access import load_field_view
    from fruit3dgspp.geometry.neighbors import radius_knn_edges
    from fruit3dgspp.geometry.surface_support import pca_normals
    from fruit3dgspp.reasoning.instance import candidates_from_refined
    from fruit3dgspp.reasoning.instance_graph import orient_normals
    from fruit3dgspp.reconstruction import scene_geometry_arrays
    geo = scene_geometry_arrays(gaussians)
    ic, sc = cfg["instances"], cfg["semantic"]
    cand = candidates_from_refined(refined, sc["foreground_threshold"])
    sem_edges = radius_knn_edges(geo["means"], sc["k_neighbors"], sc["radius_factor"], sc["mutual"])
    inst_edges = radius_knn_edges(geo["means"], ic["k_neighbors"], ic["radius_factor"], ic["mutual"])
    from fruit3dgspp.geometry.surface_support import combined_normals, covariance_normals
    pn, _, prel = pca_normals(geo["means"], inst_edges["knn_idx"], sc["normal_min_planarity"])
    cn, crel = (covariance_normals(geo["covariance"], ic["covariance_flatness_max"])[:2]
                if ic["normal_source"] == "pca_covariance_fallback" else (None, None))
    normals, reliable, nsrc = combined_normals(pn, prel, cn, crel)
    centers = np.stack([c.camera_center.detach().cpu().numpy() for c in cams]).astype(np.float64)
    view_index = None
    try:
        vf0 = load_field_view(out, VISUAL_SPACE_ID, g_hash, c_hash, cfg)
        if vf0.best_view is not None and vf0.meta.get("camera_order") == [c.image_name for c in cams]:
            view_index = vf0.best_view
    except FileNotFoundError:
        pass
    oriented, unamb, orient_info = orient_normals(geo["means"], normals, centers, view_index)
    y = np.asarray(refined, dtype=np.float64)
    nodes = cand | (np.isfinite(y) & (y >= ic["growth_candidate_threshold"]) if ic["region_growing"] else cand)
    try:
        vf = load_field_view(out, VISUAL_SPACE_ID, g_hash, c_hash, cfg)
        visual, visual_valid = vf.dense(nodes), vf.valid
    except FileNotFoundError:
        visual, visual_valid = None, None
    return {"geo": geo, "cand": cand, "sem_edges": sem_edges, "inst_edges": inst_edges, "oriented_normals": oriented,
            "normals_reliable": reliable & unamb, "visual": visual, "visual_valid": visual_valid,
            "normal_orientation": dict(orient_info, source_counts={
                "none": int((nsrc == 0).sum()), "pca": int((nsrc == 1).sum()),
                "covariance_proxy": int((nsrc == 2).sum())})}


def stage_instances(dataset, geometry, out, cfg, query_id, field_id=None):
    """Instance reasoning (G1-G5 or the M6 signed partition) + full-scene / instance / OBB exports.

    field_id: contrastive field for instances.method signed_fragment_merge
    (None = the named direct-feature baseline; no zero / random substitute).
    """
    from fruit3dgspp.export import (boundary_unassigned_fraction, instance_records, write_instances_json,
                                    write_labeled_plys)
    from fruit3dgspp.features.encoders import language_space_id
    from fruit3dgspp.features.field_access import load_field_view
    from fruit3dgspp.reasoning.instances_run import load_hybrid_labels, run_instances
    from fruit3dgspp.reconstruction import checkpoint_ply_path

    log = make_logger(out, "instances__" + query_id)
    qdir = os.path.join(out, "queries", query_id)
    q = read_json(os.path.join(qdir, "query.json"))
    raw = np.load(os.path.join(qdir, "raw_relevance.npz"))
    refined = np.load(os.path.join(qdir, "refined_semantics.npz"))["refined"]
    with _Stage(cfg) as entry:
        entry["query_id"] = query_id
        with _audit(cfg) as hits:
            scene, gaussians, cams, g_hash, c_hash = _load_geometry(dataset, geometry, cfg, entry=entry)
            if g_hash != q["geometry_hash"] or c_hash != q["camera_hash"]:
                raise RuntimeError("query {} was computed on other geometry/cameras".format(query_id))
            inp = instance_inputs(gaussians, cams, out, cfg, refined, g_hash, c_hash)
            geo, cand = inp["geo"], inp["cand"]
            signed = cfg["instances"]["method"] == "signed_fragment_merge"
            amb_region = None
            if cfg["instances"]["joint_features"] == "embedding" and not signed:
                # learned e_i replaces the raw visual features of the instance graph / clustering
                if not field_id:
                    raise ValueError("instances.joint_features embedding needs --field-id")
                from fruit3dgspp.training.field_trainer import load_field
                E, ev, _ = load_field(out, field_id, g_hash, c_hash)
                inp["visual"], inp["visual_valid"] = E, ev.astype(bool)
            if signed:
                from fruit3dgspp.reasoning.signed_partition import STATE_NAMES, run_signed_instances
                si = signed_inputs(out, field_id, g_hash, c_hash)
                res, state, amb_region, _ = run_signed_instances(si["graph"], si["pairs"], refined, cfg, si["visual"],
                                                                 si["visual_valid"], si["embedding"],
                                                                 si["embedding_valid"])
                res.info.update(field_id=field_id, pair_table_hash=si["pair_table_hash"])
                cand = np.isfinite(refined) & (refined >= cfg["signed"]["core_threshold"])
            else:
                hybrid = None
                if cfg["instances"]["method"] == "hybrid_legacy":
                    hybrid = load_hybrid_labels(cfg["instances"]["hybrid_labels"], geo["means"])
                res = run_instances(cfg, cand, refined, geo["means"], geo["color"], inp["sem_edges"],
                                    inp["inst_edges"], inp["visual"], inp["visual_valid"], inp["oriented_normals"],
                                    inp["normals_reliable"], hybrid_labels=hybrid, log=log)
                state = np.where(np.isfinite(refined), np.where(cand, 1, 0), -1).astype(np.int8)
            labels = res.labels
            res.info["normal_orientation"] = inp["normal_orientation"]
            res.info["instance_features"] = {"joint_features": cfg["instances"]["joint_features"],
                                             "field_id": field_id}
            # support / views of the field the query read (its global scale; text or image-prompt space)
            qspace = q["scales"][0] if q.get("scales") else language_space_id(cfg["features"]["language_patch_source"])
            lang = load_field_view(out, qspace, g_hash, c_hash, cfg)
            ply, _ = checkpoint_ply_path(geometry, cfg["geometry"]["iteration"])
            p_full, p_inst = write_labeled_plys(ply, qdir, raw["p_target"], refined, state, labels, res.provenance)
            metric = bool(cfg["geometry"]["metric_validated"])
            if not metric and not cfg["geometry"]["allow_nonmetric"]:
                raise RuntimeError("geometry.allow_nonmetric is false but the metric scale is not validated")
            bnd = boundary_unassigned_fraction(labels, cand, inp["inst_edges"]["i"], inp["inst_edges"]["j"])
            records = instance_records(geo["means"], labels, refined, lang.support, lang.n_views,
                                       {"targets": q["targets"], "competitors": q["competitors"], "query_id": query_id},
                                       metric=metric, frame="checkpoint world frame (COLMAP)",
                                       obb_json_path=os.path.join(qdir, "instances_obb.json"),
                                       ambiguous=res.ambiguous, provenance=res.provenance, boundary_unassigned=bnd)
            write_instances_json(os.path.join(qdir, "instances.json"), records,
                                 unassigned_candidates=int((cand & (labels < 0)).sum()),
                                 meta={"method": res.info, "metric": metric, "geometry_hash": g_hash,
                                       "pipeline": cfg["pipeline"],
                                       "units": "metres (validated)" if metric else
                                       "reconstruction units (metric scale NOT validated)",
                                       "manipulation_ready": bool(metric),
                                       "states": {"semantic_state": (
                                           ", ".join("{} {}".format(k, v) for k, v in sorted(STATE_NAMES.items()))
                                           if signed else "-1 unknown, 0 not candidate, 1 candidate"),
                                                  "instance_id": "-1 unassigned / noise / background",
                                                  "instance_provenance": "0 none, 1 cluster, 2 grown, 3 noise, 4 bootstrap"}})
            np.savez(os.path.join(qdir, "instance_labels.npz"), instance_id=labels, candidate=cand,
                     provenance=res.provenance, ambiguous=np.array(res.ambiguous, dtype=np.int64), state=state,
                     ambiguous_region=amb_region if amb_region is not None else np.full(len(labels), -1, np.int64))
            entry.update(_check_unchanged(cfg, gaussians, cams, g_hash, c_hash))
        log("[instances] {}: {} instances ({} ambiguous), {} unassigned candidates".format(
            query_id, len(records), len(res.ambiguous), int((cand & (labels < 0)).sum())))
        entry.update(status="DONE", instances=len(records), ambiguous=len(res.ambiguous),
                     info={k: v for k, v in res.info.items() if k != "merge"}, outputs=[p_full, p_inst],
                     mask_files_opened=list(hits))
    record_stage(out, "instances/" + query_id, entry)
    return entry


# ------------------------------------------------------------------ stages: visualisation and evaluation

def stage_visualize(dataset, geometry, out, cfg, query_id=None, views=4, partition=None):
    """PNG panels for the first `views` cameras -> <out>/queries/<id>/visualizations
    (or <out>/visualizations without a query: RGB, support and feature PCA only).

    partition: name of a <out>/partitions/<name> result (stage_partition); adds
    its microfragments, confirmed proposals and unresolved regions (written to
    <out>/partitions/<name>/visualizations when no query is given).
    """
    from PIL import Image
    from fruit3dgspp import visualization as V
    from fruit3dgspp.features.encoders import VISUAL_SPACE_ID
    from fruit3dgspp.features.field_access import load_field_view
    from fruit3dgspp.features.lifting import default_pipe
    log = make_logger(out, "visualize")
    vdir = os.path.join(out, "queries", query_id, "visualizations") if query_id else (
        os.path.join(out, "partitions", partition, "visualizations") if partition else
        os.path.join(out, "visualizations"))
    os.makedirs(vdir, exist_ok=True)
    with _Stage(cfg) as entry, _audit(cfg) as hits:
        scene, gaussians, cams, g_hash, c_hash = _load_geometry(dataset, geometry, cfg, entry=entry)
        pipe = default_pipe()
        vf = load_field_view(out, VISUAL_SPACE_ID, g_hash, c_hash, cfg)
        idx = np.nonzero(vf.valid)[0]
        sample = vf.rows(idx[:: max(1, idx.size // 50000)]).astype(np.float64)
        mean = sample.mean(0)
        basis = np.linalg.svd(sample - mean, full_matrices=False)[2][:3].T
        proj = np.zeros((len(vf.valid), 3), dtype=np.float32)
        for s in range(0, idx.size, 100000):
            r = idx[s:s + 100000]
            proj[r] = (vf.rows(r) - mean) @ basis
        lo, hi = np.percentile(proj[idx], 2, axis=0), np.percentile(proj[idx], 98, axis=0)
        qd = None
        if query_id:
            qdir = os.path.join(out, "queries", query_id)
            qd = {"raw": np.load(os.path.join(qdir, "raw_relevance.npz")),
                  "refined": np.load(os.path.join(qdir, "refined_semantics.npz"))["refined"]}
            ipath = os.path.join(qdir, "instance_labels.npz")
            if os.path.exists(ipath):
                qd["inst"] = np.load(ipath)["instance_id"]
                qd["boxes"] = read_json(os.path.join(qdir, "instances_obb.json"))["boxes"] \
                    if os.path.exists(os.path.join(qdir, "instances_obb.json")) else []
        part = np.load(os.path.join(out, "partitions", partition, "partition.npz")) if partition else None
        if qd is not None:
            # one colour range per scalar for the whole scene (all views comparable): the
            # 1st-99.9th percentile of the known per-Gaussian values. The relevance is a
            # relative score near 0.5, so a fixed [0, 1] scale would hide its contrast.
            def _range(v):
                v = v[np.isfinite(v)]
                return (float(np.percentile(v, 1)), float(np.percentile(v, 99.9))) if v.size else (0.0, 1.0)
            raw_rng, ref_rng = _range(qd["raw"]["p_target"]), _range(qd["refined"])
        written = []
        _, held, _ = _view_split(scene, cfg)
        # the first `views` feature (lifted) cameras, then every held-out camera
        for split_name, cam in [("lifted", c) for c in cams[:views]] + [("heldout", c) for c in held]:
            stem = os.path.splitext(cam.image_name)[0] + ("_heldout" if split_name == "heldout" else "")
            rgb = V.render_rgb(cam, gaussians, pipe)
            P = np.stack([V.render_scalar(cam, gaussians, pipe, (proj[:, c] - lo[c]) / max(hi[c] - lo[c], 1e-9),
                                          vf.valid)[0] for c in range(3)], axis=-1)
            pca_img = (np.nan_to_num(np.clip(P, 0, 1)) * 255).astype(np.uint8)
            _, kc, uc = V.render_scalar(cam, gaussians, pipe, np.zeros(len(vf.valid)), vf.valid)
            unknown = V.colorize_scalar(uc / np.maximum(kc + uc, 1e-6), 0, 1)
            panels = [V.caption(rgb, "PREDICTION render RGB" + (" | HELD-OUT view (no feature stage used it)"
                                                              if split_name == "heldout" else "")), V.caption(pca_img, "PREDICTION visual feature PCA (vis. only)"),
                      V.caption(unknown, "unknown-feature coverage fraction")]
            if qd is not None:
                known = np.isfinite(qd["raw"]["p_target"])
                raw_map = V.render_scalar(cam, gaussians, pipe, qd["raw"]["p_target"], known)[0]
                ref_known = np.isfinite(qd["refined"])
                ref_map = V.render_scalar(cam, gaussians, pipe, qd["refined"], ref_known)[0]
                panels += [V.caption(V.colorize_scalar(raw_map, *raw_rng),
                                     "PREDICTION raw relevance (relative, not prob.) colour range [{:.3f}, {:.3f}]".format(*raw_rng)),
                           V.caption(V.colorize_scalar(ref_map, *ref_rng),
                                     "PREDICTION refined semantics colour range [{:.3f}, {:.3f}]".format(*ref_rng))]
                if "inst" in qd:
                    lab = V.render_label_map(cam, gaussians, pipe, qd["inst"])
                    img = V.colorize_labels(lab, rgb)
                    pal = V.label_colors(len(qd["boxes"]) + 1)
                    img = V.draw_obbs(img, cam, [{"center": b["center"], "R": b["rotation_matrix"],
                                                  "extent": b["extent"]} for b in qd["boxes"]],
                                      [pal[b["cluster_id"] % len(pal)] for b in qd["boxes"]])
                    panels.append(V.caption(img, "PREDICTION instances + OBBs"))
            if part is not None:
                for key, title in (("fragment", "microfragments"), ("instance", "confirmed proposals"),
                                   ("ambiguous_region", "unresolved / ambiguous regions")):
                    img = V.render_label_colors(cam, gaussians, pipe, part[key], rgb)
                    panels.append(V.caption(img, "PREDICTION partition: " + title + " (blended colours)"))
            rows = []
            for k in range(0, len(panels), 3):
                row = panels[k:k + 3]
                row = row + [np.zeros_like(row[0])] * (3 - len(row))
                rows.append(np.concatenate(row, axis=1))
            sheet = np.concatenate(rows, axis=0)
            path = os.path.join(vdir, stem + "_panels.png")
            Image.fromarray(sheet).save(path)
            written.append(path)
            log("[visualize] {}".format(path))
        entry.update(_check_unchanged(cfg, gaussians, cams, g_hash, c_hash))
        entry.update(status="DONE", outputs=written, query_id=query_id)
    entry["mask_files_opened"] = list(hits)
    record_stage(out, "visualize" + ("/" + query_id if query_id else ""), entry)
    return entry


def metrics_path(out, version=None):
    """<out>/metrics.v<version>.json (current evaluation version by default; version "1" = metrics.json)."""
    from fruit3dgspp.evaluation import EVALUATION_VERSION
    v = str(version or EVALUATION_VERSION)
    return os.path.join(out, "metrics.json" if v == "1" else "metrics.v{}.json".format(v))


def stage_evaluate(dataset, geometry, out, cfg, query_id, gt_dir, tolerances=(0.01, 0.02, 0.05)):
    """Metrics of one query's predictions against evaluation-only ground truth.

    The GT folder is given only here; its files are recorded. Writes
    <out>/metrics.v<EVALUATION_VERSION>.json (per query id) with measured
    values or explicit missing entries; files of other evaluation versions
    (metrics.json = version 1) are never rewritten.

    Integrity: the cameras / geometry must be those the query was computed
    on; instance labels must come from the same geometry; a view is a prompt
    view when its image BYTES equal a prompt image (not by file name), and
    byte-identical registered images under different names are reported.
    """
    from fruit3dgspp import evaluation as E
    from fruit3dgspp import visualization as V
    from fruit3dgspp.features.lifting import default_pipe
    log = make_logger(out, "evaluate__" + query_id)
    qdir = os.path.join(out, "queries", query_id)
    q = read_json(os.path.join(qdir, "query.json"))
    raw = np.load(os.path.join(qdir, "raw_relevance.npz"))
    refined = np.load(os.path.join(qdir, "refined_semantics.npz"))["refined"]
    ipath = os.path.join(qdir, "instance_labels.npz")
    inst = np.load(ipath)["instance_id"] if os.path.exists(ipath) else None
    if inst is not None and os.path.exists(os.path.join(qdir, "instances.json")):
        ih = read_json(os.path.join(qdir, "instances.json")).get("geometry_hash")
        if ih is not None and ih != q["geometry_hash"]:
            raise ValueError("instances of {} were computed on another geometry".format(query_id))
    thr = cfg["semantic"]["foreground_threshold"]
    with _Stage(cfg) as entry, mask_access_audit(strict=False) as gt_files:
        gt = E.load_gt(gt_dir)
        verified = bool(gt["provenance"].get("verified", False))
        metrics = {"query_id": query_id, "evaluation_version": E.EVALUATION_VERSION,
                   "gt_dir": os.path.abspath(gt_dir), "gt_provenance": gt["provenance"],
                   "reference_status": "verified annotations" if verified else
                   "UNVERIFIED diagnostic reference, not ground truth: metrics measure agreement with it",
                   "threshold": thr, "note": "relevance scores are relative, not calibrated probabilities"}
        ref_known = np.isfinite(refined)
        ref_fg = ref_known & (np.nan_to_num(refined) >= thr)
        raw_known = np.isfinite(raw["p_target"])
        raw_fg = raw_known & (np.nan_to_num(raw["p_target"]) >= thr)
        if "gt_3d" in gt:
            g3 = gt["gt_3d"]
            if str(g3.get("geometry_hash", "")) != q["geometry_hash"]:
                raise ValueError("gt_3d.npz geometry_hash does not match the evaluated checkpoint")
            m3 = {}
            if "semantic" in g3:
                m3["semantic_refined"] = E.semantic_metrics(ref_fg, ref_known, g3["semantic"])
                m3["semantic_raw"] = E.semantic_metrics(raw_fg, raw_known, g3["semantic"])
                lab = g3["semantic"] >= 0
                m3["coverage_accuracy_refined"] = E.coverage_accuracy(
                    np.abs(np.nan_to_num(refined[lab], nan=thr) - thr), ref_fg[lab] == (g3["semantic"][lab] == 1))
            if "instance" in g3 and inst is not None:
                scores = {int(l): float(np.nanmean(refined[inst == l])) for l in np.unique(inst[inst >= 0])}
                m3["instances"] = E.instance_metrics(inst, g3["instance"], scores)
            metrics["3d"] = m3
        else:
            metrics["3d"] = {"status": "MISSING", "reason": "no gt_3d.npz"}
        if "semantic_2d" in gt or "instance_2d" in gt:
            scene, gaussians, cams, g_hash, c_hash = _load_geometry(dataset, geometry, cfg, entry=entry)
            if g_hash != q["geometry_hash"] or c_hash != q["camera_hash"]:
                raise ValueError("query {} was computed on other geometry / cameras than the evaluated ones".format(
                    query_id))
            _, held, _ = _view_split(scene, cfg)
            pipe = default_pipe()
            per_view = []
            # "lifted": cameras the feature stages used; "heldout": excluded from all of them;
            # "prompt": a view whose image bytes are one of the query's prompt images (scored, never aggregated)
            from fruit3dgspp.provenance import image_identity, views_by_hash
            hashes, duplicates = image_identity(dataset, [c.image_name for c in list(cams) + list(held)])
            prompt_sha = q.get("prompt_image_sha256")
            if prompt_sha is None and q.get("prompt_id"):
                prompt_sha = [r["image_sha256"] for r in load_image_prompt(out, q["prompt_id"])["images"]]
            prompt_views = set(views_by_hash(hashes, prompt_sha or []))
            metrics["view_identity"] = {
                "rule": "prompt view = registered view whose image sha256 equals a prompt image's",
                "prompt_views_by_hash": sorted(prompt_views),
                "prompt_names_without_matching_bytes": sorted(set(q.get("prompt_images", [])) - prompt_views),
                "duplicate_registered_images": duplicates,
                "views_without_image_file": sorted(n for n, h in hashes.items() if h is None)}
            for split_name, cam in [("lifted", c) for c in cams] + [("heldout", c) for c in held]:
                if cam.image_name in prompt_views:
                    split_name = "prompt"
                stem = os.path.splitext(cam.image_name)[0]
                H, W = int(cam.image_height), int(cam.image_width)
                rec = {"image_name": cam.image_name, "split": split_name}
                ign = np.zeros((H, W), dtype=bool)
                if stem in gt.get("ignore_2d", {}):
                    ign = E.read_label_png(gt["ignore_2d"][stem], (H, W)) > 0
                if stem in gt.get("semantic_2d", {}):
                    g2 = (E.read_label_png(gt["semantic_2d"][stem], (H, W)) > 0).astype(np.int64)
                    g2[ign] = -1
                    for name, vals, known in (("refined", refined, ref_known), ("raw", raw["p_target"], raw_known)):
                        Vm = V.render_scalar(cam, gaussians, pipe, vals, known)[0]
                        pk = np.isfinite(Vm)
                        pf = pk & (np.nan_to_num(Vm) >= thr)
                        rec["semantic_2d_" + name] = E.semantic_metrics(pf.reshape(-1), pk.reshape(-1), g2.reshape(-1))
                        rec["boundary_f_" + name] = E.boundary_f_score(pf & ~ign, (g2 == 1))
                if stem in gt.get("instance_2d", {}) and inst is not None:
                    gi = E.read_label_png(gt["instance_2d"][stem], (H, W))
                    gi = np.where((gi > 0) & ~ign, gi, -1)
                    pi = V.render_label_map(cam, gaussians, pipe, inst)
                    pi[ign] = -1
                    rec["instances_2d"] = E.instance_metrics(pi.reshape(-1), gi.reshape(-1))
                if len(rec) > 1:
                    per_view.append(rec)
            scored = {r["image_name"] for r in per_view}
            metrics["views_without_reference"] = sorted(c.image_name for c in list(cams) + list(held)
                                                        if c.image_name not in scored)
            metrics["2d"] = {"aggregate": E.pool_view_metrics([r for r in per_view if r["split"] != "prompt"]),
                             "aggregate_by_split": {s: E.pool_view_metrics([r for r in per_view if r["split"] == s])
                                                    for s in ("lifted", "heldout", "prompt")},
                             "views": per_view,
                             "note": "visible-mask metrics in the annotated views (NOT 3D IoU); 'lifted' views "
                                     "were used by the feature stages, 'heldout' views by none of them, 'prompt' "
                                     "views supplied the image prompt's labels and are excluded from 'aggregate'"}
            _check_unchanged(cfg, gaussians, cams, g_hash, c_hash)
        else:
            metrics["2d"] = {"status": "MISSING", "reason": "no semantic/ or instance/ 2D annotations"}
        if "centers" in gt and os.path.exists(os.path.join(qdir, "instances.json")):
            recs = read_json(os.path.join(qdir, "instances.json"))
            pc = [r["obb"]["center"] for r in recs["instances"] if r.get("obb")]
            metric = bool(recs.get("metric")) and bool(gt["centers"].get("metric"))
            metrics["localization"] = E.localization_metrics(pc, gt["centers"]["centers"], tolerances, metric)
        else:
            metrics["localization"] = {"status": "MISSING", "reason": "no gt_centers.json or no instances"}
        if inst is not None:
            metrics["unique_3d_instances_predicted"] = int(np.unique(inst[inst >= 0]).size)
            metrics["uncertainty"] = {
                "candidate_unassigned_fraction": float((ref_fg & (inst < 0)).sum() / max(ref_fg.sum(), 1)),
                "unknown_fraction": float((~ref_known).mean())}
    entry.update(status="DONE", query_id=query_id,
                 mask_folder_files_opened_as_ground_truth=list(gt_files))
    mpath = metrics_path(out)
    allm = read_json(mpath) if os.path.exists(mpath) else {"schema_version": SCHEMA_VERSION,
                                                           "evaluation_version": E.EVALUATION_VERSION, "queries": {}}
    allm["queries"][query_id] = metrics
    write_json(mpath, allm)
    log("[evaluate] {} -> {}".format(query_id, mpath))
    record_stage(out, "evaluate/" + query_id, entry)
    return entry


# ------------------------------------------------------------------ dry run

def dry_run_estimate(dataset, geometry, out, cfg):
    """Estimated sizes / memory from file headers only (nothing executed)."""
    est = {"note": "estimates from file headers; nothing was executed"}
    if geometry:
        try:
            from fruit3dgspp.reconstruction import checkpoint_ply_path
            ply, it = checkpoint_ply_path(geometry, cfg["geometry"]["iteration"])
            with open(ply, "rb") as f:
                head = f.read(4096).decode("latin1")
            n = int(head.split("element vertex")[1].split()[0])
            D = 1024
            est.update(checkpoint=ply, num_gaussians=n,
                       lifted_field_bytes_per_space=n * D * 4,
                       lift_cpu_accumulator_bytes_per_space=n * D * 4 * (2 if cfg["lifting"]["aggregation"] == "view_balanced" else 1),
                       optimize_cpu_bytes_per_space=n * D * 4 * 6 if cfg["lifting"]["optimize"] else 0,
                       compressed_bytes_per_space=n * int(cfg["features"]["compression_dim"]) * 4
                       if cfg["features"]["compression"] == "pca" else None)
        except Exception as e:  # noqa: BLE001 - report, do not fail the dry run
            est["checkpoint_error"] = str(e)
    if dataset:
        try:
            from fruit3dgspp.features.extract import registered_images
            ims = registered_images(dataset)
            from PIL import Image
            with Image.open(ims[0][1]) as im:
                w, h = im.size
            from fruit3dgspp.features.encoders import make_input_grid
            g = make_input_grid((h, w), 16, cfg)
            est.update(registered_images=len(ims), token_grid=[g.grid_h, g.grid_w],
                       feature_cache_bytes_per_space=len(ims) * g.grid_h * g.grid_w * 1024 *
                       (2 if cfg["features"]["cache_dtype"] == "float16" else 4))
        except Exception as e:  # noqa: BLE001
            est["dataset_error"] = str(e)
    for name, p in (("visual_weights", cfg["features"]["visual_weights"]),
                    ("language_weights", cfg["features"]["language_weights"]),
                    ("bpe_vocab", cfg["features"]["bpe_vocab"]), ("dinov3_repo", cfg["features"]["dinov3_repo"])):
        est[name + "_present"] = bool(p) and os.path.exists(p)
    return est
