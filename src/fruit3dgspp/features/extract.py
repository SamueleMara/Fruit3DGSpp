"""Dense feature extraction for every registered image, into the on-disk cache.

Runs in the modern environment. One image at a time is decoded, encoded and
written (float16 storage, float32 normalisation); nothing is kept on the GPU
between images. Images come from the COLMAP model (sparse/0) of the dataset,
so exactly the reconstructed views are encoded. No mask folder is read.
"""

import os
import time

import numpy as np

from fruit3dgspp.contracts import BlockedError
from fruit3dgspp.features.encoders import (encode_text, extract_language_features, extract_visual_features,
                                           load_language_model, load_visual_encoder)
from fruit3dgspp.io import feature_dir, sha256_file, write_feature_map, write_json, write_text_embeddings


def registered_images(dataset, images_subdir="images"):
    """(name, path) of every image registered in <dataset>/sparse/0, sorted by name."""
    from utils.read_write_model import read_model
    model = read_model(os.path.join(dataset, "sparse", "0"))
    if not model:
        raise FileNotFoundError("no COLMAP model in {}".format(os.path.join(dataset, "sparse", "0")))
    _, images, _ = model
    names = sorted(img.name for img in images.values())
    out = []
    for n in names:
        p = os.path.join(dataset, images_subdir, n)
        if not os.path.isfile(p):
            raise FileNotFoundError("registered image missing on disk: {}".format(p))
        out.append((n, p))
    return out


def preprocessing_record(cfg):
    """Preprocessing description stored with (and compared against) every cache entry.

    The extraction scale is added per entry by the caller (dict(rec, scale=s)).
    """
    f = cfg["features"]
    rec = {k: f[k] for k in ("long_side", "fit")}
    if len(f["scales"]) > 1:
        rec.update({k: f[k] for k in ("tile_tokens", "tile_overlap_tokens")})
    rec.update(resize="bicubic(antialias when shrinking)", normalization="imagenet",
               pad_value_after_norm=0.0, pixel_convention="pixel_centre")
    return rec


def _load_rgb(path):
    from PIL import Image
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def _read_meta(run_dir, space_id, image_name):
    from fruit3dgspp.io import image_stem, read_json
    return read_json(os.path.join(feature_dir(run_dir, space_id), image_stem(image_name) + ".json"))


def _cached(run_dir, space_id, image_name, image_sha256, preprocessing):
    """True when a cache entry exists for the same image bytes and preprocessing."""
    try:
        meta = _read_meta(run_dir, space_id, image_name)
    except (FileNotFoundError, ValueError):
        return False
    return meta.get("image_sha256") == image_sha256 and meta.get("preprocessing") == preprocessing


def extract_dataset(dataset, run_dir, cfg, images_subdir="images", resume=True, log=print):
    """Encode every registered image of `dataset` into <run_dir>/features.

    Writes the raw DINOv3 field always and the dino.txt aligned field when
    features.language_backend is "dino_txt" and its weights are available.

    Returns:
        status dict {"visual": "DONE", "language": "DONE" | "BLOCKED: ..." |
        "DISABLED", "timing": {...}, "images": n}.
    """
    import torch
    torch.manual_seed(cfg["execution"]["seed"])
    images = registered_images(dataset, images_subdir)
    status = {"images": len(images), "timing": {}}
    cache_dtype = cfg["features"]["cache_dtype"]
    scales = sorted(int(s) for s in cfg["features"]["scales"])
    preprocessing = preprocessing_record(cfg)

    language = None
    if cfg["features"]["language_backend"] == "dino_txt":
        try:
            language = load_language_model(cfg)
            status["language"] = "DONE"
        except BlockedError as e:
            status["language"] = "BLOCKED: {}".format(e)
            log("[extract] language backend BLOCKED: {}".format(e))
    else:
        status["language"] = "DISABLED"

    if language is None:
        visual_model, visual_ident = load_visual_encoder(cfg)
    t0 = time.time()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    from fruit3dgspp.features.encoders import VISUAL_SPACE_ID, language_space_id, scale_space_id, space_scale
    expected = []
    for s in scales:
        expected.append(scale_space_id(VISUAL_SPACE_ID, s))
        if language is not None:
            expected.append(language_space_id(cfg["features"]["language_patch_source"], s))
    expected = list(dict.fromkeys(expected))   # backbone language space == visual space
    from fruit3dgspp.progress import memory_note, progress
    log("[extract] {} images, scales {}, spaces {}, cache dtype {}{}".format(
        len(images), scales, expected, cache_dtype, " (resume: cached images are skipped)" if resume else ""))
    skipped = 0
    maps = []
    bar = progress(images, "[extract] encode", unit="img")
    for k, (name, path) in enumerate(bar):
        img_hash = sha256_file(path)
        if resume and all(_cached(run_dir, sp, name, img_hash, dict(preprocessing, scale=space_scale(sp)[1]))
                          for sp in expected):
            skipped += 1
            bar.set_postfix_str("encoded {} | cached {}".format(k + 1 - skipped, skipped))
            continue
        rgb = _load_rgb(path)
        for s in scales:      # one image at a time, one scale at a time (streamed, nothing kept)
            if language is not None:
                model, _, ident = language
                maps = list(extract_language_features(model, ident, rgb, name, cfg, s))
            else:
                maps = [extract_visual_features(visual_model, visual_ident, rgb, name, cfg, s)]
            written = set()
            for m in maps:   # patch source "backbone": aligned and raw maps are one space, write it once
                if m.space_id in written:
                    continue
                written.add(m.space_id)
                write_feature_map(run_dir, m, img_hash, dict(preprocessing, scale=s), cache_dtype)
            if k == 0:
                log("[extract] {} scale {}: {} -> {}".format(name, s, rgb.shape, ", ".join(
                    "{} {}".format(m.space_id, m.features.shape) for m in maps)))
            del maps
        bar.set_postfix_str("encoded {} | cached {} | {}".format(k + 1 - skipped, skipped, memory_note()))
    status["visual"] = "DONE"
    status["resumed_images_skipped"] = skipped
    status["timing"] = {"seconds": time.time() - t0,
                        "peak_gpu_mb": (torch.cuda.max_memory_allocated() / 2 ** 20) if torch.cuda.is_available() else None}
    spaces = {}
    for sp in expected:
        meta = _read_meta(run_dir, sp, images[0][0])
        spaces[sp] = {"dim": int(meta["shape"][-1]), "encoder": meta["encoder"], "dtype": cache_dtype}
        write_json(os.path.join(feature_dir(run_dir, sp), "index.json"),
                   {"space_id": sp, "images": [n for n, _ in images], "encoder": meta["encoder"],
                    "preprocessing": dict(preprocessing, scale=space_scale(sp)[1]),
                    "dataset": os.path.abspath(dataset)})
    status["spaces"] = spaces
    enc = len(images) - skipped
    log("[extract] done: {} encoded, {} already cached, {:.1f}s ({:.2f}s / encoded image) | spaces {}".format(
        enc, skipped, status["timing"]["seconds"], status["timing"]["seconds"] / max(enc, 1),
        {sp: "{}-d {}".format(v["dim"], v["dtype"]) for sp, v in spaces.items()}))

    if language is not None:
        status["text_encoder"] = "available"
    return status


def encode_queries(run_dir, cfg, labels):
    """Text embeddings for `labels` with the dino.txt text encoder (modern env).

    Writes <run_dir>/text/<space>.npz (+ .json) and returns the TextEmbeddings.
    Raises BlockedError when dino.txt is unavailable.
    """
    model, tokenizer, ident = load_language_model(cfg)
    emb = encode_text(model, tokenizer, ident, labels, cfg["query"]["prompt_templates"], cfg)
    # dino.txt's trained CLIP-style temperature (logits = exp(logit_scale) * cos); recorded for
    # consumers that turn cosines into probabilities without choosing a temperature themselves
    ls = getattr(model, "logit_scale", None)
    base = write_text_embeddings(run_dir, emb, "_".join(l.replace(" ", "-") for l in labels)[:120], {
        "encoder": ident, "logit_scale_exp": float(ls.detach().float().exp().item()) if ls is not None else None})
    return emb, base


def prompt_image_features(path, run_dir, cfg, encoder_cache):
    """Global-scale raw DINOv3 FeatureMap of one prompt image.

    Reuses <run_dir>/features when an entry of the same file name holds the
    same image bytes and preprocessing (a registered view: any environment);
    otherwise encodes the image now with the production extractor (modern
    environment; nothing is written to the feature cache, whose entries are
    the reconstructed views only).

    Args:
        path: prompt image file.
        run_dir: run folder.
        cfg: resolved configuration.
        encoder_cache: dict reused across calls to load the encoder once.

    Returns:
        (FeatureMap, {"source": "cache" | "encoded", "image_sha256": ...}).
    """
    from fruit3dgspp.features.encoders import VISUAL_SPACE_ID
    from fruit3dgspp.io import read_feature_map
    name = os.path.basename(path)
    sha = sha256_file(path)
    if _cached(run_dir, VISUAL_SPACE_ID, name, sha, dict(preprocessing_record(cfg), scale=1)):
        fmap, _ = read_feature_map(run_dir, VISUAL_SPACE_ID, name, mmap=False)
        return fmap, {"source": "cache", "image_sha256": sha}
    if "visual" not in encoder_cache:
        encoder_cache["visual"] = load_visual_encoder(cfg)
    model, ident = encoder_cache["visual"]
    fmap = extract_visual_features(model, ident, _load_rgb(path), name, cfg, 1)
    # round trip through the cache dtype: encoded and cached prompts are numerically alike
    fmap.features = fmap.features.astype(cfg["features"]["cache_dtype"]).astype(np.float32)
    return fmap, {"source": "encoded", "image_sha256": sha}
