"""dino.txt load check, official-notebook parity and 2D zero-shot relevance maps.

Modern environment (DINOv3 / dino.txt). Uses only production functions
(fruit3dgspp.features.encoders: load_language_model, encode_text,
extract_language_features, preprocess) so the maps shown are exactly what the
`extract` / `encode-text` stages produce. Three checks:

1. Load: every key of the dino.txt file is consumed by the model and nothing
   outside the backbone is missing (load_language_model raises otherwise);
   key / parameter counts are reported.
2. Official parity: the per-patch aligned features of our preprocessing are
   compared with the official zero-shot segmentation notebook's path
   (dinov3/notebooks/dinotxt_segmentation_inference.ipynb: PIL short-side
   bicubic resize, ToTensor, ImageNet normalisation, bicubic stretch to a patch
   multiple, visual_model.get_class_and_patch_tokens) at the same token grid.
   Reported: per-patch cosine between the two feature maps and the agreement
   of the per-patch class argmax. Differences come only from resampling.
3. Zero-shot maps (2D, per image, no 3D): raw cosine to the target prompt(s),
   margin m = mean_target cos - max_competitor cos (the M5 margin, here per
   patch) and the per-patch argmax class. These are PREDICTIONS from relative
   similarities, not calibrated probabilities and not evaluated against GT.

  python tools/check_language_model.py --config configs/fruit3dgspp/contrastive_field.yaml \
      --dataset D --out R [--images 6] [--targets lemon] [--competitors leaf branch stem background]

Writes <out>/language_check/{report.json, <image>_zeroshot.png}.
"""

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)


def pick_images(images, k):
    """k evenly spaced (name, path) entries of the sorted registered image list."""
    if k <= 0 or k >= len(images):
        return list(images)
    idx = np.unique(np.linspace(0, len(images) - 1, k).round().astype(int))
    return [images[i] for i in idx]


def official_tokens(model, path, short_side, device):
    """Head and backbone patch tokens via the official notebook's preprocessing.

    PIL bicubic short-side resize to `short_side`, ToTensor, ImageNet
    normalisation, bicubic stretch to the next patch multiple, then
    model.visual_model.get_class_and_patch_tokens, as in encode_image() of
    dinotxt_segmentation_inference.ipynb. That function returns (head class
    token, HEAD patch tokens, BACKBONE patch tokens); the notebook compares text
    with the third output (backbone), while training aligns text with the mean
    of the second (head). Both are returned so each can be compared like for like.

    Returns:
        ({"head": [gh, gw, D], "backbone": [gh, gw, D]} float32 numpy,
        L2-normalised; (H', W') resized size before the stretch).
    """
    import math
    import PIL.Image
    import torch
    import torch.nn.functional as F
    from fruit3dgspp.features.encoders import IMAGENET_MEAN, IMAGENET_STD
    img = PIL.Image.open(path).convert("RGB")
    w, h = img.size
    if w < h:
        nw, nh = short_side, int(short_side * h / w)
    else:
        nh, nw = short_side, int(short_side * w / h)
    img = img.resize((nw, nh), PIL.Image.BICUBIC)
    # TVT.ToTensor + Normalize, written out (torchvision is not installed here):
    # uint8 HWC -> float CHW in [0, 1], then (x - mean) / std per channel
    x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)
    x = (x - torch.tensor(IMAGENET_MEAN)[:, None, None]) / torch.tensor(IMAGENET_STD)[:, None, None]
    x = x[None].to(device)
    P = model.visual_model.backbone.patch_size
    H2, W2 = math.ceil(nh / P) * P, math.ceil(nw / P) * P
    if (nh, nw) != (H2, W2):
        x = F.interpolate(x, size=(H2, W2), mode="bicubic", align_corners=False)
    with torch.inference_mode():
        _, head, backbone = model.visual_model.get_class_and_patch_tokens(x)
    out = {k: F.normalize(t[0].reshape(H2 // P, W2 // P, -1).float(), dim=-1).cpu().numpy()
           for k, t in (("head", head), ("backbone", backbone))}
    return out, (nh, nw)


def class_cosines(tokens, text):
    """tokens [gh, gw, D] unit, text [C, D] unit -> cosines [C, gh, gw]."""
    return np.einsum("cd,hwd->chw", text, tokens)


def margin_map(cos, n_targets):
    """M5 margin per patch: mean over the first n_targets classes minus max over the rest."""
    s_pos = cos[:n_targets].mean(axis=0)
    s_neg = cos[n_targets:].max(axis=0) if cos.shape[0] > n_targets else np.zeros_like(s_pos)
    return s_pos - s_neg


def load_reference_mask(folder, image_name):
    """Binary [H, W] bool reference mask <folder>/<image_name>, or None if missing."""
    from PIL import Image
    p = os.path.join(folder, image_name)
    if not os.path.exists(p):
        return None
    return np.asarray(Image.open(p).convert("L")) > 127


def token_fraction(mask, gh, gw):
    """Fraction of each token footprint covered by `mask` -> [gh, gw].

    With fit "stretch" the token grid spans the whole original image, so a box
    (area-average) resize of the mask to (gw, gh) gives the covered fraction.
    """
    from PIL import Image
    im = Image.fromarray(mask.astype(np.float32))
    return np.asarray(im.resize((gw, gh), Image.BOX), dtype=np.float64)


def upsample_nearest(a, H, W):
    """[gh, gw] array -> [H, W] by nearest token lookup (token footprint = block)."""
    gh, gw = a.shape
    ys = np.minimum((np.arange(H) * gh) // H, gh - 1)
    xs = np.minimum((np.arange(W) * gw) // W, gw - 1)
    return a[ys][:, xs]


def zero_shot_panel(rgb, cos, margin, labels, n_targets, pos_margin, ref=None, source=""):
    """Captioned 2x2 panel: RGB (+ reference mask tint) | target cosine | margin | argmax class."""
    from fruit3dgspp import visualization as V
    H, W = rgb.shape[:2]
    tc = cos[:n_targets].mean(axis=0)
    p1 = V.caption(V.colorize_scalar(upsample_nearest(tc, H, W), float(tc.min()), float(tc.max())),
                   "PREDICTION target cosine [{:.3f}, {:.3f}] (relative)".format(float(tc.min()), float(tc.max())))
    m = upsample_nearest(margin, H, W)
    p2 = V.caption(V.colorize_scalar(m, -0.1, 0.1),
                   "PREDICTION margin m (-0.1..0.1); m>{:.2f}: {:.1%} of patches".format(
                       pos_margin, float((margin > pos_margin).mean())))
    from PIL import Image, ImageDraw
    am = upsample_nearest(cos.argmax(axis=0), H, W)
    im = Image.fromarray(V.colorize_labels(am, rgb, alpha=0.55))
    dr = ImageDraw.Draw(im)
    pal = V.label_colors(len(labels))     # same palette colorize_labels uses (index = class)
    for i, l in enumerate(labels):        # colour legend, top-left
        dr.rectangle([6, 6 + 18 * i, 20, 20 + 18 * i], fill=tuple(int(c) for c in pal[i]))
        dr.text((26, 7 + 18 * i), l, fill=(255, 255, 255))
    p3 = V.caption(np.asarray(im), "PREDICTION per-patch argmax class")
    if ref is not None:
        tint = rgb.copy()
        tint[ref] = (0.4 * tint[ref] + 0.6 * np.array([255, 0, 0])).astype(np.uint8)
        p0 = V.caption(tint, "input RGB, red = REFERENCE Grounded-SAM-2 mask (not GT) | tokens: " + source)
    else:
        p0 = V.caption(rgb, "input RGB | tokens: " + source)
    top = np.concatenate([p0, p1], axis=1)
    bot = np.concatenate([p2, p3], axis=1)
    return np.concatenate([top, bot], axis=0)


def main(argv=None):
    """CLI entry: load check, official parity, zero-shot maps -> report.json + PNGs."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--images", type=int, default=6, help="evenly spaced images to check (0 = all)")
    ap.add_argument("--targets", nargs="+", default=["lemon"])
    ap.add_argument("--competitors", nargs="+", default=["leaf", "branch", "stem", "background"])
    ap.add_argument("--official-short-side", type=int, default=512, help="notebook default resize")
    ap.add_argument("--scales", type=int, nargs="+", default=[1], help="extraction scales (1 = global, >1 tiled)")
    ap.add_argument("--reference-masks", default="",
                    help="folder of binary masks named like the images, diagnostic reference only (not GT)")
    ap.add_argument("--set", action="append", default=[], help="config override a.b=value")
    args = ap.parse_args(argv)

    import torch
    from PIL import Image
    from fruit3dgspp.config import load_config
    from fruit3dgspp.features.encoders import encode_text, extract_language_features, load_language_model
    from fruit3dgspp.features.extract import registered_images
    cfg = load_config(args.config, args.set)
    odir = os.path.join(args.out, "language_check")
    os.makedirs(odir, exist_ok=True)
    device = cfg["features"]["device"]

    # 1. load (raises on missing / unexpected keys)
    model, tokenizer, ident = load_language_model(cfg)
    sd = torch.load(cfg["features"]["language_weights"], map_location="cpu")
    model_keys = set(model.state_dict().keys())
    report = {"load": {"file_keys": len(sd), "file_keys_in_model": int(sum(k in model_keys for k in sd)),
                       "file_params": int(sum(v.numel() for v in sd.values())),
                       "file_shape_mismatches": [k for k, v in sd.items()
                                                 if k in model_keys and tuple(model.state_dict()[k].shape) != tuple(v.shape)],
                       "ident": ident}}
    del sd

    labels = list(args.targets) + list(args.competitors)
    text = encode_text(model, tokenizer, ident, labels, cfg["query"]["prompt_templates"], cfg)
    T = np.asarray(text.vectors, dtype=np.float32)
    report["text"] = {"labels": labels, "prompts": text.prompts, "dim": int(T.shape[1]),
                      "pairwise_cos": np.round(T @ T.T, 4).tolist()}

    from fruit3dgspp.features.grid import make_grid_transform
    from fruit3dgspp.features.encoders import preprocess
    from fruit3dgspp.reasoning.contrastive import pair_auc
    import torch.nn.functional as F
    patch = model.visual_model.backbone.patch_size
    nt = len(args.targets)
    pos_margin = float(cfg["query"]["positive_margin"])
    per_image, pooled = {}, {}
    for name, path in pick_images(registered_images(args.dataset), args.images):
        rgb = np.asarray(Image.open(path).convert("RGB"))
        ref = load_reference_mask(args.reference_masks, name) if args.reference_masks else None
        rec = {"official_parity": {}, "zero_shot": {}}
        # 2. official parity at the notebook's grid, like for like per token source
        off, (nh, nw) = official_tokens(model, path, args.official_short_side, device)
        grid = make_grid_transform(rgb.shape[0], rgb.shape[1], patch, long_side=max(nh, nw), fit="stretch")
        if (grid.grid_h, grid.grid_w) == off["head"].shape[:2]:
            with torch.inference_mode():
                _, head, backbone = model.visual_model.get_class_and_patch_tokens(preprocess(rgb, grid, device))
            for src, t in (("head", head), ("backbone", backbone)):
                ours = F.normalize(t[0].reshape(grid.grid_h, grid.grid_w, -1).float(), dim=-1).cpu().numpy()
                pc = (ours * off[src]).sum(-1)
                rec["official_parity"][src] = {
                    "grid": list(ours.shape[:2]), "patch_cos_min": float(pc.min()),
                    "patch_cos_p01": float(np.percentile(pc, 1)), "patch_cos_median": float(np.median(pc)),
                    "argmax_agreement": float((class_cosines(ours, T).argmax(0)
                                               == class_cosines(off[src], T).argmax(0)).mean())}
        else:
            rec["official_parity"] = {"grid_mismatch": [list(off["head"].shape[:2]), [grid.grid_h, grid.grid_w]]}
        # 3. zero-shot maps with the production extractor; one forward gives head (aligned
        #    with language_patch_source=head) and backbone (the raw map) tokens
        for sc in args.scales:
            aligned, raw = extract_language_features(model, ident, rgb, name, cfg, scale=sc)
            for src, fm in (("head", aligned), ("backbone", raw)):
                key = "{}_s{}".format(src, sc)
                cos = class_cosines(fm.features, T)
                m = margin_map(cos, nt)
                am = cos.argmax(0)
                r = {"grid": list(fm.features.shape[:2]),
                     "target_cos": {"min": float(cos[0].min()), "median": float(np.median(cos[0])),
                                    "max": float(cos[0].max())},
                     "margin": {"p50": float(np.median(m)), "p95": float(np.percentile(m, 95)), "max": float(m.max())},
                     "frac_margin_above_positive": float((m > pos_margin).mean()),
                     "argmax_fraction": {l: float((am == i).mean()) for i, l in enumerate(labels)}}
                if ref is not None:
                    frac = token_fraction(ref, fm.features.shape[0], fm.features.shape[1])
                    inside, outside = frac >= 0.5, frac == 0
                    tc = cos[:nt].mean(0)
                    r["reference"] = {"tokens_inside": int(inside.sum()), "tokens_outside": int(outside.sum()),
                                      "auc_target_cos": pair_auc(tc[inside], tc[outside]),
                                      "auc_margin": pair_auc(m[inside], m[outside]),
                                      "argmax_target_recall": float((am[inside] < nt).mean()) if inside.any() else None,
                                      "argmax_target_precision": float(inside[am < nt].mean()) if (am < nt).any() else None}
                    pl = pooled.setdefault(key, {"tc_in": [], "tc_out": [], "m_in": [], "m_out": []})
                    pl["tc_in"].append(tc[inside]); pl["tc_out"].append(tc[outside])
                    pl["m_in"].append(m[inside]); pl["m_out"].append(m[outside])
                rec["zero_shot"][key] = r
                if sc == args.scales[0]:
                    Image.fromarray(zero_shot_panel(rgb, cos, m, labels, nt, pos_margin, ref, src)).save(
                        os.path.join(odir, "{}_{}_zeroshot.png".format(os.path.splitext(name)[0], src)))
        per_image[name] = rec
        print(name, json.dumps(rec))
    report["images"] = per_image
    report["pooled_reference"] = {
        k: {"auc_target_cos": pair_auc(np.concatenate(v["tc_in"]), np.concatenate(v["tc_out"])),
            "auc_margin": pair_auc(np.concatenate(v["m_in"]), np.concatenate(v["m_out"])),
            "tokens_inside": int(sum(x.size for x in v["tc_in"]))} for k, v in pooled.items()}
    report["note"] = ("2D per-image predictions from relative cosines. Reference masks (if given) are "
                      "Grounded-SAM-2 predictions used only for this diagnostic, not verified ground truth "
                      "and never an input of the pipeline. Official parity compares our preprocessing with "
                      "the notebook's for the same token source.")
    with open(os.path.join(odir, "report.json"), "w") as f:
        json.dump(report, f, indent=1)
    print("load:", json.dumps({k: v for k, v in report["load"].items() if k != "ident"}))
    print("pooled reference:", json.dumps(report["pooled_reference"]))
    print("text pairwise cos:", report["text"]["pairwise_cos"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
