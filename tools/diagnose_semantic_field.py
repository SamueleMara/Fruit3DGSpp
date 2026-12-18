"""Where does the 3-class semantic debugger lose quality: 2D text-feature model or 3D lift?

Legacy environment (renders). Reads an existing semantic-debugger run; nothing
is trained, tuned or written outside <run>/semantic_debugger/diagnosis.
Per feature view it compares three label maps at full image resolution:

  2D tokens   argmax_c cos(token, t_c) of the cached DINOv3 tokens of that view
              (no 3D at all; pixel -> token by the production pixel_token_index)
  3D render   argmax of the coverage-normalised rerendered per-Gaussian
              probabilities (semantic_debugger.render_view_maps, same as the run)
  reference   optional evaluation-only fruit masks (fruit3dgspp.evaluation.load_gt
              layout). UNVERIFIED references measure agreement, not accuracy.

Reported (diagnosis/report.json + report.md + per-view panels):
  * fruit IoU / precision / recall and boundary F (2 px) of both maps vs the reference;
  * 2D-vs-3D class agreement on all pixels / reference-fruit / other pixels;
  * distance of false-positive fruit pixels to the nearest reference fruit (tokens);
  * class share of each map (is the background forced into a class already in 2D?);
  * distribution of the token cosines on reference-fruit vs other tokens: max_c cos,
    per-class cos and top-2 margin (does any absolute level separate "none of the
    three"? percentiles only, no threshold is chosen);
  * per-Gaussian physical size and lift support by predicted class.
No threshold or setting is selected with the reference.

  PYTHONPATH=.:src:submodules/diff-gaussian-rasterization \\
  ~/miniconda3/envs/gaussian_splatting/bin/python tools/diagnose_semantic_field.py \\
      --config configs/fruit3dgspp/semantic_debugger.yaml --dataset D --geometry G --run R \\
      [--reference REF] [--views 0]
"""

import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)


def pct(x, qs=(5, 25, 50, 75, 95)):
    """{p<q>: value} percentiles of the finite values of x (empty dict when none)."""
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    return {"p{}".format(q): float(np.percentile(x, q)) for q in qs} if x.size else {}


def token_class_map(fmap, T, H, W):
    """2D token-level maps of one view at image resolution.

    Returns (hard [H, W] int (-1 no token), token cosines [gh*gw, 3] float32,
    pixel->token index [H, W]).
    """
    from fruit3dgspp.features.grid import pixel_token_index
    D = fmap.features.shape[-1]
    tok = np.asarray(fmap.features, dtype=np.float32).reshape(-1, D)
    tok /= np.maximum(np.linalg.norm(tok, axis=1, keepdims=True), 1e-12)
    cos = tok @ T.T
    idx = pixel_token_index(fmap.grid, H, W)
    hard = np.where(idx >= 0, np.argmax(cos, axis=1)[np.maximum(idx, 0)], -1)
    return hard, cos, idx


def class_share(hard):
    """Share of fruit / leaf / branch among labelled pixels."""
    from fruit3dgspp.reasoning.semantic_debug import CLASS_NAMES
    n = max(int((hard >= 0).sum()), 1)
    return {c: float((hard == k).sum()) / n for k, c in enumerate(CLASS_NAMES)}


def panel(photo, hard2d, hard3d, ref, colors, title):
    """photo | 2D token classes | 3D rendered classes | reference outline, captioned, half resolution."""
    from fruit3dgspp import visualization as V
    from scipy.ndimage import binary_erosion
    cls_col, _ = colors

    def paint(h):
        out = np.zeros(h.shape + (3,), np.uint8)
        out[h >= 0] = cls_col[h[h >= 0]]
        if ref is not None:
            edge = ref & ~binary_erosion(ref, iterations=2)
            out[edge] = (255, 0, 255)
        return out
    tiles = [V.caption(photo, "photo | " + title),
             V.caption(paint(hard2d), "PREDICTION 2D tokens (no 3D); magenta = reference fruit edge"),
             V.caption(paint(hard3d), "PREDICTION 3D rerendered; magenta = reference fruit edge")]
    img = np.concatenate(tiles, axis=1)
    return img[::2, ::2]


def main(argv=None):
    """Run the diagnosis; returns 0."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--geometry", required=True)
    p.add_argument("--run", required=True, help="run folder of the semantic debugger (contains semantic_debugger/)")
    p.add_argument("--reference", default="", help="optional evaluation-only reference (diagnostic only)")
    p.add_argument("--views", type=int, default=0, help="feature views to analyse (0 = all)")
    p.add_argument("--set", nargs="*", default=[], help="config overrides a.b=v")
    a = p.parse_args(argv)

    import torch
    from PIL import Image
    from fruit3dgspp import evaluation as E
    from fruit3dgspp import pipeline as P
    from fruit3dgspp.config import load_config
    from fruit3dgspp.features.encoders import language_space_id
    from fruit3dgspp.features.lifting import default_pipe
    from fruit3dgspp.io import read_feature_map, write_json
    from fruit3dgspp.progress import progress
    from fruit3dgspp.reasoning import semantic_debug as SD
    from fruit3dgspp.reconstruction import scene_geometry_arrays
    from fruit3dgspp.semantic_debugger import _class_colors, render_view_maps

    cfg = load_config(a.config, a.set)
    sd = cfg["semantic_debugger"]
    space = language_space_id(cfg["features"]["language_patch_source"])
    text, tmeta = P._load_text(a.run, space, SD.all_prompts(sd["prompts"]), verbatim=True, with_meta=True)
    T, _ = SD.class_embeddings(text, sd["prompts"])
    tau, _ = SD.resolve_temperature(sd["temperature"], tmeta.get("logit_scale_exp"))
    z = np.load(os.path.join(a.run, "semantic_debugger", "gaussian_semantics.npz"))
    prob = np.stack([z["prob_" + c] for c in SD.CLASS_NAMES], axis=1).astype(np.float64)
    sem = {"prob": prob, "supported": z["predicted_class"] >= 0}
    out = os.path.join(a.run, "semantic_debugger", "diagnosis")
    os.makedirs(os.path.join(out, "panels"), exist_ok=True)
    gt = E.load_gt(a.reference) if a.reference else None
    colors = _class_colors(sd)

    _, gaussians, cams, _, _ = P._load_geometry(a.dataset, a.geometry, cfg)
    cams = cams if a.views <= 0 else cams[:a.views]
    pipe = default_pipe()
    views, cos_fruit_ref, cos_other = [], [], []
    pooled = {k: np.zeros(3, np.int64) for k in ("2d", "3d")}          # tp, fp, fn
    pooled_fp = {"2d": [], "3d": []}                                    # FP distances (tokens) per map
    for cam in progress(cams, "[diagnose] views", unit="view"):
        H, W = int(cam.image_height), int(cam.image_width)
        fmap, _ = read_feature_map(a.run, space, cam.image_name)
        hard2d, tcos, tidx = token_class_map(fmap, T, H, W)
        hard3d = render_view_maps(cam, gaussians, pipe, sem, sd["min_known"])["hard"]
        both = (hard2d >= 0) & (hard3d >= 0)
        rec = {"image_name": cam.image_name, "share_2d": class_share(hard2d), "share_3d": class_share(hard3d),
               "agree_2d_3d_all": float((hard2d[both] == hard3d[both]).mean())}
        ref = None
        stem = os.path.splitext(cam.image_name)[0]
        if gt is not None and stem in gt.get("semantic_2d", {}):
            ref = E.read_label_png(gt["semantic_2d"][stem], (H, W)) > 0
            for key, h in (("2d", hard2d), ("3d", hard3d)):
                m = E.semantic_metrics((h == 0).reshape(-1), (h >= 0).reshape(-1), ref.astype(np.int64).reshape(-1))
                pooled[key] += (m["tp"], m["fp"], m["fn"])
                rec["fruit_" + key] = {"iou": m["iou"], "precision": m["precision"], "recall": m["recall"],
                                       "boundary_f": E.boundary_f_score(h == 0, ref)["f"],
                                       "class_on_ref_fruit": class_share(np.where(ref, h, -1)),
                                       "class_on_other": class_share(np.where(~ref, h, -1))}
            # where do false-positive fruit pixels lie? distance to the nearest reference-fruit pixel,
            # in token units (16 px): near = context bleed around real fruit, far = elsewhere in the scene
            from scipy.ndimage import distance_transform_edt
            dist_tok = distance_transform_edt(~ref) / float(fmap.grid.patch)
            for key, h in (("2d", hard2d), ("3d", hard3d)):
                fp = (h == 0) & ~ref
                d = dist_tok[fp]
                rec["fruit_" + key]["fp_pixels"] = int(fp.sum())
                rec["fruit_" + key]["fp_share_within_tokens"] = {str(k): float((d <= k).mean()) if d.size else None
                                                                for k in (1, 2, 4, 8)}
                pooled_fp[key].append(d)
            rec["agree_2d_3d_ref_fruit"] = float((hard2d[both & ref] == hard3d[both & ref]).mean())
            rec["agree_2d_3d_other"] = float((hard2d[both & ~ref] == hard3d[both & ~ref]).mean())
            # token-level cosines split by the reference: tokens >= 50 % fruit vs tokens with no fruit
            frac = np.bincount(tidx[tidx >= 0], weights=ref[tidx >= 0], minlength=len(tcos)) / np.maximum(
                np.bincount(tidx[tidx >= 0], minlength=len(tcos)), 1)
            cos_fruit_ref.append(tcos[frac >= 0.5])
            cos_other.append(tcos[frac == 0])
        views.append(rec)
        with torch.no_grad():
            photo = (cam.original_image.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        Image.fromarray(panel(photo, hard2d, hard3d, ref, colors, cam.image_name)).save(
            os.path.join(out, "panels", stem + ".png"))

    report = {"note": "PREDICTIONS; the reference (if any) is a diagnostic, not ground truth; nothing was tuned",
              "tau": tau, "class_embedding_cosines": (T @ T.T).tolist(), "views": views}
    if gt is not None:
        prov = gt["provenance"]
        report["reference"] = {"dir": os.path.abspath(a.reference), "verified": prov.get("verified"),
                               "source": prov.get("source")}
        report["pooled_fruit"] = {k: {"iou": float(v[0] / max(v.sum(), 1)), "precision": float(v[0] / max(v[0] + v[1], 1)),
                                      "recall": float(v[0] / max(v[0] + v[2], 1))} for k, v in pooled.items()}
        report["fruit_fp_distance_tokens"] = {
            k: {"fp_pixels": int(sum(len(d) for d in v)),
                "share_within": {str(t): float(np.mean(np.concatenate(v) <= t)) for t in (1, 2, 4, 8)}}
            for k, v in pooled_fp.items()}
        cf, co = np.concatenate(cos_fruit_ref), np.concatenate(cos_other)
        dist = {}
        for name, c in (("tokens_ref_fruit", cf), ("tokens_no_fruit", co)):
            s = np.sort(c, axis=1)
            dist[name] = {"count": int(len(c)), "max_cos": pct(s[:, -1]), "top2_margin": pct(s[:, -1] - s[:, -2]),
                          "argmax_share": {k: float((np.argmax(c, axis=1) == i).mean())
                                           for i, k in enumerate(SD.CLASS_NAMES)}}
            for i, k in enumerate(SD.CLASS_NAMES):
                dist[name]["cos_" + k] = pct(c[:, i])
        report["token_cosines"] = dist
    geo = scene_geometry_arrays(gaussians)
    size = geo["scales"].max(axis=1)
    pred = z["predicted_class"]
    report["gaussians"] = {c: {"count": int((pred == k).sum()), "max_scale": pct(size[pred == k]),
                               "opacity": pct(geo["opacity"][pred == k]), "lift_n_views": pct(z["lift_n_views"][pred == k]),
                               "num_views": pct(z["num_views"][pred == k])}
                           for k, c in enumerate(list(SD.CLASS_NAMES))}
    report["gaussians"]["unsupported"] = {"count": int((pred < 0).sum()), "max_scale": pct(size[pred < 0])}
    write_json(os.path.join(out, "report.json"), report)
    print("wrote", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
