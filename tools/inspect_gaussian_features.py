"""Inspect a lifted feature field: re-render agreement with the 2D tokens and PCA images.

Legacy environment. For every camera (or --views) it writes to
<out>/diagnostics/<space>/:
  agreement.json        per-view and overall cosine between the re-rendered
                        lifted field and the 2D tokens (HELD-IN: the same views
                        were used for lifting), with the mean-token baseline;
  <image>_pca.png       left: 2D tokens, right: rendered lifted field, both
                        projected on the same 3 PCA axes (fitted on the valid
                        lifted features) -- a visualisation only;
  <image>_cos.png       per-pixel cosine map (black = not evaluated).

  PYTHONPATH=.:submodules/diff-gaussian-rasterization python tools/inspect_gaussian_features.py \
      --dataset D --geometry M --out R [--space SPACE_ID] [--views 3]
"""

import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)


def _to_rgb(x, lo, hi):
    """[3, H, W] -> uint8 [H, W, 3] with fixed per-channel range."""
    y = np.clip((x - lo[:, None, None]) / np.maximum(hi - lo, 1e-9)[:, None, None], 0, 1)
    return (y.transpose(1, 2, 0) * 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--geometry", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--space", default=None, help="feature space id (default: the DINOv3 visual space)")
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "fruit3dgspp", "default.yaml"))
    ap.add_argument("--views", type=int, default=0, help="evaluate only the first N cameras (0 = all)")
    ap.add_argument("--images_per_view", type=int, default=4, help="write PNGs for this many views")
    args = ap.parse_args()

    from PIL import Image
    from fruit3dgspp.config import load_config
    from fruit3dgspp.features.diagnostics import render_field_agreement
    from fruit3dgspp.features.encoders import VISUAL_SPACE_ID
    from fruit3dgspp.features.grid import pixel_token_index
    from fruit3dgspp.features.lifting import default_pipe
    from fruit3dgspp.io import mask_access_audit, read_feature_map, read_lifted_field, safe_space_dir, write_json
    from fruit3dgspp.reconstruction import cameras_hash, geometry_hash, load_frozen_scene

    cfg = load_config(args.config)
    space = args.space or VISUAL_SPACE_ID
    odir = os.path.join(args.out, "diagnostics", safe_space_dir(space))
    os.makedirs(odir, exist_ok=True)
    with mask_access_audit(strict=True):
        _, gaussians, cams = load_frozen_scene(args.dataset, args.geometry, cfg["geometry"]["iteration"],
                                               cfg["geometry"]["resolution"])
        fld = read_lifted_field(args.out, space, geometry_hash(gaussians), cameras_hash(cams))
        feats = fld.features
        V = feats[fld.valid].astype(np.float64)
        mean = V.mean(axis=0)
        _, _, vt = np.linalg.svd(V[:: max(1, len(V) // 100000)] - mean, full_matrices=False)
        basis = vt[:3].T                                     # [D, 3]
        pipe = default_pipe()
        per_view = []
        cams = cams[:args.views] if args.views > 0 else cams
        for k, cam in enumerate(cams):
            fmap, _ = read_feature_map(args.out, space, cam.image_name)
            stats, cos_map, project = render_field_agreement(cam, gaussians, pipe, feats, fmap,
                                                             cfg["lifting"]["channel_chunk"])
            per_view.append(stats)
            print("[inspect] {}: mean cos {:.3f} (mean-token baseline {:.3f}) on {:.1%} of pixels".format(
                cam.image_name, stats["mean_cos"], stats["baseline_mean_token_cos"], stats["evaluated_fraction"]))
            if k < args.images_per_view:
                H, W = cos_map.shape
                tok = pixel_token_index(fmap.grid, H, W)
                T = np.asarray(fmap.features, dtype=np.float32).reshape(-1, fmap.features.shape[-1])
                T = T / np.linalg.norm(T, axis=1, keepdims=True)
                img2d = ((T - mean) @ basis)[np.maximum(tok, 0)].transpose(2, 0, 1)
                img2d[:, tok < 0] = 0
                rendered, A = project(basis, mean)
                # rendered = sum beta (f - mean) basis: divide by coverage to compare with tokens
                rendered = np.where(A[None] > 1e-3, rendered / np.maximum(A[None], 1e-3), 0)
                lo, hi = np.percentile(img2d.reshape(3, -1), 2, axis=1), np.percentile(img2d.reshape(3, -1), 98, axis=1)
                Image.fromarray(np.concatenate([_to_rgb(img2d, lo, hi), _to_rgb(rendered, lo, hi)], axis=1)).save(
                    os.path.join(odir, os.path.splitext(cam.image_name)[0] + "_pca.png"))
                cm = np.nan_to_num((cos_map + 1) / 2, nan=0.0)
                Image.fromarray((np.clip(cm, 0, 1) * 255).astype(np.uint8)).save(
                    os.path.join(odir, os.path.splitext(cam.image_name)[0] + "_cos.png"))
    px = np.array([v["evaluated_pixels"] for v in per_view], dtype=np.float64)
    summary = {
        "space_id": space, "protocol": "held-in (views used for lifting)",
        "pixel_weighted_mean_cos": float(np.sum(px * [v["mean_cos"] for v in per_view]) / px.sum()),
        "pixel_weighted_baseline_cos": float(np.sum(px * [v["baseline_mean_token_cos"] for v in per_view]) / px.sum()),
        "views": per_view}
    write_json(os.path.join(odir, "agreement.json"), summary)
    print("[inspect] overall mean cos {:.3f} vs mean-token baseline {:.3f} ({} views) -> {}".format(
        summary["pixel_weighted_mean_cos"], summary["pixel_weighted_baseline_cos"], len(per_view), odir))


if __name__ == "__main__":
    main()
