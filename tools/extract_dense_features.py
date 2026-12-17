"""Dense feature extraction at every configured scale, with tiled-vs-global agreement.

Modern environment (DINOv3). Runs the same stage as `run_fruit3dgspp.py
extract` (fruit3dgspp.pipeline.stage_extract). Afterwards, for every local
scale s > 1 of every base space, the local tokens are compared with the
global tokens of the same image (the local grid average-pooled onto the
global one, fruit3dgspp.features.tiling.compare_to_coarse), and the token
step in original-image pixels of every scale is reported. Written to
<out>/features/<local space>/compare_to_global.json. This measures agreement
between two extractions and token spacing, not accuracy.

  python tools/extract_dense_features.py --dataset D --out R --set "features.scales=[1,2,4]" [--resume]
"""

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)


def compare_spaces(run, fine_space, coarse_space, image_names):
    """Per-image compare_to_coarse of two cached spaces of one run.

    Images missing in either cache are listed, not skipped silently. The
    global grid must divide the local one (true when the global input size is a
    patch multiple: fit "stretch" or "pad").
    Returns {"per_image": {...}, "missing": [...], "summary": {...}}.
    """
    from fruit3dgspp.features.tiling import compare_to_coarse
    from fruit3dgspp.io import read_feature_map
    per, missing, steps = {}, [], {}
    for name in image_names:
        try:
            fine, fmeta = read_feature_map(run, fine_space, name)
            coarse, cmeta = read_feature_map(run, coarse_space, name)
        except FileNotFoundError:
            missing.append(name)
            continue
        per[name] = compare_to_coarse(np.asarray(fine.features, np.float32), fine.valid,
                                      np.asarray(coarse.features, np.float32), coarse.valid)
        per[name]["fine_grid"] = list(fine.features.shape[:2])
        per[name]["coarse_grid"] = list(coarse.features.shape[:2])
        steps = {"fine_token_step_original_px": [fine.grid.orig_h / fine.grid.grid_h,
                                                 fine.grid.orig_w / fine.grid.grid_w],
                 "coarse_token_step_original_px": [coarse.grid.orig_h / coarse.grid.grid_h,
                                                   coarse.grid.orig_w / coarse.grid.grid_w],
                 "fine_tiles_per_image": (fmeta["encoder"].get("tiling") or {}).get("tiles")}
    means = [v["mean_cos"] for v in per.values() if v["mean_cos"] is not None]
    summary = dict(steps, images_compared=len(per),
                   mean_of_image_mean_cos=float(np.mean(means)) if means else None,
                   min_image_mean_cos=float(np.min(means)) if means else None)
    return {"run": os.path.abspath(run), "fine_space": fine_space, "coarse_space": coarse_space,
            "per_image": per, "missing": missing, "summary": summary}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--images", default="images")
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "fruit3dgspp", "default.yaml"))
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    from fruit3dgspp.config import load_config
    from fruit3dgspp.features.extract import registered_images
    from fruit3dgspp.io import feature_dir, write_json
    from fruit3dgspp.pipeline import available_spaces, stage_extract
    cfg = load_config(args.config, args.set)
    os.makedirs(args.out, exist_ok=True)
    res = stage_extract(args.dataset, args.out, cfg, args.images, resume=args.resume)
    print(json.dumps({k: v for k, v in res.items() if k not in ("config", "git", "environment")},
                     indent=2, default=str)[:3000])
    if res["status"] != "DONE":
        return 1
    from fruit3dgspp.features.encoders import space_scale
    names = [n for n, _ in registered_images(args.dataset, args.images)]
    spaces = available_spaces(args.out)
    for space in spaces:
        base, s = space_scale(space)
        if s > 1 and base in spaces:
            rep = compare_spaces(args.out, space, base, names)
            write_json(os.path.join(feature_dir(args.out, space), "compare_to_global.json"), rep)
            print(space, json.dumps(rep["summary"]), "missing:", len(rep["missing"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
