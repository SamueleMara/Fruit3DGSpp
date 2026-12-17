"""Validate a measured-depth manifest and write an RGB-D copy of a COLMAP dataset.

Legacy or modern environment (numpy + OpenCV). Wraps
fruit3dgspp.depth.load_manifest / write_trainer_dataset: the output dataset
has images/ symlinked to the original, sparse/0 copied with a
depth_params.json (one global scale, "valid_from_nonzero": true) and
depths/<stem>.png 16-bit inverse depth, so the legacy trainer's `-d depths`
loss uses only measured pixels. The original dataset is never modified.

The manifest must state units, depth type, registration and the metric scale
of the reconstruction (scene_units_per_meter); a null scale is BLOCKED
(fruit3dgspp.depth docstring for the schema).

  python tools/prepare_rgbd_depth.py --manifest depth.json --dataset D --out D_RGBD [--check-only]
  # then, e.g.: python train.py -s D_RGBD -d depths ...
"""

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", help="new dataset folder (must not exist or be empty)")
    ap.add_argument("--images", default="images")
    ap.add_argument("--check-only", action="store_true", help="validate the manifest and every depth image only")
    args = ap.parse_args()

    from fruit3dgspp.depth import load_manifest, metric_depth, write_trainer_dataset
    man = load_manifest(args.manifest)
    if args.check_only:
        rep = {}
        for name in sorted(man["images"]):
            d = metric_depth(man, name)
            rep[name] = None if d is None else {"shape": list(d[0].shape), "valid_fraction": float(d[1].mean()),
                                                "median_valid_m": float(np.median(d[0][d[1]]))
                                                if d[1].any() else None}
        print(json.dumps(rep, indent=2))
        return 0
    if not args.out:
        raise SystemExit("--out is required unless --check-only")
    print(json.dumps(write_trainer_dataset(man, args.dataset, args.out, args.images), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
