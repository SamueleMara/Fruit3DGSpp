"""Rendered 2D panels of a Fruit3DGS++ run (predictions only, no accuracy).

Legacy environment. Same stage as `run_fruit3dgspp.py visualize`
(fruit3dgspp.pipeline.stage_visualize), for several queries at once: for every
--query-id it writes <out>/queries/<id>/visualizations/<image>.png (RGB render,
raw relevance, refined relevance, instance map with projected OBBs, support);
without --query-id it writes <out>/visualizations (RGB, support and a PCA image
of the visual field).

  PYTHONPATH=.:submodules/diff-gaussian-rasterization python tools/visualize_3d_reasoning.py \
      --dataset D --geometry M --out R [--query-id ID1 ID2] [--views 4] [--set KEY=VALUE ...]
"""

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--geometry", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--query-id", nargs="*", default=[None])
    ap.add_argument("--views", type=int, default=4)
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "fruit3dgspp", "default.yaml"))
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()

    from fruit3dgspp.config import load_config
    from fruit3dgspp.pipeline import stage_visualize
    cfg = load_config(args.config, args.set)
    ok = True
    for qid in args.query_id or [None]:
        res = stage_visualize(args.dataset, args.geometry, args.out, cfg, qid, args.views)
        ok &= res["status"] == "DONE"
        print(json.dumps({k: v for k, v in res.items() if k not in ("config", "git", "environment")},
                         indent=2, default=str)[:2000])
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
