"""Evaluation-only reference folder from existing per-view binary masks.

Converts a dataset's binary foreground masks (and optional per-instance masks
named <stem>_instance_<k>.png) into the layout `run_fruit3dgspp.py evaluate`
reads (fruit3dgspp.evaluation.load_gt):

  <out>/provenance.json        evaluation_only: true, source, verified flag
  <out>/semantic/<stem>.png    0 background, 1 foreground
  <out>/instance/<stem>.png    0 background, k + 1 for instance mask k

The masks are copied as they are: nothing is fixed, filtered or tuned. When
they are model predictions (e.g. Grounded SAM 2), say so with --source and
leave --verified off, so every metric computed against them is labelled as
agreement with a reference model, not accuracy against ground truth.
Overlapping instance masks: the later index wins; overlap pixels are counted
in provenance.json.

  python tools/build_reference_annotations.py --masks D/masks --instances D/mask_instances \
      --out R --source "Grounded SAM 2 predictions (GroundingDINO + SAM 2), not manually verified"
"""

import argparse
import json
import os
import re
import sys

import numpy as np


def instance_files(folder):
    """{stem: [(k, path), ...] sorted by k} for files <stem>_instance_<k>.png."""
    out = {}
    pat = re.compile(r"^(.*)_instance_(\d+)\.png$")
    for f in sorted(os.listdir(folder)):
        m = pat.match(f)
        if m:
            out.setdefault(m.group(1), []).append((int(m.group(2)), os.path.join(folder, f)))
    return {s: sorted(v) for s, v in out.items()}


def read_binary(path):
    """Binary [H, W] bool mask (> 127 after conversion to grey)."""
    from PIL import Image
    with Image.open(path) as im:
        return np.asarray(im.convert("L")) > 127


def build(masks, instances, out, source, verified):
    """Write the reference folder; returns the provenance dict."""
    from PIL import Image
    os.makedirs(os.path.join(out, "semantic"), exist_ok=True)
    stats = {"semantic_views": 0, "instance_views": 0, "instances": 0, "instance_overlap_pixels": 0}
    for f in sorted(os.listdir(masks)):
        if f.lower().endswith(".png"):
            sem = read_binary(os.path.join(masks, f)).astype(np.uint8)
            Image.fromarray(sem).save(os.path.join(out, "semantic", os.path.splitext(f)[0] + ".png"))
            stats["semantic_views"] += 1
    if instances:
        os.makedirs(os.path.join(out, "instance"), exist_ok=True)
        for stem, files in instance_files(instances).items():
            lab = None
            for k, p in files:
                m = read_binary(p)
                if lab is None:
                    lab = np.zeros(m.shape, dtype=np.uint16)
                stats["instance_overlap_pixels"] += int((m & (lab > 0)).sum())
                lab[m] = k + 1
                stats["instances"] += 1
            Image.fromarray(lab).save(os.path.join(out, "instance", stem + ".png"))
            stats["instance_views"] += 1
    prov = {"evaluation_only": True, "source": source, "verified": bool(verified),
            "masks_dir": os.path.abspath(masks), "instances_dir": os.path.abspath(instances) if instances else None,
            "stats": stats,
            "note": "metrics against this folder measure agreement with the source, "
                    "not accuracy, unless verified is true"}
    with open(os.path.join(out, "provenance.json"), "w") as fh:
        json.dump(prov, fh, indent=1)
    return prov


def main(argv=None):
    """CLI entry."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--masks", required=True, help="binary foreground masks named like the images")
    ap.add_argument("--instances", default="", help="per-instance masks <stem>_instance_<k>.png (optional)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--source", required=True, help="where the masks come from (recorded)")
    ap.add_argument("--verified", action="store_true", help="masks were manually verified")
    args = ap.parse_args(argv)
    print(json.dumps(build(args.masks, args.instances, args.out, args.source, args.verified), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
