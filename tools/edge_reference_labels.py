"""Evaluation-only proxy edge labels of an object extraction's ROI graph from 2D reference instance masks.

Thin CLI over fruit3dgspp.mask_agreement (the only module that reads reference masks). For the edge list of a
contrastive_mv extraction (<object dir>/instance_affinity.npz) every endpoint gets, per scored view, the reference
instance holding >= 80 % of its exact compositing weight; per-edge counts of same / distinct instances are saved.
The labels are PROXY labels of the reference (on tree01: loopmap Grounded-SAM 2 masks, unverified model output) and
are used by diagnostics only, never by inference, training or selection.

  PYTHONPATH=.:src:submodules/diff-gaussian-rasterization python tools/edge_reference_labels.py --dataset D \
      --geometry M --out R --object-id obj_contrastive_mv_... --instance-dir D/mask_instances --every 8 --offset 0 \
      --exclude frame_00182.JPG --label dev --reference "loopmap Grounded-SAM 2 apple masks (unverified)"

Writes <out>/agreement/edge_reference__<label>__<object id>.npz (i, j, n_same, n_diff, views, reference).
"""

import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "src")]


def parse_args(argv=None):
    """Command-line arguments."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=os.path.join(ROOT, "configs", "fruit3dgspp", "contrastive_mv.yaml"))
    p.add_argument("--set", nargs="*", default=[], help="config overrides (as run_fruit3dgspp.py)")
    p.add_argument("--dataset", required=True)
    p.add_argument("--geometry", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--object-id", required=True, help="contrastive_mv extraction whose edge list is labelled")
    p.add_argument("--instance-dir", required=True, help="reference instances <stem>_instance_<i>.png")
    p.add_argument("--reference", required=True, help="what the reference is (recorded)")
    p.add_argument("--every", type=int, default=8)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--exclude", default="")
    p.add_argument("--label", required=True)
    return p.parse_args(argv)


def main(argv=None):
    """Label the edges and write the npz."""
    a = parse_args(argv)
    import numpy as np
    from fruit3dgspp import mask_agreement as MA
    from fruit3dgspp import pipeline as P
    from fruit3dgspp.config import load_config
    from fruit3dgspp.features.lifting import default_pipe
    from fruit3dgspp.io import read_json
    from fruit3dgspp.object_extraction import objects_dir
    from fruit3dgspp.progress import progress
    cfg = load_config(a.config, a.set)
    _, gaussians, cams, g_hash, _ = P._load_geometry(a.dataset, a.geometry, cfg, split="features")
    od = objects_dir(a.out, a.object_id)
    if read_json(os.path.join(od, "objects.json"))["geometry_hash"] != g_hash:
        raise SystemExit("objects {} were computed on another geometry".format(a.object_id))
    with np.load(os.path.join(od, "partition.npz")) as z:
        fidx = z["gaussian_id"]
    with np.load(os.path.join(od, "instance_affinity.npz")) as z:
        ei, ej = z["i"], z["j"]
    by = {c.image_name: c for c in cams}
    views = MA.select_views(by, a.every, a.offset, [], [v for v in a.exclude.split(",") if v])
    pipe = default_pipe()
    labs, t0 = [], time.time()
    for name in progress(views, "[edge-reference] views", unit="view"):
        cam = by[name]
        ri = MA.reference_instances(a.instance_dir, os.path.splitext(name)[0],
                                    (int(cam.image_height), int(cam.image_width)))
        labs.append(MA.node_reference_instances(cam, gaussians, pipe, fidx, ri))
    ns, nd = MA.reference_edge_counts(labs, ei, ej)
    odir = os.path.join(a.out, "agreement")
    os.makedirs(odir, exist_ok=True)
    path = os.path.join(odir, "edge_reference__{}__{}.npz".format(a.label, a.object_id))
    np.savez(path, i=ei, j=ej, n_same=ns, n_diff=nd, views=np.array(views), gaussian_id=fidx,
             reference=np.array(a.reference), node_labels=np.stack(labs).astype(np.int32))
    lab = MA.reference_edge_labels(ns, nd)
    print("edges {}: reference-SAME {}, reference-DIFFERENT {}, undecided {} ({:.0f} s) -> {}".format(
        len(ei), int((lab == 1).sum()), int((lab == -1).sum()), int((lab == 0).sum()), time.time() - t0, path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
