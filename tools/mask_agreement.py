"""Score a semantic field and / or an object extraction against an external 2D mask reference (evaluation only).

Thin CLI over fruit3dgspp.mask_agreement. The reference is NOT ground truth unless it is a verified annotation;
the JSON says so. Run in the gaussian_splatting environment, e.g. (tree01, Grounded-SAM reference):

  PYTHONPATH=.:src:submodules/diff-gaussian-rasterization python tools/mask_agreement.py \
      --dataset D --geometry M --out R --semantic-id sem_... [--object-id obj_...] \
      --mask-dir D/masks --instance-dir D/mask_instances --every 8 --offset 4 --label test \
      --reference "loopmap Grounded-SAM 2 apple masks (unverified model output)"

Writes <out>/agreement/<label>__<semantic or object id>.json (per-view and pooled numbers).
"""

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "src")]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=os.path.join(ROOT, "configs", "fruit3dgspp", "mcm.yaml"))
    p.add_argument("--set", nargs="*", default=[], help="config overrides (as run_fruit3dgspp.py)")
    p.add_argument("--dataset", required=True)
    p.add_argument("--geometry", required=True)
    p.add_argument("--out", required=True, help="run folder holding semantics/ and objects/")
    p.add_argument("--semantic-id", help="semantic field to score (pixel fruit mask)")
    p.add_argument("--object-id", help="object extraction to score (instances and their union)")
    p.add_argument("--mask-dir", required=True, help="binary reference masks <stem>.png (nonzero = fruit)")
    p.add_argument("--instance-dir", default="", help="reference instances <stem>_instance_<i>.png")
    p.add_argument("--reference", required=True, help="what the reference is (recorded in the JSON)")
    p.add_argument("--every", type=int, default=8, help="score every k-th sorted view ...")
    p.add_argument("--offset", type=int, default=0, help="... starting at this index")
    p.add_argument("--views", default="", help="comma-separated view names (instead of --every / --offset)")
    p.add_argument("--exclude", default="", help="comma-separated view names never scored")
    p.add_argument("--label", required=True, help="name of this view set (dev / test / ...)")
    p.add_argument("--split", default="features", choices=("features", "heldout", "all"),
                   help="cameras to choose from: the feature views (default), the held-out views, or all")
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    if not (a.semantic_id or a.object_id):
        raise SystemExit("give --semantic-id and / or --object-id")
    import numpy as np
    from fruit3dgspp import mask_agreement as MA
    from fruit3dgspp import pipeline as P
    from fruit3dgspp.config import load_config
    from fruit3dgspp.evaluation import read_label_png
    from fruit3dgspp.features.lifting import default_pipe
    from fruit3dgspp.io import read_json, write_json
    from fruit3dgspp.object_extraction import load_semantic, objects_dir
    from fruit3dgspp.progress import progress
    cfg = load_config(a.config, a.set)
    scene, gaussians, cams, g_hash, c_hash = P._load_geometry(a.dataset, a.geometry, cfg, split=a.split)
    sem = inst = None
    if a.semantic_id:
        sem, srec = load_semantic(a.out, a.semantic_id)
        if srec["geometry_hash"] != g_hash:
            raise SystemExit("semantic field {} was computed on another geometry".format(a.semantic_id))
    if a.object_id:
        orec = read_json(os.path.join(objects_dir(a.out, a.object_id), "objects.json"))
        if orec["geometry_hash"] != g_hash:
            raise SystemExit("objects {} were computed on another geometry".format(a.object_id))
        inst = np.load(os.path.join(objects_dir(a.out, a.object_id), "object_labels.npz"))["instance_id"]
    by_name = {c.image_name: c for c in cams}
    views = MA.select_views(by_name, a.every, a.offset, [v for v in a.views.split(",") if v],
                            [v for v in a.exclude.split(",") if v])
    pipe = default_pipe()
    per_view = []
    t0 = time.time()
    for name in progress(views, "[mask-agreement] views", unit="view"):
        cam = by_name[name]
        stem = os.path.splitext(name)[0]
        H, W = int(cam.image_height), int(cam.image_width)
        ref = read_label_png(os.path.join(a.mask_dir, stem + ".png"), (H, W)) > 0
        ref_inst = MA.reference_instances(a.instance_dir, stem, (H, W)) if a.instance_dir else np.full((H, W), -1)
        per_view.append(MA.view_agreement(cam, gaussians, pipe, ref, ref_inst, sem, inst))
    res = {"label": a.label, "split": a.split, "semantic_id": a.semantic_id, "object_id": a.object_id, "views": views,
           "reference": a.reference, "mask_dir": os.path.abspath(a.mask_dir),
           "instance_dir": os.path.abspath(a.instance_dir) if a.instance_dir else None,
           "reference_status": "UNVERIFIED reference unless stated otherwise: numbers measure agreement with it, "
                               "not accuracy",
           "pooled": MA.pool(per_view), "per_view": per_view, "seconds": round(time.time() - t0, 1)}
    odir = os.path.join(a.out, "agreement")
    os.makedirs(odir, exist_ok=True)
    path = os.path.join(odir, "{}__{}.json".format(a.label, a.object_id or a.semantic_id))
    write_json(path, res)
    print(json.dumps(res["pooled"], indent=2))
    print("written", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
