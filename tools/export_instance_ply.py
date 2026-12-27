"""Write fruit_instances.ply for an object-extract result that already exists (legacy env).

  PYTHONPATH=.:src ~/miniconda3/envs/gaussian_splatting/bin/python tools/export_instance_ply.py \
      --object-dir R/objects/obj_... --geometry M [--iteration -1]

New extractions write this file themselves (object_extraction.stage_object_extract); this tool gives the
same file for folders made before that, from their stored object_labels.npz (instance_id) and the frozen
checkpoint, through the same export.write_instance_ply. It writes <object-dir>/fruit_instances.ply and
modifies nothing else.
"""

import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)


def main():
    """Parse the arguments, read the stored instance ids and write fruit_instances.ply."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--object-dir", required=True, help="<out>/objects/<object_id> folder")
    ap.add_argument("--geometry", required=True, help="trained 3DGS model folder the extraction used")
    ap.add_argument("--iteration", type=int, default=-1, help="checkpoint iteration (-1 = latest)")
    a = ap.parse_args()
    from fruit3dgspp.export import write_instance_ply
    from fruit3dgspp.reconstruction import checkpoint_ply_path
    labels = os.path.join(a.object_dir, "object_labels.npz")
    if not os.path.isfile(labels):
        raise SystemExit("no object_labels.npz in {}".format(a.object_dir))
    ply, it = checkpoint_ply_path(a.geometry, a.iteration)
    if not os.path.isfile(ply):
        raise SystemExit("checkpoint PLY not found: {}".format(ply))
    inst = np.load(labels)["instance_id"]
    r = write_instance_ply(ply, os.path.join(a.object_dir, "fruit_instances.ply"), inst)
    print("{}: {} Gaussians of {} instances (checkpoint iteration {}), {:.1f} MB".format(
        r["path"], r["gaussians"], r["instances"], it, r["bytes"] / 2 ** 20))


if __name__ == "__main__":
    main()
