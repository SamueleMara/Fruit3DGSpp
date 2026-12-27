"""Add the instance_id field to the PLYs of existing object-extract results (legacy env).

  PYTHONPATH=.:src ~/miniconda3/envs/gaussian_splatting/bin/python tools/add_instance_fields.py \
      R/objects/obj_... [R2/objects/obj_... ...]

New extractions write this field themselves. For folders made before that, this rewrites, in place,
fruit_only.ply and foreground_only.ply with the appended field instance_id (int32, -1 = in no object;
scene_labeled.ply and fruits/fruit_<k>.ply already have it), through
object_extraction.add_instance_fields_to_outputs. Nothing else in the files changes.
"""

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)


def main():
    """Update every object folder given on the command line and print the files it changed."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("object_dirs", nargs="+", help="<out>/objects/<object_id> folders")
    a = ap.parse_args()
    from fruit3dgspp.object_extraction import add_instance_fields_to_outputs
    for d in a.object_dirs:
        if not os.path.isfile(os.path.join(d, "object_labels.npz")):
            raise SystemExit("no object_labels.npz in {}".format(d))
    for d in a.object_dirs:
        r = add_instance_fields_to_outputs(d)
        print("{}: {}".format(d, ", ".join("{} ({} vertices)".format(k, n) for k, n in r.items()) or "nothing"))


if __name__ == "__main__":
    main()
