"""Split a COLMAP scene into parts for separate training, or merge the trained parts.

    python tools/partition_scene.py split --source <dataset> --out <dir> --parts N
    python tools/partition_scene.py merge --out <dir> [--iteration 30000]
    python tools/partition_scene.py get   --out <dir> <key>      # e.g. scene_extent, parts

Layout of <dir>: partition.json, parts/part_XX (COLMAP datasets),
models/part_XX (trained by tools/train_partitioned.sh), merged (merge output).
The method is described in utils/colmap_partition.py.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.colmap_partition import PARTITION_FILENAME, partition_scene  # noqa: E402
from utils.partition_merge import merge_partitioned_models  # noqa: E402


def cmd_split(args):
    """Write the parts and print one summary line per part."""
    manifest = partition_scene(args.source, args.out, args.parts, overlap=args.overlap,
                               min_view_fraction=args.min_view_fraction, images_subdir=args.images)
    print("scene: {} images, {} SfM points, extent {:.4f}".format(
        manifest["num_images"], manifest["num_points"], manifest["scene_extent"]))
    for p in manifest["parts"]:
        print("{}: {} images ({} cameras inside the cell), {} SfM points ({} inside the cell), "
              "own extent {:.4f}".format(p["name"], p["num_images"], p["cameras_in_cell"], p["num_points"],
                                         p["points_in_cell"], p["own_extent"]))
    print("manifest: {}".format(os.path.join(args.out, PARTITION_FILENAME)))


def cmd_merge(args):
    """Merge models/part_XX into merged/ and print the report."""
    report = merge_partitioned_models(args.out, iteration=args.iteration, merged_dir=args.merged_dir)
    print(json.dumps(report, indent=2))


def cmd_get(args):
    """Print one manifest value; 'parts' prints the part names, one per line."""
    with open(os.path.join(args.out, PARTITION_FILENAME)) as f:
        manifest = json.load(f)
    if args.key == "parts":
        print("\n".join(p["name"] for p in manifest["parts"]))
    else:
        print(manifest[args.key])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    split = sub.add_parser("split", help="partition a COLMAP dataset into N datasets")
    split.add_argument("--source", required=True, help="dataset root (sparse/0 + images)")
    split.add_argument("--out", required=True, help="output folder")
    split.add_argument("--parts", type=int, required=True, help="number of parts")
    split.add_argument("--overlap", type=float, default=0.2,
                       help="enlargement of each cell for image selection, fraction of its size per side")
    split.add_argument("--min_view_fraction", type=float, default=0.25,
                       help="an image joins a cell when this fraction of its SfM observations is inside "
                            "the enlarged cell")
    split.add_argument("--images", default="images", help="image folder name inside --source")
    split.set_defaults(func=cmd_split)

    merge = sub.add_parser("merge", help="crop each trained part to its cell and merge")
    merge.add_argument("--out", required=True, help="folder holding partition.json and models/")
    merge.add_argument("--iteration", type=int, default=-1, help="-1 = last iteration saved by every part")
    merge.add_argument("--merged_dir", default=None, help="output model folder (default <out>/merged)")
    merge.set_defaults(func=cmd_merge)

    get = sub.add_parser("get", help="print a value of partition.json")
    get.add_argument("--out", required=True)
    get.add_argument("key")
    get.set_defaults(func=cmd_get)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
