"""Train a CLEAN RGB-only full-scene 3DGS checkpoint under the mask-access audit.

Legacy environment. Runs the unchanged `train.training` (same parser, same
defaults as `python train.py`) inside fruit3dgspp.io.mask_access_audit(strict=True):
any Python-level open of a path under masks/, mask_instances/, masked_images/
or rgb_mask*/ aborts the run. Mask options are refused outright
(--mask_dir, --rgb_mask_dir). Writes <model>/provenance_fruit3dgspp.json with
geometry_kind "clean_rgb_geometry", the full argument set, git state and the
audit result.

Audit scope: files opened through Python (builtins.open, io.open, os.open;
PIL and numpy use these). Native readers that bypass Python (e.g. cv2.imread)
are not intercepted; the trainer loads RGB images through PIL.

  PYTHONPATH=.:submodules/diff-gaussian-rasterization python tools/train_clean_rgb.py \
      -s DATASET -m output/lemons_rgbonly --iterations 30000 --disable_viewer
"""

import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)

FORBIDDEN = ("--mask_dir", "--rgb_mask_dir")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    bad = [a for a in argv if a.split("=")[0] in FORBIDDEN]
    if bad:
        raise SystemExit("clean RGB training refuses mask options: {}".format(bad))
    import torch
    from argparse import ArgumentParser
    from arguments import ModelParams, OptimizationParams, PipelineParams
    import train as T
    from fruit3dgspp.io import mask_access_audit, write_json
    from fruit3dgspp.pipeline import git_state

    # same parser as train.py's __main__ block
    parser = ArgumentParser(description="clean RGB training")
    lp, op, pp = ModelParams(parser), OptimizationParams(parser), PipelineParams(parser)
    parser.add_argument("--debug_from", type=int, default=-1)
    parser.add_argument("--detect_anomaly", action="store_true", default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[7_000, 30_000])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[7_000, 30_000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--disable_viewer", action="store_true", default=False)
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str, default=None)
    args = parser.parse_args(argv)
    args.save_iterations.append(args.iterations)
    if getattr(args, "rgb_mask_dir", ""):
        raise SystemExit("clean RGB training refuses --rgb_mask_dir")
    T.safe_state(args.quiet)
    if not args.disable_viewer:
        T.network_gui.init("127.0.0.1", 6009)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)

    t0 = time.time()
    record = {"geometry_kind": "clean_rgb_geometry", "trainer": "train.training (unchanged)",
              "arguments": {k: v for k, v in vars(args).items()}, "git": git_state(),
              "mask_audit": {"strict": True, "scope": "python open/io.open/os.open"}}
    with mask_access_audit(strict=True) as hits:
        T.training(lp.extract(args), op.extract(args), pp.extract(args), args.test_iterations,
                   args.save_iterations, args.checkpoint_iterations, args.start_checkpoint, args.debug_from,
                   mask_dir=None)
    record["mask_audit"]["mask_files_opened"] = list(hits)
    record["seconds"] = time.time() - t0
    record["peak_gpu_mb"] = torch.cuda.max_memory_allocated() / 2 ** 20
    write_json(os.path.join(args.model_path, "provenance_fruit3dgspp.json"), record)
    print(json.dumps({k: record[k] for k in ("geometry_kind", "seconds", "peak_gpu_mb")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
