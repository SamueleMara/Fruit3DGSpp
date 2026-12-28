"""Train / run the whole Fruit3DGS++ pipeline on one scene (thin entry point; steps in fruit3dgspp.scene_runner).

  ~/miniconda3/envs/gaussian_splatting/bin/python train_fruit3dgspp.py \
      --scene lemons --dataset D --geometry G --out OUT --fruit-type lemon

Default steps: geometry (clean RGB 3DGS, skipped when trained) -> extract -> encode -> lift -> semantic ->
proposals -> instances (per-Gaussian contrastive instance features trained on the SAM proposals of every view, then
3D clustering of the target-fruit Gaussians: object-extract --backend contrastive). Optional steps: regionfruit
(fruit evidence from self-trained SAM-region decisions; later steps use the field it makes), mcm -> grow (MCM
region association + region growing). Each step runs in its own process and conda env and is resumable (rerun the
same command after a failure: finished work is reused, the MCM view stage continues after its last finished
view). Choose steps with --steps,
or start from an existing semantic field with --semantic-id. Log: <out>/logs/train_<scene>_<time>.log (+ .json
summary). Exit code 0 only when every selected step finished.
(train.py is the original 3DGS trainer, used by the geometry step: this file does not replace it.)
"""

import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))


def parse_args(argv=None):
    """Parse the per-scene command line (scene, inputs, steps, reference view, environments)."""
    from fruit3dgspp.scene_runner import DEFAULT_PYTHON, DEFAULT_STEPS, STEPS
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scene", required=True, help="scene name (logs, summaries)")
    p.add_argument("--dataset", required=True, help="COLMAP dataset root (images/, sparse/0)")
    p.add_argument("--geometry", required=True, help="clean RGB 3DGS model folder (trained here when missing)")
    p.add_argument("--out", required=True, help="run folder of this scene")
    p.add_argument("--fruit-type", required=True,
                   help="fruit species, several comma-separated for a multi-species scene (lemon,apricot,peach)")
    p.add_argument("--config", default=os.path.join(ROOT, "configs", "fruit3dgspp", "mcm.yaml"),
                   help="config of every step up to mcm (default configs/fruit3dgspp/mcm.yaml)")
    p.add_argument("--grow-config", default=os.path.join(ROOT, "configs", "fruit3dgspp", "region_growth.yaml"),
                   help="config of the grow step (default configs/fruit3dgspp/region_growth.yaml)")
    p.add_argument("--steps", default=",".join(DEFAULT_STEPS),
                   help="comma-separated steps to run, in pipeline order (default: {}; all steps: {})".format(
                       ",".join(DEFAULT_STEPS), ",".join(STEPS)))
    p.add_argument("--semantic-id", help="use this finished semantic field (skips encode and semantic)")
    p.add_argument("--feature-scales", help="DINOv3 token scales, e.g. 1,4 (sets features.scales)")
    p.add_argument("--semantic-scale", type=int, help="scale the semantic field scores (semantic_field.feature_scale)")
    p.add_argument("--set", nargs="*", action="append", default=[], metavar="KEY=VALUE",
                   help="config overrides passed to every step, e.g. mcm.points_per_side=32 (repeatable)")
    p.add_argument("--reference-image", help="one registered view whose fruit labels drive the fruit / leaf / wood "
                   "detectors (semantic_field.detection.fruit_source reference; needs --reference-label)")
    p.add_argument("--reference-label", help="its label image (--reference-format)")
    p.add_argument("--reference-source", help="who / what produced the labels (recorded with the field)")
    p.add_argument("--reference-format", default="binary_mask", choices=("binary_mask", "indexed"),
                   help="binary_mask: 255 fruit / 0 not fruit (default); indexed: semantic_field.reference.class_map")
    p.add_argument("--debug", action="store_true", help="write the visual debug outputs (3 views by default)")
    p.add_argument("--iterations", type=int, default=30000, help="geometry: 3DGS iterations (default 30000)")
    p.add_argument("--images-on-cpu", action="store_true",
                   help="geometry: keep training images in RAM, not on the GPU (large scenes such as tree01)")
    p.add_argument("--python-gs", default=os.environ.get("FRUIT3DGSPP_PY_GS", DEFAULT_PYTHON["gs"]),
                   help="gaussian_splatting interpreter (env FRUIT3DGSPP_PY_GS)")
    p.add_argument("--python-dino", default=os.environ.get("FRUIT3DGSPP_PY_DINO", DEFAULT_PYTHON["dino"]),
                   help="loopmap interpreter: DINOv3 / dino.txt (env FRUIT3DGSPP_PY_DINO)")
    p.add_argument("--python-sam", default=os.environ.get("FRUIT3DGSPP_PY_SAM", DEFAULT_PYTHON["sam"]),
                   help="grounded-sam2 interpreter: SAM proposals (env FRUIT3DGSPP_PY_SAM)")
    p.add_argument("--log", help="log file (default <out>/logs/train_<scene>_<time>.log)")
    p.add_argument("--dry-run", action="store_true", help="print the step commands, run nothing")
    a = p.parse_args(argv)
    a.set = [o for group in a.set for o in group]
    if a.feature_scales:
        a.set.append("features.scales=[{}]".format(a.feature_scales))
    if a.semantic_scale is not None:
        a.set.append("semantic_field.feature_scale={}".format(a.semantic_scale))
    if any((a.reference_image, a.reference_label, a.reference_source)):
        if not (a.reference_image and a.reference_label and a.reference_source):
            p.error("--reference-image, --reference-label and --reference-source go together")
        for n in ("reference_image", "reference_label"):
            if not os.path.isfile(getattr(a, n)):
                p.error("--{} not found: {}".format(n.replace("_", "-"), getattr(a, n)))
        # every step: the threshold decision with the reference fruit source (the later steps read the field)
        a.set += ["semantic_field.decision=threshold", "semantic_field.detection.fruit_source=reference"]
    a.steps = [s.strip() for s in a.steps.split(",") if s.strip()]
    bad = [s for s in a.steps if s not in STEPS]
    if bad:
        p.error("unknown --steps {} (choose from {})".format(bad, ",".join(STEPS)))
    for n in ("dataset",):
        if not os.path.isdir(getattr(a, n)):
            p.error("--{} is not a folder: {}".format(n, getattr(a, n)))
    for n in ("python_gs", "python_dino", "python_sam"):
        if not os.path.isfile(os.path.expanduser(getattr(a, n))):
            p.error("--{} not found: {}".format(n.replace("_", "-"), getattr(a, n)))
    return a


def main(argv=None):
    """Run the requested steps for one scene; 0 when DONE or DRY_RUN, 1 otherwise."""
    from fruit3dgspp.scene_runner import run_scene
    a = parse_args(argv)
    log = a.log or os.path.join(a.out, "logs", "train_{}_{}.log".format(a.scene, time.strftime("%Y%m%d_%H%M%S")))
    res = run_scene(a, log)
    return 0 if res["status"] in ("DONE", "DRY_RUN") else 1


if __name__ == "__main__":
    sys.exit(main())
