"""Fruit3DGS++ (mask-free language-guided 3D reasoning) -- command-line entry point.

Stages and the environment each runs in (see docs/fruit3dgspp_implementation_status.md):

  inspect            legacy  record checkpoint, cameras, hashes
  extract            modern  dense DINOv3 (+ dino.txt) features -> <out>/features   (+ tiled local scales: features.scales)
  encode-text        modern  dino.txt text embeddings for a query -> <out>/text
  encode-classes     modern  verbatim dino.txt embeddings of the semantic-debugger prompt families -> <out>/text
  encode-image-prompt any/modern  class prototypes from labelled prompt images (--prompt-image I --prompt-mask M)
                             -> <out>/text + <out>/prompts/<id>; any env when every prompt image is a cached
                             view, else modern (DINOv3). Replaces the text vectors: query / run --image-prompt <id>
  lift               legacy  exact full-contributor lift -> <out>/lifted
  observe            legacy  exact sparse patch contributions + per-view observations -> <out>/observations
  build-graph        legacy  query-independent surface graph + multi-view evidence -> <out>/graph
  mine-pairs         any     LOCAL+/FRAGMENT+/BOUNDARY- pair table (no text, no masks) -> <out>/graph
  train-field        legacy  F2 distillation + F3/F4 instance projector -> <out>/fields/contrastive/<id>
  partition          any     category-independent signed partition (M6, no text) -> <out>/partitions/<id|direct>
  optimize-features  legacy  Stage D feature-only optimisation -> lifted/<space>.optimized
  compress           legacy  PCA of the lifted fields (--dims 32 64 128 256) -> lifted/<space>.pca<d>
  query              legacy  3D relevance + graph diffusion -> <out>/queries/<id>
  instances          legacy  instance reasoning (G1-G5 or signed_fragment_merge [--field-id]) + PLY / OBB export
  visualize          legacy  rendered PNG panels (predictions)
  evaluate           legacy  metrics against evaluation-only ground truth -> <out>/metrics.json
  semantic-debug     legacy  3-class (fruit/leaf/branch) per-Gaussian semantics, view consistency, PLYs and
                             rerendered maps of a lifted field [--field-id direct|optimized|distilled]
                             -> <out>/semantic_debugger (needs encode-classes first)
  run                legacy  lift -> [optimize] -> [compress] -> query -> instances -> visualize
                             (features and text embeddings must exist; optional stages only when enabled)

Examples:
  python run_fruit3dgspp.py extract --config configs/fruit3dgspp/default.yaml --dataset D --out R
  python run_fruit3dgspp.py lift    --config configs/fruit3dgspp/default.yaml --dataset D --geometry M --out R
  python run_fruit3dgspp.py query   --dataset D --geometry M --out R --prompt lemon \
      --negative-prompts leaf branch stem background
  python run_fruit3dgspp.py evaluate --dataset D --geometry M --out R --query-id ID --ground-truth GT
  python run_fruit3dgspp.py encode-image-prompt --config configs/fruit3dgspp/visual_prompt.yaml --out R \
      --prompt-image D/images/rgb_015.png --prompt-mask LABELS/rgb_015.png
  python run_fruit3dgspp.py query --config configs/fruit3dgspp/visual_prompt.yaml --dataset D --geometry M \
      --out R --image-prompt vp_<id>
"""

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)

COMMANDS = ["inspect", "extract", "encode-text", "lift", "observe", "build-graph", "mine-pairs", "train-field", "partition", "optimize-features", "compress", "query", "instances",
            "visualize", "evaluate", "run", "encode-classes", "semantic-debug", "encode-image-prompt"]
NEEDS = {"inspect": ("dataset", "geometry"), "extract": ("dataset",), "encode-text": ("prompt",),
         "lift": ("dataset", "geometry"), "observe": ("dataset", "geometry"), "build-graph": ("dataset", "geometry"),
         "mine-pairs": (), "train-field": (), "partition": (), "optimize-features": ("dataset", "geometry"), "compress": (),
         "query": ("dataset", "geometry"),          # + text labels or --image-prompt (checked in main)
         "instances": ("dataset", "geometry", "query_id"), "visualize": ("dataset", "geometry"),
         "evaluate": ("dataset", "geometry", "query_id", "ground_truth"),
         "run": ("dataset", "geometry"),
         "encode-classes": (), "semantic-debug": ("dataset", "geometry"),
         "encode-image-prompt": ("prompt_image", "prompt_mask")}
# semantic-debug --field-id: which lifted field of the text-aligned space is debugged
LIFTED_VARIANTS = ("direct", "optimized", "distilled")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=COMMANDS)
    p.add_argument("--config", default=os.path.join(ROOT, "configs", "fruit3dgspp", "default.yaml"))
    p.add_argument("--set", nargs="*", action="append", default=[], metavar="KEY=VALUE",
                   help="config overrides, e.g. semantic.lambda_graph=2 (repeatable: every --set is applied, in order)")
    p.add_argument("--dataset", help="COLMAP dataset root (images/, sparse/0)")
    p.add_argument("--geometry", help="trained full-scene model folder (frozen)")
    p.add_argument("--out", required=True, help="run folder")
    p.add_argument("--images", default="images", help="image folder inside --dataset")
    p.add_argument("--prompt", nargs="+", default=[], help="target label(s) (equivalent prompts)")
    p.add_argument("--negative-prompts", nargs="+", default=[], help="competing labels")
    p.add_argument("--prompt-image", nargs="+", default=[], help="encode-image-prompt: prompt image(s)")
    p.add_argument("--prompt-mask", nargs="+", default=[],
                   help="encode-image-prompt: label image(s), one per prompt image (classes: visual_prompt.classes)")
    p.add_argument("--image-prompt", help="query / run: use the prototypes of this image prompt id instead of "
                   "text labels; encode-image-prompt: the id to assign (default: content hash)")
    p.add_argument("--query-id", help="query folder name under <out>/queries (default: derived from the prompts)")
    p.add_argument("--field-id", help="contrastive feature field (fields/contrastive/<id>) for partition / instances; "
                   "for semantic-debug the lifted field variant: direct | optimized | distilled")
    p.add_argument("--debug-out", help="semantic-debug output folder (default <out>/semantic_debugger)")
    p.add_argument("--ground-truth", help="evaluation-only ground-truth folder (evaluate only)")
    p.add_argument("--dims", nargs="+", type=int, help="PCA sizes for compress (default features.compression_dim)")
    p.add_argument("--views", type=int, default=4, help="cameras rendered by visualize")
    p.add_argument("--partition", help="visualize: also draw <out>/partitions/<name> (e.g. direct or a field id)")
    p.add_argument("--device", help="override features.device and execution.device")
    p.add_argument("--seed", type=int, help="override execution.seed")
    p.add_argument("--resume", action="store_true", help="skip extraction / lifting that is already up to date")
    p.add_argument("--dry-run", action="store_true", help="validate configuration, paths and estimate sizes only")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    from fruit3dgspp.config import load_config
    overrides = [o for group in args.set for o in group]   # --set may be given several times
    if args.device:
        overrides += ["features.device={}".format(args.device), "execution.device={}".format(args.device)]
    if args.seed is not None:
        overrides.append("execution.seed={}".format(args.seed))
    if args.command == "semantic-debug" and args.field_id:
        if args.field_id not in LIFTED_VARIANTS:
            raise SystemExit("semantic-debug --field-id must be one of {}: the debugger scores text cosines, and only "
                             "the lifted fields share dino.txt's text space (contrastive fields do not)".format(
                                 ", ".join(LIFTED_VARIANTS)))
        overrides.append("query.field_variant={}".format(args.field_id))
    cfg = load_config(args.config, overrides)

    missing = [n for n in NEEDS[args.command] if not getattr(args, n)]
    if missing:
        raise SystemExit("{} needs --{}".format(args.command, ", --".join(m.replace("_", "-") for m in missing)))
    if args.command in ("query", "run"):
        if args.image_prompt and (args.prompt or args.negative_prompts):
            raise SystemExit("{}: give --image-prompt or --prompt/--negative-prompts, not both".format(args.command))
        if not args.image_prompt and not (args.prompt and args.negative_prompts):
            raise SystemExit("{} needs --prompt and --negative-prompts, or --image-prompt".format(args.command))
    for n in ("dataset", "geometry", "ground_truth"):
        if getattr(args, n) and not os.path.isdir(getattr(args, n)):
            raise SystemExit("--{} is not a folder: {}".format(n.replace("_", "-"), getattr(args, n)))
    from fruit3dgspp import pipeline as P
    if args.dry_run:
        print("dry run: configuration valid; paths exist; NOTHING executed")
        print(json.dumps({"config": cfg, "estimate": P.dry_run_estimate(args.dataset, args.geometry, args.out, cfg)},
                         indent=2, default=str))
        return 0

    import random
    import numpy as np
    random.seed(cfg["execution"]["seed"])
    np.random.seed(cfg["execution"]["seed"])
    os.makedirs(args.out, exist_ok=True)
    qid = args.query_id
    if args.command == "inspect":
        res = P.stage_inspect(args.dataset, args.geometry, args.out, cfg)
    elif args.command == "extract":
        res = P.stage_extract(args.dataset, args.out, cfg, args.images, resume=args.resume)
    elif args.command == "encode-classes":
        res = P.stage_encode_classes(args.out, cfg)
    elif args.command == "semantic-debug":
        from fruit3dgspp.semantic_debugger import stage_semantic_debug
        res = stage_semantic_debug(args.dataset, args.geometry, args.out, cfg, args.debug_out)
    elif args.command == "encode-image-prompt":
        res = P.stage_encode_image_prompt(args.out, cfg, args.prompt_image, args.prompt_mask, args.image_prompt)
    elif args.command == "encode-text":
        res = P.stage_encode_text(args.out, cfg, args.prompt, args.negative_prompts)
    elif args.command == "lift":
        res = P.stage_lift(args.dataset, args.geometry, args.out, cfg, resume=args.resume)
    elif args.command == "observe":
        res = P.stage_observe(args.dataset, args.geometry, args.out, cfg)
    elif args.command == "build-graph":
        res = P.stage_build_graph(args.dataset, args.geometry, args.out, cfg)
    elif args.command == "mine-pairs":
        res = P.stage_mine_pairs(args.out, cfg)
    elif args.command == "train-field":
        res = P.stage_train_field(args.out, cfg)
    elif args.command == "partition":
        res = P.stage_partition(args.out, cfg, args.field_id)
    elif args.command == "optimize-features":
        res = P.stage_optimize(args.dataset, args.geometry, args.out, cfg)
    elif args.command == "compress":
        src = "optimized" if cfg["query"]["field_variant"] == "optimized" else ""
        res = P.stage_compress(args.out, cfg, args.dims, source_variant=src)
    elif args.command == "query":
        res = P.stage_query(args.dataset, args.geometry, args.out, cfg, args.prompt, args.negative_prompts, qid,
                            image_prompt=args.image_prompt)
    elif args.command == "instances":
        res = P.stage_instances(args.dataset, args.geometry, args.out, cfg, qid, args.field_id)
    elif args.command == "visualize":
        res = P.stage_visualize(args.dataset, args.geometry, args.out, cfg, qid, args.views, args.partition)
    elif args.command == "evaluate":
        res = P.stage_evaluate(args.dataset, args.geometry, args.out, cfg, qid, args.ground_truth)
    else:  # run: optional stages only when enabled in the configuration
        res = P.stage_lift(args.dataset, args.geometry, args.out, cfg, resume=args.resume)
        if res["status"] == "DONE" and cfg["lifting"]["optimize"]:
            res = P.stage_optimize(args.dataset, args.geometry, args.out, cfg)
        if res["status"] == "DONE" and cfg["features"]["compression"] == "pca":
            res = P.stage_compress(args.out, cfg, None,
                                   source_variant="optimized" if cfg["query"]["field_variant"] == "optimized" else "")
        if res["status"] == "DONE":
            res = P.stage_query(args.dataset, args.geometry, args.out, cfg, args.prompt, args.negative_prompts, qid,
                                image_prompt=args.image_prompt)
        if res["status"] == "DONE":
            qid = res["query_id"]
            res = P.stage_instances(args.dataset, args.geometry, args.out, cfg, qid, args.field_id)
        if res["status"] == "DONE":
            res = P.stage_visualize(args.dataset, args.geometry, args.out, cfg, qid, args.views)
    summary = {k: v for k, v in res.items() if k not in ("config", "git", "environment")}
    print(json.dumps(summary, indent=2, default=str)[:4000])
    return 0 if res["status"] == "DONE" else 1


if __name__ == "__main__":
    sys.exit(main())
