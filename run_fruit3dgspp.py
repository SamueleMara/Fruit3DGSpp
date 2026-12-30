"""Fruit3DGS++ (mask-free language-guided 3D reasoning) -- command-line entry point.

Stages and the environment each runs in (see notes/fruit3dgspp_implementation_status.md):

  inspect            legacy  record checkpoint, cameras, hashes
  extract            modern  dense DINOv3 (+ dino.txt) features -> <out>/features
                             (+ tiled local scales: features.scales)
  encode-text        modern  dino.txt text embeddings for a query -> <out>/text
  encode-classes     modern  verbatim dino.txt embeddings of a class set's prompt families -> <out>/text
                             (--class-set semantic_debugger [default] | semantic_field [+ --fruit-type])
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
  evaluate           legacy  metrics against evaluation-only ground truth -> <out>/metrics.v2.json
                             (evaluation version 2; the version-1 metrics.json is never rewritten)
  semantic-debug     legacy  3-class (fruit/leaf/branch) per-Gaussian semantics, view consistency, PLYs and
                             rerendered maps of a lifted field [--field-id direct|optimized|distilled]
                             -> <out>/semantic_debugger (needs encode-classes first)
  semantic-fit       legacy  four-class semantic field (background / target fruit / leaf / wood, unknown status):
                             --mode zero-shot | one-shot (--reference-image I --reference-label L, one labelled view)
                             -> <out>/semantics/<id> (needs encode-classes --class-set semantic_field)
  object-extract     legacy  boundary graph + segmentation backend (object_segmentation.backend) + per-fruit
                             Gaussian subsets, observed / inferred geometry -> <out>/objects/<id> (--semantic-id)
  propose-regions    SAM     class-agnostic SAM1 region proposals of the feature views of --semantic-id (MCM
                             integration; any env with torch + torchvision + segment_anything, e.g. via
                             mcm.sam_repo) -> <out>/regions/<id>; then object-extract --backend mcm
                             --region-id <id> (proposal-assisted, annotation-free; not mask-free); then
                             optionally object-extract --backend mcm_grow --seed-object-id <obj_mcm id>
                             (competitive region growing of the mcm cores over the stored surface graph), or
                             object-extract --backend contrastive --region-id <id> (per-Gaussian instance features
                             trained contrastively on the proposals of every view, then 3D clustering; settings:
                             contrastive_instances), or --backend contrastive_mv --region-id <id> (opt-in signed
                             graph of embedding cosine, local 3D distance and multi-view proposal evidence;
                             settings contrastive_mv, configs/fruit3dgspp/contrastive_mv.yaml)
  region-fruit       legacy  new semantic field whose fruit evidence comes from the SAM regions of --region-id,
                             classified by a logistic regression self-trained on the text scores of --semantic-id
                             (pseudo labels, annotation-free) and lifted onto the Gaussians -> <out>/semantics/
                             sem_regionfruit_<...>; use it as --semantic-id of object-extract (fruit3dgspp.
                             region_semantics; settings: region_fruit)
  train-instance-field legacy  multi-view instance embedding as its own artifact -> <out>/instance_embeddings/
                             emb_<id> (2D InfoNCE + verified pair term; contact_refine.embedding_anchor_pairs /
                             embedding_boundary_2d add the contact options); use it with object-extract --backend
                             contrastive_mv --set contrastive_mv.embedding_source=emb_<id> (needs --semantic-id,
                             --region-id; fruit3dgspp.instance_field)
  debug-field       legacy  visual debugger: fixed-basis PCA renders / PLYs of the lifted DINOv3 field per scale and
                             variant, four-class renders / PLYs (fixed palette, UNKNOWN = status), MCM association
                             panels, instance / growth PLYs, native 3DGS subsets, manifest + index.html
                             -> <out>/debug/<id> (--debug-dir); optional --semantic-id / --object-id (id or latest),
                             --debug-scales 1,4, --debug-views N | all | img1,img2
  evaluate-3d        any     3D metrics of an extraction against an independent 3D reference (--reference-3d),
                             otherwise NOT_EVALUATED -> <out>/objects/<id>/metrics_3d.json
  run                legacy  lift -> [optimize] -> [compress] -> query -> instances -> visualize
                             (features and text embeddings must exist; optional stages only when enabled)

Artifact ids: --semantic-id / --region-id / --seed-object-id / --object-id accept `latest` wherever they name an
EXISTING artifact (the newest finished one in --out; regions: covering the field's feature views; evaluate-3d objects:
of --semantic-id / --backend when given; --seed-object-id: the newest mcm extraction of --semantic-id).
The chosen id is printed to stderr.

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
  python run_fruit3dgspp.py encode-classes --class-set semantic_field --fruit-type lemon \
      --config configs/fruit3dgspp/object_extraction.yaml --out R
  python run_fruit3dgspp.py semantic-fit --config configs/fruit3dgspp/object_extraction.yaml --dataset D \
      --geometry M --out R --mode zero-shot --fruit-type lemon
  python run_fruit3dgspp.py semantic-fit --config configs/fruit3dgspp/object_extraction.yaml --dataset D \
      --geometry M --out R --mode one-shot --fruit-type lemon --reference-image D/images/rgb_015.png \
      --reference-label LABELS/rgb_015.png --reference-source "human annotation (who, when)"
  python run_fruit3dgspp.py object-extract --config configs/fruit3dgspp/object_extraction.yaml --dataset D \
      --geometry M --out R --semantic-id sem_<id>
  python run_fruit3dgspp.py propose-regions --config configs/fruit3dgspp/mcm.yaml --dataset D --out R \
      --semantic-id latest --resume
  python run_fruit3dgspp.py object-extract --config configs/fruit3dgspp/mcm.yaml --dataset D --geometry M \
      --out R --semantic-id latest --region-id latest [--backend joint]
  python run_fruit3dgspp.py object-extract --config configs/fruit3dgspp/region_growth.yaml --dataset D \
      --geometry M --out R --semantic-id latest --seed-object-id latest [--set region_growth.mode=local]
  python run_fruit3dgspp.py evaluate-3d --out R --object-id latest [--reference-3d GT3D]
  python run_fruit3dgspp.py debug-field --config configs/fruit3dgspp/multiscale_affinity.yaml --dataset D \
      --geometry M --out R --semantic-id latest --object-id latest --debug-scales 1,4 --debug-views 3
"""

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)

COMMANDS = ["inspect", "extract", "encode-text", "lift", "observe", "build-graph", "mine-pairs", "train-field",
            "partition", "optimize-features", "compress", "query", "instances",
            "visualize", "evaluate", "run", "encode-classes", "semantic-debug", "encode-image-prompt",
            "semantic-fit", "object-extract", "evaluate-3d", "propose-regions", "debug-field", "region-fruit",
            "train-instance-field"]
NEEDS = {"inspect": ("dataset", "geometry"), "extract": ("dataset",), "encode-text": ("prompt",),
         "lift": ("dataset", "geometry"), "observe": ("dataset", "geometry"), "build-graph": ("dataset", "geometry"),
         "mine-pairs": (), "train-field": (), "partition": (), "optimize-features": ("dataset", "geometry"),
         "compress": (),
         "query": ("dataset", "geometry"),          # + text labels or --image-prompt (checked in main)
         "instances": ("dataset", "geometry", "query_id"), "visualize": ("dataset", "geometry"),
         "evaluate": ("dataset", "geometry", "query_id", "ground_truth"),
         "run": ("dataset", "geometry"),
         "encode-classes": (), "semantic-debug": ("dataset", "geometry"),
         "encode-image-prompt": ("prompt_image", "prompt_mask"),
         "semantic-fit": ("dataset", "geometry", "mode"), "object-extract": ("dataset", "geometry", "semantic_id"),
         "evaluate-3d": ("object_id",), "propose-regions": ("dataset", "semantic_id"),
         "debug-field": ("dataset", "geometry"),
         "region-fruit": ("dataset", "geometry", "semantic_id", "region_id"),
         "train-instance-field": ("dataset", "geometry", "semantic_id", "region_id")}
# semantic-debug --field-id: which lifted field of the text-aligned space is debugged
LIFTED_VARIANTS = ("direct", "optimized", "distilled")


def parse_args(argv=None):
    """Parse the stage command line (command, config, overrides, inputs and outputs)."""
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
    p.add_argument("--class-set", default="semantic_debugger", choices=("semantic_debugger", "semantic_field"),
                   help="encode-classes: prompt families to encode")
    p.add_argument("--fruit-type", help="semantic-fit / encode-classes: species, or several comma-separated for "
                   "a multi-species scene, e.g. lemon,apricot,peach (sets semantic_field.fruit_type)")
    p.add_argument("--mode", choices=("zero-shot", "one-shot"), help="semantic-fit: zero-shot text field, or one "
                   "labelled reference (registered view: prototypes + head + rendered loss; other image: prototypes "
                   "+ token head only)")
    p.add_argument("--reference-image", help="semantic-fit one-shot: the labelled image")
    p.add_argument("--reference-label",
                   help="semantic-fit one-shot: its label image (semantic_field.reference.class_map)")
    p.add_argument("--reference-source", help="semantic-fit one-shot: who / what produced the labels (recorded)")
    p.add_argument("--reference-verified", action="store_true", help="semantic-fit: the labels are checked human "
                   "annotations (default: unverified)")
    p.add_argument("--semantic-id", help="semantic-fit: id to assign; object-extract / propose-regions: the semantic "
                   "field to use (id or `latest`); evaluate-3d: restricts --object-id latest to this field")
    p.add_argument("--region-id", help="object-extract (backend mcm / contrastive / contrastive_mv): propose-regions "
                   "cache to use (id or `latest`, sets mcm.region_id)")
    p.add_argument("--seed-object-id", help="object-extract (backend mcm_grow): the finished mcm extraction whose "
                   "objects are grown (id or `latest`, sets region_growth.seed_object_id)")
    p.add_argument("--backend", help="object-extract: segmentation backend (sets object_segmentation.backend: "
                   "legacy_cc | boundary_cc | graph_cut | joint | mcm | mcm_grow | contrastive | contrastive_mv); "
                   "evaluate-3d: "
                   "restricts --object-id latest")
    p.add_argument("--object-id", help="object-extract: id to assign; evaluate-3d: the extraction (id or `latest`)")
    p.add_argument("--reference-3d", help="evaluate-3d: independent 3D reference folder (evaluation.load_gt layout)")
    p.add_argument("--debug-scales", help="debug-field: comma-separated feature scales, e.g. 1,4 (default "
                   "debug.scales, else every extracted scale with a lifted field)")
    p.add_argument("--debug-views", help="debug-field: number of evenly spaced feature views (default "
                   "debug.view_count), `all`, or comma-separated image names")
    p.add_argument("--debug-dir", help="debug-field: parent folder of the debug output (default <out>/debug)")
    p.add_argument("--compare-object-id", help="debug-field: a second extraction (id) shown side by side with "
                   "--object-id in the contrastive layer (e.g. the baseline)")
    p.add_argument("--views", type=int, default=4, help="cameras rendered by visualize")
    p.add_argument("--partition", help="visualize: also draw <out>/partitions/<name> (e.g. direct or a field id)")
    p.add_argument("--device", help="override features.device and execution.device")
    p.add_argument("--seed", type=int, help="override execution.seed")
    p.add_argument("--resume", action="store_true",
                   help="skip work already done: cached extraction / lifting / region-proposal views; a semantic "
                        "field or object extraction finished with the same input digest is reused")
    p.add_argument("--debug", action="store_true",
                   help="write the stages' visual debug outputs (mcm/views panels, objects views/*.png, "
                        "graph/roi_edges.ply, growth debug PLYs; execution.debug, never part of an artifact id)")
    p.add_argument("--result-json", help="also write the stage's result summary (status, ids) to this JSON file")
    p.add_argument("--dry-run", action="store_true", help="validate configuration, paths and estimate sizes only")
    return p.parse_args(argv)


def semantic_fit_overrides(args, overrides):
    """Config overrides of semantic-fit --mode, prepended / appended BEFORE the config is loaded and validated.

    zero-shot: no reference, no head. one-shot: the reference paths / source / verified flag, and a
    registered-view reference unless semantic_field.reference.mode is set explicitly (e.g.
    external_prototypes); the stage checks the image bytes against the registered views.
    """
    overrides = list(overrides)
    user_mode = any(o.startswith("semantic_field.reference.mode=") for o in overrides)
    if args.mode == "zero-shot":
        if user_mode:
            raise SystemExit("semantic-fit --mode zero-shot uses no reference: drop semantic_field.reference.mode")
        return overrides + ["semantic_field.reference.mode=none", "semantic_field.head.mode=none"]
    if args.mode == "one-shot":
        if not (args.reference_image and args.reference_label and args.reference_source):
            raise SystemExit("semantic-fit --mode one-shot needs --reference-image, --reference-label and "
                             "--reference-source")
        head = [] if user_mode else ["semantic_field.reference.mode=registered_view"]
        return head + overrides + [
            "semantic_field.reference.image_path={}".format(json.dumps(args.reference_image)),
            "semantic_field.reference.label_path={}".format(json.dumps(args.reference_label)),
            "semantic_field.reference.source={}".format(json.dumps(args.reference_source)),
            "semantic_field.reference.verified={}".format("true" if args.reference_verified else "false")]
    return overrides


def resolve_ids(args):
    """Resolve `latest` artifact ids in place (fruit3dgspp.run_ids) and map --backend / --region-id to overrides.

    Only flags that name an EXISTING artifact accept `latest`; ids to assign (semantic-fit --semantic-id,
    object-extract --object-id) do not. Returns the config overrides to append (applied after --set).
    """
    from fruit3dgspp import run_ids
    cmd, extra = args.command, []
    if args.region_id and cmd not in ("object-extract", "region-fruit", "train-instance-field"):
        raise SystemExit("--region-id is an object-extract / region-fruit / train-instance-field option")
    if args.backend and cmd not in ("object-extract", "evaluate-3d"):
        raise SystemExit("--backend is an object-extract / evaluate-3d option")
    if run_ids.LATEST in (args.semantic_id if cmd == "semantic-fit" else None,
                         args.object_id if cmd == "object-extract" else None):
        raise SystemExit("{}: `latest` names an existing artifact, not an id to assign".format(cmd))
    try:
        if args.semantic_id and cmd in ("propose-regions", "object-extract", "evaluate-3d", "debug-field",
                                        "region-fruit", "train-instance-field"):
            args.semantic_id = run_ids.resolve(args.out, "semantics", args.semantic_id, flag="--semantic-id")
        if args.region_id:
            args.region_id = run_ids.resolve(args.out, "regions", args.region_id, semantic_id=args.semantic_id,
                                             flag="--region-id")
            extra.append("mcm.region_id={}".format(args.region_id))
        if args.seed_object_id:
            args.seed_object_id = run_ids.resolve(args.out, "objects", args.seed_object_id,
                                                  semantic_id=args.semantic_id, backend="mcm", flag="--seed-object-id")
            extra.append("region_growth.seed_object_id={}".format(args.seed_object_id))
        if args.object_id and cmd in ("evaluate-3d", "debug-field"):
            args.object_id = run_ids.resolve(args.out, "objects", args.object_id, semantic_id=args.semantic_id,
                                             backend=args.backend, flag="--object-id")
    except ValueError as e:
        raise SystemExit(str(e))
    if args.backend and cmd == "object-extract":
        extra.append("object_segmentation.backend={}".format(args.backend))
    return extra


def main(argv=None):
    """Load the config with overrides, run the requested stage and return its exit code."""
    args = parse_args(argv)
    from fruit3dgspp.config import load_config
    overrides = [o for group in args.set for o in group]   # --set may be given several times
    if args.device:
        overrides += ["features.device={}".format(args.device), "execution.device={}".format(args.device)]
    if args.seed is not None:
        overrides.append("execution.seed={}".format(args.seed))
    if args.debug:
        overrides.append("execution.debug=true")
    if args.command == "semantic-debug" and args.field_id:
        if args.field_id not in LIFTED_VARIANTS:
            raise SystemExit("semantic-debug --field-id must be one of {}: the debugger scores text cosines, and only "
                             "the lifted fields share dino.txt's text space (contrastive fields do not)".format(
                                 ", ".join(LIFTED_VARIANTS)))
        overrides.append("query.field_variant={}".format(args.field_id))
    if args.fruit_type:
        overrides.append("semantic_field.fruit_type={}".format(args.fruit_type))
    if args.command == "semantic-fit":
        overrides = semantic_fit_overrides(args, overrides)
    overrides += resolve_ids(args)
    cfg = load_config(args.config, overrides)
    if args.region_id and args.command == "object-extract" and \
            cfg["object_segmentation"]["backend"] not in ("mcm", "contrastive", "contrastive_mv"):
        raise SystemExit("--region-id is used only by object-extract with backend mcm / contrastive / contrastive_mv "
                         "(config backend: {})".format(
            cfg["object_segmentation"]["backend"]))
    if args.seed_object_id and cfg["object_segmentation"]["backend"] != "mcm_grow":
        raise SystemExit("--seed-object-id is used only by object-extract with backend mcm_grow (config backend: "
                         "{})".format(cfg["object_segmentation"]["backend"]))

    missing = [n for n in NEEDS[args.command] if not getattr(args, n)]
    if missing:
        raise SystemExit("{} needs --{}".format(args.command, ", --".join(m.replace("_", "-") for m in missing)))
    if args.command in ("query", "run"):
        if args.image_prompt and (args.prompt or args.negative_prompts):
            raise SystemExit("{}: give --image-prompt or --prompt/--negative-prompts, not both".format(args.command))
        if not args.image_prompt and not (args.prompt and args.negative_prompts):
            raise SystemExit("{} needs --prompt and --negative-prompts, or --image-prompt".format(args.command))
    for n in ("dataset", "geometry", "ground_truth", "reference_3d"):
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
        res = P.stage_encode_classes(args.out, cfg, args.class_set)
    elif args.command == "semantic-fit":
        from fruit3dgspp.object_extraction import stage_semantic_fit
        res = stage_semantic_fit(args.dataset, args.geometry, args.out, cfg, args.semantic_id, resume=args.resume)
    elif args.command == "object-extract":
        from fruit3dgspp.object_extraction import stage_object_extract
        res = stage_object_extract(args.dataset, args.geometry, args.out, cfg, args.semantic_id, args.object_id,
                                   resume=args.resume)
    elif args.command == "propose-regions":
        from fruit3dgspp.features.mcm_regions import stage_propose_regions
        res = stage_propose_regions(args.dataset, args.out, cfg, args.semantic_id, args.images, resume=args.resume)
    elif args.command == "region-fruit":
        from fruit3dgspp.region_semantics import stage_region_fruit
        res = stage_region_fruit(args.dataset, args.geometry, args.out, cfg, args.semantic_id, args.region_id,
                                 resume=args.resume)
    elif args.command == "train-instance-field":
        from fruit3dgspp.instance_field import stage_train_instance_field
        res = stage_train_instance_field(args.dataset, args.geometry, args.out, cfg, args.semantic_id,
                                         resume=args.resume)
    elif args.command == "evaluate-3d":
        from fruit3dgspp.object_extraction import stage_evaluate_3d
        res = stage_evaluate_3d(args.out, cfg, args.object_id, args.reference_3d)
    elif args.command == "semantic-debug":
        from fruit3dgspp.semantic_debugger import stage_semantic_debug
        res = stage_semantic_debug(args.dataset, args.geometry, args.out, cfg, args.debug_out)
    elif args.command == "debug-field":
        from fruit3dgspp.debug_field import stage_debug_field
        try:
            scales = [int(x) for x in args.debug_scales.split(",")] if args.debug_scales else None
        except ValueError:
            raise SystemExit("--debug-scales must be comma-separated integers, e.g. 1,4")
        res = stage_debug_field(args.dataset, args.geometry, args.out, cfg, args.semantic_id, args.object_id,
                                args.debug_dir, args.debug_views, scales, command=" ".join(sys.argv),
                                compare_object_id=args.compare_object_id)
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
    if args.result_json:                         # machine-readable result (ids) for train_fruit3dgspp.py
        with open(args.result_json, "w") as fh:
            json.dump(summary, fh, indent=2, default=str)
    return 0 if res["status"] == "DONE" else 1


if __name__ == "__main__":
    sys.exit(main())
