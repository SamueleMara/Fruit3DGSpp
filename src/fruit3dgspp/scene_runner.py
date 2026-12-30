"""Whole Fruit3DGS++ pipeline on ONE scene, step by step, each step in its own process and conda environment.

Used by train_fruit3dgspp.py (repository root). Steps, in order:

  geometry   clean RGB 3DGS (tools/train_clean_rgb.py)        gaussian_splatting env; skipped when trained
  extract    frozen DINOv3 tokens (--resume)                   loopmap env
  encode     dino.txt class prompts of the fruit species        loopmap env
  lift       per-Gaussian features (--resume)                   gaussian_splatting env
  semantic   four-class semantic field (--resume)               gaussian_splatting env; zero-shot, or with
             --reference-* the detectors of one labelled registered view (detection.fruit_source reference)
  proposals  SAM proposals of the feature views (--resume)     grounded-sam2 env
  regionfruit  fruit evidence from self-trained SAM-region decisions (region-fruit, --resume): a NEW semantic
             field that mcm and grow then use                   gaussian_splatting env
  mcm        MCM objects (--resume)                            gaussian_splatting env
  grow       competitive region growing of the MCM cores       gaussian_splatting env

Every stage is the run_fruit3dgspp.py command of the same name; its ids are read from the stage's own result
file (--result-json), never guessed. Every step is resumable: rerunning the same command reuses what is
finished (same input digest) and continues where it stopped (the MCM view stage included). A process per step
frees all memory between steps, and a failing step stops the scene with its name, exit code and log.
"""

import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MV_CONFIG = os.path.join(ROOT, "configs", "fruit3dgspp", "contrastive_mv.yaml")   # step instances_mv
STEPS = ("geometry", "extract", "encode", "lift", "semantic", "proposals", "regionfruit", "mcm", "grow", "instances",
         "instance_field", "instances_mv")
# steps run when --steps is not given: fruit instances from the contrastive backend (MCM / growing / region-fruit
# stay selectable; on tree01 and multifruit2 dev views the contrastive instances agree better with the reference)
DEFAULT_STEPS = ("geometry", "extract", "encode", "lift", "semantic", "proposals", "instances")
# conda environment of each step (the encoders need the modern env, SAM its own, the rasterizer the legacy one)
STEP_ENV = {"geometry": "gs", "extract": "dino", "encode": "dino", "lift": "gs", "semantic": "gs",
            "proposals": "sam", "regionfruit": "gs", "mcm": "gs", "grow": "gs", "instances": "gs",
            "instance_field": "gs", "instances_mv": "gs"}
DEFAULT_PYTHON = {"gs": "~/miniconda3/envs/gaussian_splatting/bin/python",
                  "dino": "~/miniconda3/envs/loopmap/bin/python",
                  "sam": "~/miniconda3/envs/grounded-sam2/bin/python"}


def trained_geometry(geometry, iterations):
    """Path of the trained checkpoint PLY of `iterations`, or None when not trained yet."""
    p = os.path.join(geometry, "point_cloud", "iteration_{}".format(iterations), "point_cloud.ply")
    return p if os.path.isfile(p) else None


def step_command(step, o, ids, result_json):
    """argv (without the interpreter) of one step.

    Args: step (STEPS); o: options (train_fruit3dgspp.parse_args namespace); ids: semantic_id / region_id /
    object_id produced by the earlier steps; result_json: where the stage writes its result summary.
    """
    if step == "geometry":
        cmd = [os.path.join(ROOT, "tools", "train_clean_rgb.py"), "-s", o.dataset, "-m", o.geometry,
               "--iterations", str(o.iterations), "--disable_viewer"]
        return cmd + (["--data_device", "cpu"] if o.images_on_cpu else [])
    run = [os.path.join(ROOT, "run_fruit3dgspp.py")]
    base = ["--out", o.out, "--result-json", result_json]
    sets = ["--set"] + list(o.set) if o.set else []
    dbg = ["--debug"] if o.debug else []
    cfg = ["--config", o.config]
    if step == "extract":
        return run + ["extract"] + cfg + base + ["--dataset", o.dataset, "--resume"] + sets
    if step == "encode":
        return run + ["encode-classes"] + cfg + base + ["--class-set", "semantic_field",
                                                       "--fruit-type", o.fruit_type] + sets
    if step == "lift":
        return run + ["lift"] + cfg + base + ["--dataset", o.dataset, "--geometry", o.geometry, "--resume"] + sets
    if step == "semantic":
        mode = ["--mode", "zero-shot"]
        ref_sets = []
        if getattr(o, "reference_label", None):    # one labelled registered view (detection.fruit_source reference)
            mode = ["--mode", "one-shot", "--reference-image", o.reference_image, "--reference-label",
                    o.reference_label, "--reference-source", o.reference_source]
            if o.reference_format == "binary_mask":
                ref_sets = ["semantic_field.reference.label_format=binary_target",
                            'semantic_field.reference.class_map=[{value: 255, class: target_fruit}, '
                            '{value: 0, class: non_target}]']
        sets = ["--set"] + list(o.set) + ref_sets if (o.set or ref_sets) else []
        return run + ["semantic-fit"] + cfg + base + ["--dataset", o.dataset, "--geometry", o.geometry] + mode + [
            "--fruit-type", o.fruit_type, "--resume"] + dbg + sets
    if step == "proposals":
        return run + ["propose-regions"] + cfg + base + ["--dataset", o.dataset, "--semantic-id", ids["semantic_id"],
                                                        "--resume"] + sets
    if step == "regionfruit":
        return run + ["region-fruit"] + cfg + base + ["--dataset", o.dataset, "--geometry", o.geometry,
                                                     "--semantic-id", ids["semantic_id"], "--region-id",
                                                     ids["region_id"], "--resume"] + sets
    if step == "mcm":
        return run + ["object-extract"] + cfg + base + ["--dataset", o.dataset, "--geometry", o.geometry,
                                                       "--backend", "mcm", "--semantic-id", ids["semantic_id"],
                                                       "--region-id", ids["region_id"], "--resume"] + dbg + sets
    if step == "instances":
        return run + ["object-extract"] + cfg + base + ["--dataset", o.dataset, "--geometry", o.geometry,
                                                       "--backend", "contrastive", "--semantic-id", ids["semantic_id"],
                                                       "--region-id", ids["region_id"], "--resume"] + dbg + sets
    if step == "instance_field":
        # opt-in: the multi-view instance embedding as its own artifact (train-instance-field); the instances
        # step's embedding, when there is one, shapes the anchors of the contact options
        src = ["--set", "contrastive_mv.embedding_source=" + ids["object_id"]] if ids.get("object_id") else []
        return run + ["train-instance-field", "--config", MV_CONFIG] + base + [
            "--dataset", o.dataset, "--geometry", o.geometry, "--semantic-id", ids["semantic_id"], "--region-id",
            ids["region_id"], "--resume"] + src + sets
    if step == "instances_mv":
        # opt-in backend contrastive_mv on the embedding of instance_field when it ran, else the one the
        # instances step saved (spec: clustering-only arm E4)
        mv = ["--set", "contrastive_mv.embedding_source=" + (ids.get("emb_id") or ids["object_id"])]
        return run + ["object-extract", "--config", MV_CONFIG] + base + [
            "--dataset", o.dataset, "--geometry", o.geometry, "--backend", "contrastive_mv", "--semantic-id",
            ids["semantic_id"], "--region-id", ids["region_id"], "--resume"] + dbg + mv + sets
    if step == "grow":
        return run + ["object-extract", "--config", o.grow_config] + base + [
            "--dataset", o.dataset, "--geometry", o.geometry, "--semantic-id", ids["semantic_id"],
            "--seed-object-id", ids["object_id"], "--resume"] + dbg + sets
    raise ValueError("unknown step {}".format(step))


def _tee(proc, fh):
    """Copy a child's merged stdout / stderr to the terminal and the log, byte for byte (tqdm bars kept)."""
    out = getattr(sys.stdout, "buffer", None)
    while True:
        chunk = os.read(proc.stdout.fileno(), 65536)
        if not chunk:
            break
        if out is not None:
            out.write(chunk)
            out.flush()
        fh.write(chunk)
        fh.flush()
    return proc.wait()


def _child_env():
    """Environment of every step: repository + src + rasterizer on PYTHONPATH, one OpenMP thread (the
    Open3D / torch OpenMP runtimes clash with more)."""
    env = dict(os.environ)
    paths = [ROOT, os.path.join(ROOT, "src"), os.path.join(ROOT, "submodules", "diff-gaussian-rasterization")]
    env["PYTHONPATH"] = os.pathsep.join(paths + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    env["OMP_NUM_THREADS"] = "1"
    return env


def run_scene(o, log_path):
    """Run the selected steps of one scene -> summary dict (status DONE / FAILED, per-step records, ids).

    o: options (see train_fruit3dgspp.py); the summary is also written next to the log as <log>.json.
    """
    steps = [s for s in STEPS if s in o.steps]
    ids = {"semantic_id": o.semantic_id, "region_id": None, "object_id": None, "emb_id": None}
    if o.semantic_id:                              # an existing field: nothing before it is recomputed
        steps = [s for s in steps if s not in ("encode", "semantic")]
    py = {k: os.path.expanduser(v) for k, v in (("gs", o.python_gs), ("dino", o.python_dino), ("sam", o.python_sam))}
    summary = {"scene": o.scene, "dataset": o.dataset, "geometry": o.geometry, "out": o.out,
               "fruit_type": o.fruit_type, "config": o.config, "grow_config": o.grow_config, "set": list(o.set),
               "debug": bool(o.debug), "log": log_path, "steps": [], "status": "RUNNING",
               "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    rdir = os.path.join(os.path.dirname(log_path), "step_results")
    os.makedirs(rdir, exist_ok=True)
    with open(log_path, "ab") as fh:
        def say(msg):
            """Print a time-stamped runner line and append it to the scene log."""
            line = "[train {}] {} {}\n".format(o.scene, time.strftime("%H:%M:%S"), msg)
            sys.stdout.write(line)
            sys.stdout.flush()
            fh.write(line.encode())
            fh.flush()
        say("steps {} | out {} | log {}".format(", ".join(steps), o.out, log_path))
        for step in steps:
            rec = {"step": step, "env": STEP_ENV[step]}
            if step == "geometry" and trained_geometry(o.geometry, o.iterations):
                rec.update(status="SKIPPED", reason="trained: " + trained_geometry(o.geometry, o.iterations))
                say("geometry: already trained ({})".format(rec["reason"]))
                summary["steps"].append(rec)
                continue
            need = {"proposals": ["semantic_id"], "regionfruit": ["semantic_id", "region_id"],
                    "mcm": ["semantic_id", "region_id"], "instances": ["semantic_id", "region_id"],
                    "instance_field": ["semantic_id", "region_id"],
                    "instances_mv": ["semantic_id", "region_id"],
                    "grow": ["semantic_id", "object_id"]}.get(step, [])
            missing = [k for k in need if not ids.get(k)]
            if step == "instances_mv" and not (ids.get("emb_id") or ids.get("object_id")):
                missing.append("emb_id or object_id (step instance_field or instances)")
            if missing:
                rec.update(status="FAILED", reason="needs {} (run the earlier steps or pass --semantic-id)".format(
                    ", ".join(missing)))
                say("{}: FAILED: {}".format(step, rec["reason"]))
                summary["steps"].append(rec)
                break
            result = os.path.join(rdir, "{}_{}.json".format(o.scene, step))
            if os.path.exists(result):
                os.remove(result)
            cmd = [py[STEP_ENV[step]]] + step_command(step, o, ids, result)
            rec["command"] = cmd
            say("{} ({} env): {}".format(step, STEP_ENV[step], " ".join(_quote(c) for c in cmd)))
            if o.dry_run:
                rec["status"] = "DRY_RUN"
                summary["steps"].append(rec)
                ids.update({k: ids[k] or "<{} from {}>".format(k, step) for k in ids
                            if (k, step) in (("semantic_id", "semantic"), ("region_id", "proposals"),
                                             ("object_id", "mcm"), ("object_id", "instances"),
                                             ("emb_id", "instance_field"))})
                if step == "regionfruit":
                    ids["semantic_id"] = "<semantic_id from regionfruit>"
                continue
            t0 = time.time()
            proc = subprocess.Popen(cmd, cwd=ROOT, env=_child_env(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            code = _tee(proc, fh)
            res = None
            if os.path.isfile(result):
                with open(result) as f:
                    res = json.load(f)
            status = (res or {}).get("status", "DONE" if (code == 0 and step == "geometry") else "FAILED")
            rec.update(status=status if code == 0 else "FAILED", exit_code=code, seconds=round(time.time() - t0, 1),
                       result={k: v for k, v in (res or {}).items() if k in (
                           "semantic_id", "region_id", "object_id", "emb_id", "output_dir", "reused", "reason",
                           "status",
                           "predicted_unique_objects")})
            summary["steps"].append(rec)
            if rec["status"] != "DONE":
                say(("{}: FAILED (exit code {}, status {}{}): the stage's own log is in {}/logs; "
                     "this run's log {}").format(
                    step, code, status, ", " + str(res.get("reason")) if res and res.get("reason") else "", o.out,
                    log_path))
                break
            for k in ("semantic_id", "region_id", "object_id", "emb_id"):
                if res and res.get(k) and (k != "semantic_id" or step in ("semantic", "regionfruit")):
                    ids[k] = res[k]
            say("{}: DONE in {:.0f}s{}{}".format(step, rec["seconds"], " (reused)" if res and res.get("reused") else "",
                                                " | " + ", ".join("{} {}".format(k, v) for k, v in ids.items() if v)))
        failed = [r for r in summary["steps"] if r["status"] == "FAILED"]
        summary.update(status="FAILED" if failed else ("DRY_RUN" if o.dry_run else "DONE"), ids=ids,
                       finished=time.strftime("%Y-%m-%d %H:%M:%S"))
        say("scene {}: {}{}".format(o.scene, summary["status"], " at step " + failed[0]["step"] if failed else ""))
    with open(log_path + ".json", "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def _quote(s):
    """Shell-readable form of one argument (for the log line only)."""
    return "'{}'".format(s) if (" " in s or "[" in s) else s
