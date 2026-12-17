"""Plan (default) or execute Fruit3DGS++ matched-geometry ablation arms.

Reads configs/fruit3dgspp/ablations.yaml. Every arm becomes a sequence of
`run_fruit3dgspp.py` commands with `--set` overrides on the same frozen
checkpoint and cameras:

  downstream  query + instances (+ visualize) on the base run <out>, with the
              query id "<base id>__<arm>" so arms never overwrite each other;
  lift        <out>/ablations/<arm>: features/ and text/ symlinked from <out>,
              then lift + query + instances there;
  extract     <out>/ablations/<arm>: own extraction (modern env), text/ linked,
              then lift + query + instances.

Without --execute it only PRINTS the shell commands (nothing runs, nothing is
created). With --execute it runs them in order and stops at the first failing
command of an arm (the other arms continue); a summary with each arm's status
is written to <out>/ablations/summary.json.

  python tools/run_ablations.py --dataset D --geometry M --out R \
      --prompt lemon --negative-prompts leaf branch stem background \
      [--arms C_direct_query_spatial F_fragments_growth] [--set instances.hybrid_labels=L.npy] \
      [--python-legacy PY_GS --python-modern PY_DINO] [--execute]
"""

import argparse
import os
import shlex
import subprocess
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)

CLI = os.path.join(ROOT, "run_fruit3dgspp.py")
SCOPES = ("downstream", "lift", "extract")


def load_arms(path):
    """Arms of an ablations YAML, validated: {name: {scope, set, requires, needs}}."""
    with open(path) as f:
        arms = (yaml.safe_load(f) or {}).get("arms") or {}
    for name, a in arms.items():
        unknown = set(a) - {"scope", "set", "requires", "needs"}
        if unknown or a.get("scope") not in SCOPES:
            raise ValueError("arm {}: scope must be one of {}, unknown keys {}".format(name, SCOPES, sorted(unknown)))
        a.setdefault("set", [])
        a.setdefault("requires", [])
        a.setdefault("needs", [])
    return arms


def arm_overrides(arm, user_sets):
    """The arm's overrides followed by the user's; raises if a needed key is missing.

    User overrides come last so they can supply `needs` keys (they also
    override arm keys, which the summary records).
    """
    given = {s.split("=", 1)[0] for s in user_sets}
    missing = [k for k in arm["needs"] if k not in given]
    if missing:
        raise ValueError("needs --set {}=...".format("=... --set ".join(missing)))
    return list(arm["set"]) + list(user_sets)


def plan_arm(name, arm, args, base_qid):
    """Shell-free command plan of one arm: list of (kind, payload).

    kind "link": payload (src, dst) symlink; "cmd": payload argv list.
    """
    from fruit3dgspp.config import load_config
    sets = arm_overrides(arm, args.set)
    load_config(args.config, sets)              # fail early on an invalid combination
    out = args.out if arm["scope"] == "downstream" else os.path.join(args.out, "ablations", name)
    qid = "{}__{}".format(base_qid, name)
    common = ["--config", args.config, "--dataset", args.dataset, "--out", out]
    setflag = ["--set"] + sets if sets else []
    legacy = [args.python_legacy, CLI]
    steps = []
    if arm["scope"] in ("lift", "extract"):
        links = ("text",) if arm["scope"] == "extract" else ("features", "text")
        steps += [("link", (os.path.abspath(os.path.join(args.out, d)), os.path.join(out, d))) for d in links]
    if arm["scope"] == "extract":
        steps.append(("cmd", [args.python_modern, CLI, "extract"] + common + setflag))
    if arm["scope"] in ("lift", "extract"):
        steps.append(("cmd", legacy + ["lift", "--geometry", args.geometry] + common + setflag))
    for req in arm["requires"]:
        parts = req.split()
        geo = ["--geometry", args.geometry] if parts[0] == "optimize-features" else []
        steps.append(("cmd", legacy + parts[:1] + geo + common + setflag + parts[1:]))
    q = ["--prompt"] + args.prompt + ["--negative-prompts"] + args.negative_prompts + ["--query-id", qid]
    steps.append(("cmd", legacy + ["query", "--geometry", args.geometry] + common + setflag + q))
    steps.append(("cmd", legacy + ["instances", "--geometry", args.geometry, "--query-id", qid] + common + setflag))
    if args.views:
        steps.append(("cmd", legacy + ["visualize", "--geometry", args.geometry, "--query-id", qid,
                                       "--views", str(args.views)] + common + setflag))
    return {"run_dir": out, "query_id": qid, "overrides": sets, "steps": steps}


def shell_lines(plan):
    """Printable shell lines of a plan (env var PYTHONPATH as the legacy env needs it)."""
    lines = []
    for kind, payload in plan["steps"]:
        if kind == "link":
            src, dst = payload
            lines.append("mkdir -p {} && ln -sfn {} {}".format(shlex.quote(os.path.dirname(dst)),
                                                               shlex.quote(src), shlex.quote(dst)))
        else:
            lines.append("PYTHONPATH=.:submodules/diff-gaussian-rasterization " +
                         " ".join(shlex.quote(a) for a in payload))
    return lines


def execute(plan):
    """Run a plan; returns (status, failed_step or None)."""
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([ROOT, os.path.join(ROOT, "submodules",
                                                                          "diff-gaussian-rasterization")]))
    for kind, payload in plan["steps"]:
        if kind == "link":
            src, dst = payload
            if not os.path.isdir(src):
                return "FAILED", "missing {}".format(src)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if os.path.islink(dst):
                os.remove(dst)
            os.symlink(src, dst)
            continue
        print("[ablations] $ " + " ".join(shlex.quote(a) for a in payload), flush=True)
        if subprocess.call(payload, cwd=ROOT, env=env) != 0:
            return "FAILED", " ".join(payload[2:4])
    return "DONE", None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ablations", default=os.path.join(ROOT, "configs", "fruit3dgspp", "ablations.yaml"))
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "fruit3dgspp", "default.yaml"))
    ap.add_argument("--arms", nargs="*", help="subset of arm names (default: all)")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--geometry", required=True)
    ap.add_argument("--out", required=True, help="base run folder (features, text and the direct lift)")
    ap.add_argument("--prompt", nargs="+", required=True)
    ap.add_argument("--negative-prompts", nargs="+", required=True)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="overrides added to every arm")
    ap.add_argument("--views", type=int, default=4, help="visualize this many cameras per arm (0 = skip)")
    ap.add_argument("--python-legacy", default=sys.executable)
    ap.add_argument("--python-modern", default=sys.executable)
    ap.add_argument("--execute", action="store_true", help="run the commands (default: print them only)")
    args = ap.parse_args()

    from fruit3dgspp.pipeline import default_query_id
    arms = load_arms(args.ablations)
    names = args.arms or list(arms)
    unknown = [n for n in names if n not in arms]
    if unknown:
        raise SystemExit("unknown arms {}; available: {}".format(unknown, list(arms)))
    base_qid = default_query_id(args.prompt, args.negative_prompts)
    summary = {}
    for name in names:
        try:
            plan = plan_arm(name, arms[name], args, base_qid)
        except ValueError as e:
            print("# {}: NOT RUN ({})".format(name, e))
            summary[name] = {"status": "NOT_RUN", "reason": str(e)}
            continue
        if not args.execute:
            print("# {} ({})".format(name, arms[name]["scope"]))
            print("\n".join(shell_lines(plan)))
            continue
        status, failed = execute(plan)
        summary[name] = {"status": status, "failed_step": failed, "run_dir": plan["run_dir"],
                         "query_id": plan["query_id"], "overrides": plan["overrides"]}
    if args.execute:
        from fruit3dgspp.io import write_json
        os.makedirs(os.path.join(args.out, "ablations"), exist_ok=True)
        write_json(os.path.join(args.out, "ablations", "summary.json"), summary)
        print(yaml.safe_dump(summary, sort_keys=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
