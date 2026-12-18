#!/usr/bin/env bash
# Fruit3DGS++ 3-class semantic debugger on ONE frozen geometry / camera set.
# Thin launcher: every computation is a run_fruit3dgspp.py stage; this script
# only orders them across the two environments and stops at the first failure.
#
# Usage (from the repository root):
#   D=<COLMAP dataset> G=<frozen checkpoint> OUT=<run folder> bash experiments/fruit3dgspp/run_semantic_debugger.sh
# Optional:
#   FIELD=direct|optimized|distilled   lifted field variant to debug (default direct)
#   REF=<evaluation-only reference>    optional diagnostic comparison (never used to tune)
#   GLOBAL_SET='a.b=v ...'             overrides for every stage (e.g. views.holdout_every=4 views.holdout_offset=2)
# Stages already done in OUT are reused (extract / lift --resume).
set -eu

D=${D:?set D to the COLMAP dataset root}
G=${G:?set G to the frozen geometry checkpoint folder}
OUT=${OUT:?set OUT to the run folder}
CFG=${CFG:-configs/fruit3dgspp/semantic_debugger.yaml}
PY_DINO=${PY_DINO:-$HOME/miniconda3/envs/loopmap/bin/python}
PY_GS=${PY_GS:-$HOME/miniconda3/envs/gaussian_splatting/bin/python}
FIELD=${FIELD:-direct}
REF=${REF:-}
read -r -a GLOBAL <<< "${GLOBAL_SET:-}"
export PYTHONPATH="$PWD:$PWD/submodules/diff-gaussian-rasterization${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$OUT/logs_semantic_debugger"

run() {  # run STEP PYTHON ARGS... : one stage, logged to $OUT/logs_semantic_debugger/STEP.log
    # stdout goes to the log only; stderr (progress bars, warnings, tracebacks) to the log AND the terminal
    local step=$1 py=$2; shift 2
    local log="$OUT/logs_semantic_debugger/$step.log"
    local g=(); [ ${#GLOBAL[@]} -gt 0 ] && g=(--set "${GLOBAL[@]}")
    echo "[semantic-debugger] $step"
    : > "$log"
    "$py" run_fruit3dgspp.py "$@" --config "$CFG" "${g[@]}" >> "$log" 2> >(tee -a "$log" >&2) \
        || { echo "[semantic-debugger] $step FAILED, see $log"; exit 1; }
}

run extract        "$PY_DINO" extract        --dataset "$D" --out "$OUT" --resume
run encode-classes "$PY_DINO" encode-classes --out "$OUT"
run lift           "$PY_GS"   lift           --dataset "$D" --geometry "$G" --out "$OUT" --resume
ref=(); [ -n "$REF" ] && ref=(--set "semantic_debugger.reference_dir=$REF")
run semantic-debug "$PY_GS"   semantic-debug --dataset "$D" --geometry "$G" --out "$OUT" --field-id "$FIELD" "${ref[@]}"
echo "[semantic-debugger] done: $OUT/semantic_debugger (summary/README.md)"
