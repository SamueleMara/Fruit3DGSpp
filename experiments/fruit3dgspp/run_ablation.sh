#!/usr/bin/env bash
# Fruit3DGS++ contrastive-field ablation matrix E1-E10 (spec 12.2) on ONE frozen
# geometry / camera set. Thin launcher: every computation is a run_fruit3dgspp.py
# stage; this script only orders the stages, passes the per-arm overrides and
# records each arm's exit status in $OUT/ablations/status.tsv. Failed arms are
# recorded and the script continues (no arm is discarded).
#
# Usage (from the repository root):
#   D=... G=... OUT=... bash experiments/fruit3dgspp/run_ablation.sh [ARM ...]
# Without ARM arguments: the offline stages, then every arm in order.
# Arms: offline text E1 E2 E3 E4 E5 E6 E6U E7 E8 E8D E9 E10 P0 P1
#   text     encode-text only (for a run whose offline stages are done)
# Every arm that reaches instances also renders VIEWS cameras (visualize: raw relevance,
# refined foreground, instances + OBBs). REUSE_E7=1 makes E7 read $OUT/ablations/E7.field_id
# instead of training the default field again.
#   offline  extract (modern env) + lift + observe + build-graph + mine-pairs
#   E1  full-frame (global) direct lift, raw text margins, no diffusion, spatial connected components
#   E2  + multiscale fusion (global/local2/local4)          E3  + semantic graph diffusion
#   E4  E3 on the Stage D feature-only optimised field (optimize-features)
#   E5  E3 + joint visual/geometry clustering (raw DINO)
#   E6  E5 with e_i of a VIEW-contrastive head (training.lambda_instance=0)
#   E6U untrained-projector control (training.steps_per_phase=0)
#   E7  E5 with e_i of the VIEW + 3D LOCAL/FRAGMENT contrastive head
#   E8  signed partition with E7's e_i (no growth)          E8D same without e_i (direct DINO baseline)
#   E9  E8 + competitive completion                          E10 bootstrap: NOT_RUN (training.bootstrap_rounds only 0)
#   P0/P1 category-independent signed partition without / with E7's e_i (no text needed)
# Text-dependent arms (E1-E9) need the dino.txt weights (features.language_weights) and
# encode-text; without them the query stage reports BLOCKED and the arm is recorded as failed.
set -u

D=${D:?set D to the COLMAP dataset root}
G=${G:?set G to the frozen geometry checkpoint folder}
OUT=${OUT:?set OUT to the run folder}
CFG=${CFG:-configs/fruit3dgspp/contrastive_field.yaml}
PY_DINO=${PY_DINO:-$HOME/miniconda3/envs/loopmap/bin/python}
PY_GS=${PY_GS:-$HOME/miniconda3/envs/gaussian_splatting/bin/python}
PROMPT=${PROMPT:-lemon}
NEG=${NEG:-leaf branch stem background}
VIEWS=${VIEWS:-4}            # cameras rendered per arm by visualize
REUSE_E7=${REUSE_E7:-0}      # 1: E7 reuses $OUT/ablations/E7.field_id (an already trained default field)
QTAG=${QTAG:-}               # suffix of query ids / arm labels, keeps settings apart (e.g. _argmax)
read -r -a EXTRA <<< "${EXTRA_SET:-}"   # space-separated a.b=value overrides added to every query/instances/visualize
# space-separated a.b=value overrides added to EVERY stage, e.g. the held-out view rule
# GLOBAL_SET='views.holdout_every=4 views.holdout_offset=2' (feature stages never see those views)
read -r -a GLOBAL <<< "${GLOBAL_SET:-}"
export PYTHONPATH="$PWD:$PWD/submodules/diff-gaussian-rasterization${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p "$OUT/ablations"
STATUS="$OUT/ablations/status.tsv"
[ -f "$STATUS" ] || printf "arm\tstep\texit\tlog\n" > "$STATUS"

run() {  # run ARM STEP PYTHON ARGS... : one stage, logged, status recorded, never aborts the script
    local arm=$1 step=$2 py=$3; shift 3
    local log="$OUT/ablations/${arm}__${step}.log"
    echo "[$arm] $step"
    local g=(); [ ${#GLOBAL[@]} -gt 0 ] && g=(--set "${GLOBAL[@]}")
    "$py" run_fruit3dgspp.py "$@" --config "$CFG" "${g[@]}" > "$log" 2>&1
    local rc=$?
    printf "%s\t%s\t%s\t%s\n" "$arm" "$step" "$rc" "$log" >> "$STATUS"
    return $rc
}

field_id() {  # feature_field_id of the last train-field run (manifest.json)
    "$PY_GS" -c "import json,sys; print(json.load(open(sys.argv[1]))['stages']['train_field']['feature_field_id'])" \
        "$OUT/manifest.json"
}

semantic() {  # semantic ARM QID SET... : text query with per-arm overrides (+ EXTRA_SET, id + QTAG)
    local arm=$1$QTAG qid=$2$QTAG; shift 2
    set -- "$@" "${EXTRA[@]}"
    run "$arm" query "$PY_GS" query --dataset "$D" --geometry "$G" --out "$OUT" --prompt $PROMPT \
        --negative-prompts $NEG --query-id "$qid" --set "$@"
}

instances() {  # instances ARM QID FIELD SET... (+ EXTRA_SET, id + QTAG)
    local arm=$1$QTAG qid=$2$QTAG fid=$3; shift 3
    set -- "$@" "${EXTRA[@]}"
    local extra=(); [ -n "$fid" ] && extra=(--field-id "$fid")
    run "$arm" instances "$PY_GS" instances --dataset "$D" --geometry "$G" --out "$OUT" --query-id "$qid" \
        "${extra[@]}" --set "$@" &&
    run "$arm" visualize "$PY_GS" visualize --dataset "$D" --geometry "$G" --out "$OUT" --query-id "$qid" \
        --views "$VIEWS" --set "$@"
}

E1_SET=("features.scales=[1]" "semantic.diffusion=false" "instances.method=connected_components")
E3_SET=("semantic.diffusion=true" "instances.method=connected_components")
E5_SET=("semantic.diffusion=true" "instances.method=hdbscan_joint" "instances.joint_features=visual")
EMB_SET=("semantic.diffusion=true" "instances.method=hdbscan_joint" "instances.joint_features=embedding")
SIGNED=("semantic.diffusion=true" "instances.method=signed_fragment_merge")

arm() {
    case $1 in
    offline)
        run offline extract "$PY_DINO" extract --dataset "$D" --out "$OUT" --resume
        run offline encode-text "$PY_DINO" encode-text --out "$OUT" --prompt $PROMPT --negative-prompts $NEG
        run offline lift "$PY_GS" lift --dataset "$D" --geometry "$G" --out "$OUT" --resume
        run offline observe "$PY_GS" observe --dataset "$D" --geometry "$G" --out "$OUT"
        run offline build-graph "$PY_GS" build-graph --dataset "$D" --geometry "$G" --out "$OUT"
        run offline mine-pairs "$PY_GS" mine-pairs --out "$OUT" ;;
    text)   # text embeddings only (offline geometry/feature stages already done in $OUT)
        run text encode-text "$PY_DINO" encode-text --out "$OUT" --prompt $PROMPT --negative-prompts $NEG ;;
    E1) semantic E1 E1 "${E1_SET[@]}" && instances E1 E1 "" "${E1_SET[@]}" ;;
    E2) semantic E2 E2 "semantic.diffusion=false" && instances E2 E2 "" "semantic.diffusion=false" \
            "instances.method=connected_components" ;;
    E3) semantic E3 E3 "${E3_SET[@]}" && instances E3 E3 "" "${E3_SET[@]}" ;;
    E4) run E4 optimize-features "$PY_GS" optimize-features --dataset "$D" --geometry "$G" --out "$OUT" &&
        semantic E4 E4 "${E3_SET[@]}" "query.field_variant=optimized" &&
        instances E4 E4 "" "${E3_SET[@]}" "query.field_variant=optimized" ;;
    E5) semantic E5 E5 "${E5_SET[@]}" && instances E5 E5 "" "${E5_SET[@]}" ;;
    E6) run E6 train-field "$PY_GS" train-field --out "$OUT" --set "training.lambda_instance=0" &&
        { F=$(field_id); echo "$F" > "$OUT/ablations/E6.field_id"; } &&
        semantic E6 E6 "${EMB_SET[@]}" && instances E6 E6 "$F" "${EMB_SET[@]}" ;;
    E6U) run E6U train-field "$PY_GS" train-field --out "$OUT" --set "training.steps_per_phase=0" &&
        { F=$(field_id); echo "$F" > "$OUT/ablations/E6U.field_id"; } &&
        semantic E6U E6U "${EMB_SET[@]}" && instances E6U E6U "$F" "${EMB_SET[@]}" ;;
    E7) if [ "$REUSE_E7" = 1 ] && [ -s "$OUT/ablations/E7.field_id" ]; then F=$(cat "$OUT/ablations/E7.field_id")
        else run E7 train-field "$PY_GS" train-field --out "$OUT" &&
            { F=$(field_id); echo "$F" > "$OUT/ablations/E7.field_id"; }; fi &&
        semantic E7 E7 "${EMB_SET[@]}" && instances E7 E7 "$F" "${EMB_SET[@]}" ;;
    E8) F=$(cat "$OUT/ablations/E7.field_id") &&
        semantic E8 E8 "${SIGNED[@]}" && instances E8 E8 "$F" "${SIGNED[@]}" "signed.growth=false" ;;
    E8D) semantic E8D E8D "${SIGNED[@]}" && instances E8D E8D "" "${SIGNED[@]}" "signed.growth=false" ;;
    E9) F=$(cat "$OUT/ablations/E7.field_id") &&
        semantic E9 E9 "${SIGNED[@]}" && instances E9 E9 "$F" "${SIGNED[@]}" "signed.growth=true" ;;
    E10) printf "E10\tbootstrap\tNOT_RUN\ttraining.bootstrap_rounds supports only 0\n" >> "$STATUS" ;;
    P0) run P0 partition "$PY_GS" partition --out "$OUT" ;;
    P1) F=$(cat "$OUT/ablations/E7.field_id") && run P1 partition "$PY_GS" partition --out "$OUT" --field-id "$F" ;;
    *) echo "unknown arm $1" >&2; return 2 ;;
    esac
}

ARMS=("$@")
[ ${#ARMS[@]} -eq 0 ] && ARMS=(offline E1 E2 E3 E4 E5 E6 E6U E7 E8 E8D E9 E10 P0 P1)
for a in "${ARMS[@]}"; do
    arm "$a" || echo "[$a] FAILED (see $STATUS)"
done
echo "status: $STATUS"
