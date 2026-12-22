#!/usr/bin/env bash
# Fruit3DGS++ multi-scale semantics / relation association / instance affinity arms (spec 12.1, E0-E7) on ONE
# frozen geometry + camera set, with the visual debugger. Thin launcher: every computation is a
# run_fruit3dgspp.py stage; this script orders the stages, passes the per-arm overrides, assigns concrete
# artifact ids (resumable: an arm whose record exists is skipped) and records each step's exit status in
# $OUT/multiscale_affinity/status.tsv. A failed step is recorded and the script continues with the next arm
# that does not depend on it.
#
# Usage (repository root):
#   D=<colmap dataset> G=<frozen geometry> OUT=<run folder> FRUIT=lemon REG=<reg_id|latest> \
#     [BASE_SEM=<sem id> BASE_OBJ=<obj id>] [DEBUG=1 DEBUG_VIEWS=3] \
#     bash experiments/fruit3dgspp/run_multiscale_affinity.sh [ARM ...]
# DEBUG=1: the stages write their visual debug outputs (--debug) and the E0 / debug arms run debug-field
# (DEBUG_VIEWS views, default 3). Without it no debug output is written and E0 / debug are skipped.
# Arms (default: all, in this order):
#   prep    extract scale 4 (loopmap env, --resume) + lift --resume + compress --dims 128 (gaussian_splatting env)
#   E0      debug-field of the baseline BASE_SEM / BASE_OBJ (DEBUG=1 only; skipped when BASE_SEM is unset)
#   E1eq    semantic-fit, scales 1+4, equal-weight fusion, no view evidence         -> sem_ms_e1eq_$FRUIT
#   E1      semantic-fit, scales 1+4, reliability fusion + per-view evidence       -> sem_ms_e1_$FRUIT
#   E3      mcm on E1: direct + rendered region classes (baseline association)      -> obj_mcm_e3_$FRUIT
#   E5r     E3 + relation_evidence association                                      -> obj_mcm_e5r_$FRUIT
#   E5      E5r + visibility-aware voting                                           -> obj_mcm_e5_$FRUIT
#   E6p     E5 + instance co-membership evidence (parent of the growth arms)       -> obj_mcm_e6p_$FRUIT
#   E2f     mcm_grow on E6p, graph cue full scale 1 (no instance cue)               -> obj_mcm_grow_e2f_$FRUIT
#   E2p     E2f with graph cue pca128 over scales 1+4                               -> obj_mcm_grow_e2p_$FRUIT
#   E6      E2f + instance affinity edge cue                                        -> obj_mcm_grow_e6_$FRUIT
#   E7r     E6 + core reconciliation      E7u  E6 + supported-UNKNOWN recovery      E7  both (the yaml)
#   debug   debug-field of E1 + E6p and of E1 + E7 (instances / growth layers; DEBUG=1 only)
# E4 (sparse candidate generation) and E8 / E9 are not part of this script (not implemented / optional).
# Every arm has the same frozen geometry, cameras, DINOv3 / dino.txt weights and SAM proposals ($REG).
set -u

D=${D:?set D to the COLMAP dataset root}
G=${G:?set G to the frozen geometry checkpoint folder}
OUT=${OUT:?set OUT to the run folder}
FRUIT=${FRUIT:?set FRUIT to the species, e.g. lemon}
REG=${REG:-latest}
CFG=${CFG:-configs/fruit3dgspp/multiscale_affinity.yaml}
PY_DINO=${PY_DINO:-$HOME/miniconda3/envs/loopmap/bin/python}
PY_GS=${PY_GS:-$HOME/miniconda3/envs/gaussian_splatting/bin/python}
DEBUG=${DEBUG:-0}
DEBUG_VIEWS=${DEBUG_VIEWS:-3}
DBG=(); [ "$DEBUG" = 1 ] && DBG=(--debug)
BASE_SEM=${BASE_SEM:-}
BASE_OBJ=${BASE_OBJ:-}
export PYTHONPATH="$PWD:$PWD/src:$PWD/submodules/diff-gaussian-rasterization${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p "$OUT/multiscale_affinity"
STATUS="$OUT/multiscale_affinity/status.tsv"
[ -f "$STATUS" ] || printf "arm\tstep\texit\tlog\n" > "$STATUS"

SEM_E1EQ=sem_ms_e1eq_$FRUIT
SEM_E1=sem_ms_e1_$FRUIT
O_E3=obj_mcm_e3_$FRUIT
O_E5R=obj_mcm_e5r_$FRUIT
O_E5=obj_mcm_e5_$FRUIT
O_E6P=obj_mcm_e6p_$FRUIT
G_E2F=obj_mcm_grow_e2f_$FRUIT
G_E2P=obj_mcm_grow_e2p_$FRUIT
G_E6=obj_mcm_grow_e6_$FRUIT
G_E7R=obj_mcm_grow_e7r_$FRUIT
G_E7U=obj_mcm_grow_e7u_$FRUIT
G_E7=obj_mcm_grow_e7_$FRUIT

# single factors switched relative to the yaml (which has every new switch ON)
MCM_BASE=(mcm.proposal_score_mode=direct_and_rendered mcm.association_mode=baseline
          mcm.visibility_aware_voting=false mcm.instance_affinity=false)
GROW_BASE=(region_growth.instance_affinity_enabled=false region_growth.reconcile_cores=false
           region_growth.grow_supported_unknown=false graph.visual_feature_scales=[1] graph.visual_feature_variant=full)

run() {  # run ARM STEP PYTHON ARGS... : one stage, shown live (tqdm) and logged; status recorded
    local arm=$1 step=$2 py=$3; shift 3
    local log="$OUT/multiscale_affinity/${arm}__${step}.log"
    echo "=== [$arm] $step  (log: $log)"
    "$py" run_fruit3dgspp.py "$@" 2>&1 | tee "$log"
    local rc=${PIPESTATUS[0]}
    printf "%s\t%s\t%s\t%s\n" "$arm" "$step" "$rc" "$log" >> "$STATUS"
    return "$rc"
}

have_sem() { [ -f "$OUT/semantics/$1/semantic.json" ]; }
have_obj() { [ -f "$OUT/objects/$1/objects.json" ]; }

semfit() {  # semfit ARM ID OVERRIDES...
    local arm=$1 id=$2; shift 2
    if have_sem "$id"; then echo "=== [$arm] $id exists: skipped"; return 0; fi
    run "$arm" semantic-fit "$PY_GS" semantic-fit --config "$CFG" --dataset "$D" --geometry "$G" --out "$OUT" \
        --mode zero-shot --fruit-type "$FRUIT" --semantic-id "$id" "${DBG[@]}" --set "$@"
}

mcm() {  # mcm ARM ID OVERRIDES... (backend mcm on SEM_E1)
    local arm=$1 id=$2; shift 2
    if have_obj "$id"; then echo "=== [$arm] $id exists: skipped"; return 0; fi
    run "$arm" object-extract "$PY_GS" object-extract --config "$CFG" --dataset "$D" --geometry "$G" --out "$OUT" \
        --semantic-id "$SEM_E1" --region-id "$REG" --backend mcm --object-id "$id" "${DBG[@]}" --set "$@"
}

grow() {  # grow ARM ID PARENT OVERRIDES... (backend mcm_grow on SEM_E1)
    local arm=$1 id=$2 parent=$3; shift 3
    if have_obj "$id"; then echo "=== [$arm] $id exists: skipped"; return 0; fi
    have_obj "$parent" || { echo "=== [$arm] parent $parent missing: skipped"; return 1; }
    run "$arm" object-extract "$PY_GS" object-extract --config "$CFG" --dataset "$D" --geometry "$G" --out "$OUT" \
        --semantic-id "$SEM_E1" --seed-object-id "$parent" --object-id "$id" "${DBG[@]}" --set "$@"
}

debug() {  # debug ARM SEM [OBJ]
    local arm=$1 sem=$2 obj=${3:-}
    if [ "$DEBUG" != 1 ]; then echo "=== [$arm] debug-field skipped (DEBUG=1 to run it)"; return 0; fi
    local o=(); [ -n "$obj" ] && o=(--object-id "$obj")
    run "$arm" debug-field "$PY_GS" debug-field --config "$CFG" --dataset "$D" --geometry "$G" --out "$OUT" \
        --semantic-id "$sem" "${o[@]}" --debug-views "$DEBUG_VIEWS"
}

ARMS=("$@")
[ ${#ARMS[@]} -gt 0 ] || ARMS=(prep E0 E1eq E1 E3 E5r E5 E6p E2f E2p E6 E7r E7u E7 debug)
for arm in "${ARMS[@]}"; do
    case "$arm" in
        prep)
            run prep extract "$PY_DINO" extract --config "$CFG" --dataset "$D" --out "$OUT" --resume
            run prep lift "$PY_GS" lift --config "$CFG" --dataset "$D" --geometry "$G" --out "$OUT" --resume
            run prep compress "$PY_GS" compress --config "$CFG" --out "$OUT" --dims 128 ;;
        E0)
            if [ -z "$BASE_SEM" ]; then echo "=== [E0] BASE_SEM unset: skipped"; continue; fi
            debug E0 "$BASE_SEM" "$BASE_OBJ" ;;
        E1eq) semfit E1eq "$SEM_E1EQ" semantic_field.fusion_mode=equal semantic_field.view_evidence_fusion=false ;;
        E1)   semfit E1 "$SEM_E1" semantic_field.fusion_mode=reliability semantic_field.view_evidence_fusion=true ;;
        E3)   mcm E3 "$O_E3" "${MCM_BASE[@]}" ;;
        E5r)  mcm E5r "$O_E5R" "${MCM_BASE[@]}" mcm.association_mode=relation_evidence ;;
        E5)   mcm E5 "$O_E5" "${MCM_BASE[@]}" mcm.association_mode=relation_evidence mcm.visibility_aware_voting=true ;;
        E6p)  mcm E6p "$O_E6P" ;;
        E2f)  grow E2f "$G_E2F" "$O_E6P" "${GROW_BASE[@]}" ;;
        E2p)  grow E2p "$G_E2P" "$O_E6P" "${GROW_BASE[@]}" graph.visual_feature_scales=[1,4] \
                  graph.visual_feature_variant=pca128 ;;
        E6)   grow E6 "$G_E6" "$O_E6P" "${GROW_BASE[@]}" region_growth.instance_affinity_enabled=true ;;
        E7r)  grow E7r "$G_E7R" "$O_E6P" "${GROW_BASE[@]}" region_growth.instance_affinity_enabled=true \
                  region_growth.reconcile_cores=true ;;
        E7u)  grow E7u "$G_E7U" "$O_E6P" "${GROW_BASE[@]}" region_growth.instance_affinity_enabled=true \
                  region_growth.grow_supported_unknown=true ;;
        E7)   grow E7 "$G_E7" "$O_E6P" "${GROW_BASE[@]}" region_growth.instance_affinity_enabled=true \
                  region_growth.reconcile_cores=true region_growth.grow_supported_unknown=true ;;
        debug)
            debug debug_e6p "$SEM_E1" "$O_E6P"
            debug debug_e7 "$SEM_E1" "$G_E7" ;;
        *) echo "unknown arm $arm"; exit 2 ;;
    esac
done
echo "status: $STATUS"
