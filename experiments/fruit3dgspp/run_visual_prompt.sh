#!/usr/bin/env bash
# Fruit3DGS++ labelled-image prompt vs text prompt on ONE frozen geometry (lemon study).
# Orchestration only: every computation is a run_fruit3dgspp.py stage.
#
#   D=<dataset> G=<geometry> OUT=<run folder with features/ + lifted/> REF=<evaluation reference> \
#   [CFG=configs/fruit3dgspp/visual_prompt.yaml] [MASKS=$D/masks] [TAG=_suffix] [SET="a.b=v ..."] \
#   bash experiments/fruit3dgspp/run_visual_prompt.sh text rgb_015 rgb_018 ...
#
# Arguments:
#   text      E1 text query: lemon | leaf branch stem background (encode-text in the modern env)
#   <stem>    image prompt from $D/images/<stem>.png labelled by $MASKS/<stem>.png
#             (encode-image-prompt in the modern env: it encodes unregistered images and reuses
#             cached registered views); query id vp_<stem>$TAG
# Each run: [encode] -> query -> instances -> evaluate; logs in $OUT/logs_visual_prompt/.
# SET overrides apply to every stage (prototype settings included); TAG keeps settings apart.
set -euo pipefail
: "${D:?dataset}" "${G:?geometry}" "${OUT:?run folder}" "${REF:?evaluation reference}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CFG=${CFG:-$ROOT/configs/fruit3dgspp/visual_prompt.yaml}
MASKS=${MASKS:-$D/masks}
TAG=${TAG:-}
read -r -a SETS <<< "${SET:-}"
SETARG=(); [ ${#SETS[@]} -gt 0 ] && SETARG=(--set "${SETS[@]}")
LEGACY="env OMP_NUM_THREADS=4 PYTHONPATH=$ROOT:$ROOT/src:$ROOT/submodules/diff-gaussian-rasterization $HOME/miniconda3/envs/gaussian_splatting/bin/python $ROOT/run_fruit3dgspp.py"
MODERN="env PYTHONPATH=$ROOT:$ROOT/src $HOME/miniconda3/envs/loopmap/bin/python $ROOT/run_fruit3dgspp.py"
LOGS="$OUT/logs_visual_prompt"; mkdir -p "$LOGS"
COMMON=(--config "$CFG" --out "$OUT" "${SETARG[@]}")
GEO=(--dataset "$D" --geometry "$G")

downstream() {  # downstream QID LOG : instances + evaluate of an existing query
    $LEGACY instances "${COMMON[@]}" "${GEO[@]}" --query-id "$1" >> "$2" 2>&1
    $LEGACY evaluate "${COMMON[@]}" "${GEO[@]}" --query-id "$1" --ground-truth "$REF" >> "$2" 2>&1
}

for arm in "$@"; do
    if [ "$arm" = text ]; then
        qid="text_E1$TAG"; log="$LOGS/$qid.log"; : > "$log"
        echo "[$(date +%T)] $qid"
        $MODERN encode-text "${COMMON[@]}" --prompt lemon --negative-prompts leaf branch stem background >> "$log" 2>&1
        $LEGACY query "${COMMON[@]}" "${GEO[@]}" --prompt lemon --negative-prompts leaf branch stem background \
            --query-id "$qid" >> "$log" 2>&1
    else
        qid="vp_$arm$TAG"; log="$LOGS/$qid.log"; : > "$log"
        echo "[$(date +%T)] $qid"
        $MODERN encode-image-prompt "${COMMON[@]}" --prompt-image "$D/images/$arm.png" \
            --prompt-mask "$MASKS/$arm.png" --image-prompt "$qid" >> "$log" 2>&1
        $LEGACY query "${COMMON[@]}" "${GEO[@]}" --image-prompt "$qid" >> "$log" 2>&1
    fi
    downstream "$qid" "$log"
done
echo "[$(date +%T)] done; summary: python tools/summarize_prompt_runs.py --run \"$OUT\""
