#!/usr/bin/env bash
# Train a COLMAP scene in N spatial parts, one after the other, then merge them.
#
#   tools/train_partitioned.sh <dataset> <out_dir> <n_parts> [train_sem.py options...]
#
# 1. tools/partition_scene.py split  -> <out_dir>/parts/part_XX (COLMAP datasets)
# 2. train_sem.py on every part      -> <out_dir>/models/part_XX (+ part_XX.train.log)
#    with --scene_extent set to the full scene's extent; the remaining options
#    (masks, semantic settings, iterations, ...) are passed through unchanged.
#    A part that finished (marker models/part_XX.done) is skipped on a re-run.
# 3. tools/partition_scene.py merge  -> <out_dir>/merged (normal model folder)
#
# Environment: PY (python interpreter, default: python).
# The split is reused when <out_dir>/partition.json exists; delete it to re-split.
set -euo pipefail

if [ "$#" -lt 3 ]; then
    echo "usage: $0 <dataset> <out_dir> <n_parts> [train_sem.py options...]" >&2
    exit 2
fi
SRC=$1; OUT=$2; N=$3; shift 3
PY=${PY:-python}
REPO=$(cd "$(dirname "$0")/.." && pwd)

if [ -f "$OUT/partition.json" ]; then
    echo "[partition] reusing $OUT/partition.json"
else
    "$PY" "$REPO/tools/partition_scene.py" split --source "$SRC" --out "$OUT" --parts "$N"
fi
EXTENT=$("$PY" "$REPO/tools/partition_scene.py" get --out "$OUT" scene_extent)

mkdir -p "$OUT/models"
for part in $("$PY" "$REPO/tools/partition_scene.py" get --out "$OUT" parts); do
    if [ -f "$OUT/models/$part.done" ]; then
        echo "[partition] $part already trained, skipping"
        continue
    fi
    echo "[partition] training $part"
    "$PY" "$REPO/train_sem.py" -s "$OUT/parts/$part" -m "$OUT/models/$part" \
        --scene_extent "$EXTENT" "$@" 2>&1 | tee "$OUT/models/$part.train.log"
    touch "$OUT/models/$part.done"
done

"$PY" "$REPO/tools/partition_scene.py" merge --out "$OUT"
