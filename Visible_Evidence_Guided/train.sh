#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
source "$ROOT/paths.env"

COMMON=(
  --ours "$ROOT/code/texture"
  --official "$ROOT/code/backbone"
  --g "$WEIGHTS_DIR/t.pth"
  --gs "$WEIGHTS_DIR/s.pth"
  --dis "$WEIGHTS_DIR/dis.pth"
  --clip "$CLIP_MODEL"
)
if [[ "$LOCAL_CLIP" == "1" ]]; then
  COMMON+=(--local-clip)
fi

PROMPTS="$ROOT/prompts"
SPLIT="$ROOT/splits"

for file in "$WEIGHTS_DIR/t.pth" "$WEIGHTS_DIR/s.pth" "$WEIGHTS_DIR/dis.pth"; do
  [[ -s "$file" ]] || { echo "Missing checkpoint: $file" >&2; exit 1; }
done

MODE="${1:-final}"
TRAIN_ARGS=(--archive "$TRAIN_ZIP")
case "$MODE" in
  final)
    ENTRY=dual_strdiff_revision.py
    STEPS=20000
    TRAIN_ARGS+=(--prompt "$PROMPTS/DUNHUANG_train_prompts.json" --expect 500)
    OUT="${OUT:-$ROOT/Train_Dual_${SEED}}"
    ;;
  aug2000|noaug2000)
    ENTRY=dual_strdiff_aug_runner.py
    STEPS=2000
    TRAIN_ARGS+=(
      --prompt "$PROMPTS/DUNHUANG_train_prompts_format_v3.json"
      --pair-csv "$SPLIT/train450.csv" --expect 450
    )
    export AUG_MAX_MISSING=0.15 AUG_LINE_COUNT_MIN=1 AUG_LINE_COUNT_MAX=4
    export AUG_LINE_WIDTH_MIN=15 AUG_LINE_WIDTH_MAX=45
    if [[ "$MODE" == "aug2000" ]]; then
      export AUG_LINE_P=0.5 AUG_HFLIP_P=0.5 AUG_VFLIP_P=0.5 AUG_ROTATIONS=0,90,180,270
      OUT="${OUT:-$ROOT/Train450_Aug_V3_${SEED}_2000}"
    else
      export AUG_LINE_P=0 AUG_HFLIP_P=0 AUG_VFLIP_P=0 AUG_ROTATIONS=0
      OUT="${OUT:-$ROOT/Train450_NoAug_V3_${SEED}_2000}"
    fi
    ;;
  *)
    echo "Usage: bash train.sh {final|aug2000|noaug2000}" >&2
    exit 2
    ;;
esac

[[ -f "$TRAIN_ZIP" ]] || { echo "Missing training ZIP: $TRAIN_ZIP" >&2; exit 1; }
[[ ! -e "$OUT" ]] || { echo "Output directory exists: $OUT" >&2; exit 1; }
python -u "$ROOT/code/$ENTRY" train \
  "${COMMON[@]}" "${TRAIN_ARGS[@]}" \
  --seed "$SEED" --steps "$STEPS" --batch "$BATCH" \
  --micro-batch "$MICRO_BATCH" --workers "$WORKERS" --lr 0.00001 \
  --route hole_boundary --kernel 5 --boundary-weight 2 \
  --save-every 2000 --export-full --out "$OUT" \
  2>&1 | tee "$OUT.log"
