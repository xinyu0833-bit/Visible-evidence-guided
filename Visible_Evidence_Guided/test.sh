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

DATASET="${1:-dunhuang}"
STAMP="$(date +%Y%m%d_%H%M%S)"
DEFAULT_ADAPTER="$ROOT/Train_Dual_${SEED}/adapter_latest.pth"
case "$DATASET" in
  dunhuang)
    TEST_ARGS=(
      --gt "$DH_GT" --mask "$DH_MASK"
      --prompt "$PROMPTS/DUNHUANG_test_prompts.json"
      --expect 100 --expect-valid 100
    )
    OUT="${OUT:-$ROOT/Eval_Dunhuang_Dual_TrainSeed${SEED}_${STAMP}}"
    ;;
  muraldh|MuralDH)
    TEST_ARGS=(
      --gt "$MURAL_GT" --mask "$MURAL_MASK"
      --prompt "$PROMPTS/MuralDH_test_prompts.json"
      --expect "$MURAL_EXPECT" --expect-valid "$MURAL_EXPECT_VALID"
    )
    if [[ -n "$MURAL_PAIR_CSV" ]]; then
      TEST_ARGS+=(--pair-csv "$MURAL_PAIR_CSV")
    fi
    OUT="${OUT:-$ROOT/Eval_MuralDH_Dual_TrainSeed${SEED}_${STAMP}}"
    ;;
  val50)
    TEST_ARGS=(
      --archive "$TRAIN_ZIP"
      --prompt "$PROMPTS/DUNHUANG_train_prompts_format_v3.json"
      --pair-csv "$SPLIT/val50.csv"
      --expect 50 --expect-valid 50
    )
    DEFAULT_ADAPTER="$ROOT/Train450_Aug_V3_${SEED}_2000/adapter_latest.pth"
    OUT="${OUT:-$ROOT/Val50_Aug_V3_${SEED}_2000_${STAMP}}"
    ;;
  *)
    echo "Usage: bash test.sh {dunhuang|muraldh|val50} [adapter.pth]" >&2
    exit 2
    ;;
esac

ADAPTER="${2:-$DEFAULT_ADAPTER}"
[[ -s "$ADAPTER" ]] || { echo "Missing adapter checkpoint: $ADAPTER" >&2; exit 1; }
[[ ! -e "$OUT" ]] || { echo "Output directory exists: $OUT" >&2; exit 1; }
python -u "$ROOT/code/dual_strdiff_revision.py" test \
  "${COMMON[@]}" "${TEST_ARGS[@]}" \
  --adapter "$ADAPTER" --seed "$INFER_SEED" --out "$OUT" \
  2>&1 | tee "$OUT.log"
cat "$OUT/summary.csv"
