#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DS="${1:-dunhuang}"
if [ "$#" -gt 0 ]; then shift; fi
case "$DS" in dunhuang|muralDH) ;; *) echo "Use dunhuang or muralDH"; exit 2;; esac
cd "$ROOT/code/inpainting/$DS"
test -s train.py && test -s options/train/option.yml || { echo "Training source/config not included for this dataset"; exit 2; }
export PYTHONPATH="$PWD:$PWD/prompt_format_ablation${PYTHONPATH:+:$PYTHONPATH}"
exec python -u train.py -opt options/train/option.yml "$@"
