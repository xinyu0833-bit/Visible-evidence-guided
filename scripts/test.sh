#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DS="${1:-dunhuang}"
if [ "$#" -gt 0 ]; then shift; fi
case "$DS" in dunhuang|muralDH) ;; *) echo "Use dunhuang or muralDH"; exit 2;; esac
cd "$ROOT/code/inpainting/$DS"
CFG="$PWD/options/test/option.yml"
if [ "$#" -gt 0 ] && [[ "$1" == *.yml || "$1" == *.yaml ]]; then
  CFG="$1"
  shift
fi
export PYTHONPATH="$PWD:$PWD/prompt_format_ablation${PYTHONPATH:+:$PYTHONPATH}"
exec python -u test.py -opt "$CFG" "$@"
