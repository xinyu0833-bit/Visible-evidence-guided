#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT/code/inpainting"
python test_combined_final_no_ablation.py -opt options/test/release_test_muraldh.yml "$@"
