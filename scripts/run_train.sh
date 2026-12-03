#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
cd "$HERE/code/inpainting"
python train_new.py -opt options/train/release_train.yml "$@"
