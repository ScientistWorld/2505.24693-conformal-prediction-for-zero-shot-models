#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."

if [ ! -s checkpoints/clip_vit_b16_eurosat_outputs.npz ] || \
   [ ! -s checkpoints/clip_vit_b32_eurosat_outputs.npz ]; then
    bash scripts/reproduce.sh
    exit 0
fi

python -m eval.evaluate_outputs \
    --input checkpoints/clip_vit_b16_eurosat_outputs.npz \
    --experiment-name eurosat_clip \
    --input checkpoints/clip_vit_b32_eurosat_outputs.npz \
    --experiment-name eurosat_clip_vit_b32 \
    --output scoring/scores.json

bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh

python validate.py --compare
