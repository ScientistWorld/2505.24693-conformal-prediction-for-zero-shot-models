#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."

bash scripts/download.sh

MODEL_DIR=data/downloads/clip-vit-base-patch32 \
MODEL_TAG=clip_vit_b32 \
EXPERIMENT_NAME=eurosat_clip_vit_b32 \
    bash scripts/method.sh

MODEL_DIR=data/downloads/clip-vit-base-patch16 \
MODEL_TAG=clip_vit_b16 \
EXPERIMENT_NAME=eurosat_clip \
    bash scripts/method.sh

python -m eval.evaluate_outputs \
    --input checkpoints/clip_vit_b16_eurosat_outputs.npz \
    --experiment-name eurosat_clip \
    --input checkpoints/clip_vit_b32_eurosat_outputs.npz \
    --experiment-name eurosat_clip_vit_b32 \
    --output scoring/scores.json

python validate.py --compare
