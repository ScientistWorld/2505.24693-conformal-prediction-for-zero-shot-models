#!/bin/bash
set -euo pipefail

cd /home/user

python -m method.run_conf_ot \
    --logits checkpoints/eurosat_clip_logits.npz \
    --output checkpoints/clip_vit_b32_eurosat_outputs.npz \
    --seeds 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 \
    --tau 1.0 \
    --iterations 3

python -m eval.evaluate_outputs \
    --input checkpoints/clip_vit_b16_eurosat_outputs.npz \
    --experiment-name eurosat_clip \
    --input checkpoints/clip_vit_b32_eurosat_outputs.npz \
    --experiment-name eurosat_clip_vit_b32 \
    --output scoring/scores.json

python validate.py --compare
