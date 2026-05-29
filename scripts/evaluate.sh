#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."

INPUT="${1:-checkpoints/clip_vit_b16_eurosat_outputs.npz}"
OUTPUT="${2:-scoring/scores.json}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-eurosat_clip}"

python -m eval.evaluate_outputs \
    --input "$INPUT" \
    --output "$OUTPUT" \
    --experiment-name "$EXPERIMENT_NAME"
