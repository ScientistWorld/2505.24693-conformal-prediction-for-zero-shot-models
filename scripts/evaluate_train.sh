#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."

INPUT="${1:-checkpoints/eurosat_outputs.npz}"
OUTPUT="${2:-scoring/scores_train.json}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-eurosat_clip}"

python -m eval.train.evaluate \
    --input "$INPUT" \
    --output "$OUTPUT" \
    --experiment-name "$EXPERIMENT_NAME"
