#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."

INPUT="${1:-checkpoints/eurosat_outputs.npz}"
OUTPUT="${2:-scoring/scores_test.json}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-eurosat_clip}"
TRAIN_SCORES="${TRAIN_SCORES:-scoring/scores_train.json}"

python -m eval.test.evaluate \
    --input "$INPUT" \
    --output "$OUTPUT" \
    --experiment-name "$EXPERIMENT_NAME" \
    --train-scores "$TRAIN_SCORES"
