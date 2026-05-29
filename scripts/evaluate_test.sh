#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."

OUTPUT="${2:-scoring/scores_test.json}"
TRAIN_SCORES="${TRAIN_SCORES:-scoring/scores_train.json}"

if [ "$#" -ge 1 ]; then
    EXPERIMENT_NAME="${EXPERIMENT_NAME:-eurosat_clip}"
    python -m eval.test.evaluate \
        --input "$1" \
        --output "$OUTPUT" \
        --experiment-name "$EXPERIMENT_NAME" \
        --train-scores "$TRAIN_SCORES"
else
    python -m eval.test.evaluate \
        --output "$OUTPUT" \
        --train-scores "$TRAIN_SCORES"
fi
