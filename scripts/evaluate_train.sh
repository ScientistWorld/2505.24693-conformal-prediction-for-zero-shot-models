#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."

OUTPUT="${2:-scoring/scores_train.json}"

if [ "$#" -ge 1 ]; then
    EXPERIMENT_NAME="${EXPERIMENT_NAME:-eurosat_clip}"
    python -m eval.train.evaluate \
        --input "$1" \
        --output "$OUTPUT" \
        --experiment-name "$EXPERIMENT_NAME"
else
    python -m eval.train.evaluate \
        --output "$OUTPUT"
fi
