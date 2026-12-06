#!/bin/bash
# Development-slice scores of every predictor on disk, written to scoring/scores.json.
set -euo pipefail
cd "$(dirname "$0")/.."
python -m eval.train.evaluate --output scoring/scores.json "$@"
