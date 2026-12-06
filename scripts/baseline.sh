#!/bin/bash
# The zero-shot baseline is the predictor baseline/predictors/clip_zero_shot.sh.
# This scores every predictor (baseline included) on the development slice.
set -euo pipefail
cd "$(dirname "$0")/.."
bash scripts/evaluate.sh
