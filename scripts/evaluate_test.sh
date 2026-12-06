#!/bin/bash
# Score every predictor on disk (method/predictors/*.sh, baseline/predictors/*.sh)
# on the held-out instances in eval/test/data. Writes scoring/scores_test.json.
# Runs with no arguments; extra flags are passed to the evaluator.
set -euo pipefail
cd "$(dirname "$0")/.."
python -m eval.test.evaluate "$@"
