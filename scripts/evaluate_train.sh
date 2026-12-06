#!/bin/bash
# Score every predictor on disk (method/predictors/*.sh, baseline/predictors/*.sh)
# on the development (train) instances. Writes scoring/scores_train.json.
# Extra flags (e.g. --details path.json) are passed to the evaluator.
set -euo pipefail
cd "$(dirname "$0")/.."
python -m eval.train.evaluate "$@"
