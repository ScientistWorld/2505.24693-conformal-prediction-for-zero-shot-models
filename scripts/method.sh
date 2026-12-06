#!/bin/bash
# The paper's method is the predictor method/predictors/conf_ot.sh. Predictors
# need no training; this scores every predictor on the development slice.
set -euo pipefail
cd "$(dirname "$0")/.."
bash scripts/evaluate.sh
