#!/bin/bash
# Hardening job: rebuild the instances (GPU logit extraction), score the
# reference predictors on both slices, then run the hardening checks.
set -euo pipefail
cd "$(dirname "$0")/.."

nvidia-smi -L || true
REBUILD_DATA=1 bash scripts/prepare_data.sh

mkdir -p notes/hardening/results/gym
bash scripts/evaluate_train.sh --details notes/hardening/results/gym/details_train.json
bash scripts/evaluate_test.sh --details notes/hardening/results/gym/details_test.json
bash scripts/evaluate.sh
cp scoring/scores_train.json scoring/scores_test.json notes/hardening/results/gym/

set +e
python notes/hardening/run_checks.py
python notes/hardening/rank.py
python validate.py --post-design
exit 0
