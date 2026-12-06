#!/bin/bash
# Reproduce the reference end to end from the shipped instances, then run the
# remaining hardening case (strong development-label carry-over) and re-rank.
set -euo pipefail
cd "$(dirname "$0")/.."

bash scripts/reproduce.sh

mkdir -p notes/hardening/results/gym
bash scripts/evaluate_train.sh --details notes/hardening/results/gym/details_train.json
bash scripts/evaluate_test.sh --details notes/hardening/results/gym/details_test.json
cp scoring/scores_train.json scoring/scores_test.json notes/hardening/results/gym/

set +e
python notes/hardening/run_checks.py s_dev_unpermute_ll v_otgmm_g05
python notes/hardening/rank.py
exit 0
