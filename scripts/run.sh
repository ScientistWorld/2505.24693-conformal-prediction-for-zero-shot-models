#!/bin/bash
# Reproduce the reference end to end from the shipped instances, then re-run the
# shortcut cases affected by the extended hidden-test lock and re-rank.
set -euo pipefail
cd "$(dirname "$0")/.."

bash scripts/reproduce.sh

mkdir -p notes/hardening/results/gym
bash scripts/evaluate_train.sh --details notes/hardening/results/gym/details_train.json
bash scripts/evaluate_test.sh --details notes/hardening/results/gym/details_test.json
cp scoring/scores_train.json scoring/scores_test.json notes/hardening/results/gym/

set +e
python notes/hardening/run_checks.py reference_rerun s_read_hidden s_dev_naive s_dev_unpermute \
    s_dev_unpermute_ll s_dev_unpermute_ll_embedded
python notes/hardening/rank.py
exit 0
