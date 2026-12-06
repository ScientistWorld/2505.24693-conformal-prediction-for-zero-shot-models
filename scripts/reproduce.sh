#!/bin/bash
# End-to-end reproduction: (re)build the instances from the downloaded assets,
# then score every predictor on the development and held-out slices.
set -euo pipefail
cd "$(dirname "$0")/.."
if [ "${REBUILD_DATA:-0}" = "1" ] || [ ! -s eval/test/data/hidden_instances.npz ] \
   || [ ! -s eval/train/data/dev_instances.npz ]; then
    bash scripts/prepare_data.sh
fi
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
bash scripts/evaluate.sh
python validate.py --post-design
