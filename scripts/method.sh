#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."

MAX_IMAGES_ARGS=()
if [ -n "${MAX_IMAGES:-}" ]; then
    MAX_IMAGES_ARGS=(--max-images "$MAX_IMAGES")
fi

LIMIT_PER_CLASS="${LIMIT_PER_CLASS:-810}"
BATCH_SIZE="${BATCH_SIZE:-128}"
MODEL_DIR="${MODEL_DIR:-data/downloads/clip-vit-base-patch16}"
MODEL_TAG="${MODEL_TAG:-clip_vit_b16}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-eurosat_clip}"
SEEDS=(${CONFOT_SEEDS:-0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19})

python -m method.compute_clip_logits \
    --model-dir "$MODEL_DIR" \
    --eurosat-dir data/downloads/eurosat \
    --output "checkpoints/${MODEL_TAG}_eurosat_clip_logits.npz" \
    --batch-size "$BATCH_SIZE" \
    --limit-per-class "$LIMIT_PER_CLASS" \
    "${MAX_IMAGES_ARGS[@]}"

python -m method.run_conf_ot \
    --logits "checkpoints/${MODEL_TAG}_eurosat_clip_logits.npz" \
    --output "checkpoints/${MODEL_TAG}_eurosat_outputs.npz" \
    --seeds "${SEEDS[@]}" \
    --tau 1.0 \
    --iterations 3

EXPERIMENT_NAME="$EXPERIMENT_NAME" \
    bash scripts/evaluate.sh "checkpoints/${MODEL_TAG}_eurosat_outputs.npz" scoring/scores.json
