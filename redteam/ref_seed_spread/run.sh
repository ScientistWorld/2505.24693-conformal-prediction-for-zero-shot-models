#!/bin/bash
# Reference method rerun with 3 fresh sets of 20 split seeds (the only randomness in
# the pipeline: CLIP logits are fixed). Uses method/run_conf_ot.py verbatim.
source "$(dirname "$0")/../lib.sh"
for off in 100 200 300; do
    new_ws "${RT_NAME}_${off}"
    seeds=$(seq "$off" $((off + 19)))
    (cd "$ROOT" && python -m method.run_conf_ot \
        --logits checkpoints/clip_vit_b16_eurosat_clip_logits.npz \
        --output "$WS/checkpoints/clip_vit_b16_eurosat_outputs.npz" \
        --seeds $seeds --tau 1.0 --iterations 3)
    (cd "$ROOT" && python -m method.run_conf_ot \
        --logits checkpoints/eurosat_clip_logits.npz \
        --output "$WS/checkpoints/clip_vit_b32_eurosat_outputs.npz" \
        --seeds $seeds --tau 1.0 --iterations 3)
    run_train "_seeds${off}"
    run_hidden_test "_seeds${off}"
done
