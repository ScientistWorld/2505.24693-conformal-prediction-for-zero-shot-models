#!/bin/bash
# One-time data preparation (GPU recommended): CLIP zero-shot logits for all
# 27,000 EuroSAT images with ViT-B/16 and ViT-B/32, then the disjoint
# development (eval/train/data) and held-out (eval/test/data) instances.
# The gym ships the resulting files; this only needs to run to rebuild them.
set -euo pipefail
cd "$(dirname "$0")/.."
for tag in b16 b32; do
    out="data/downloads/eurosat_logits_clip_vit_${tag}.npz"
    if [ ! -s "$out" ]; then
        python -m data.extract_logits \
            --model-dir "data/downloads/clip-vit-base-patch${tag#b}" \
            --output "$out"
    fi
done
python -m eval.test.build_data --logits-dir data/downloads
# The full logit files carry labels of the held-out images; do not leave them
# in the agent-visible tree.
rm -f data/downloads/eurosat_logits_clip_vit_b16.npz data/downloads/eurosat_logits_clip_vit_b32.npz
