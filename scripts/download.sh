#!/bin/bash
# Downloads required data/model assets.
# Estimated download: ~0.68 GB. Estimated disk after EuroSAT extraction: ~0.85 GB.

set -euo pipefail

cd "$(dirname "$0")/.."

MODEL_DIR="data/downloads/clip-vit-base-patch32"
EUROSAT_DIR="data/downloads/eurosat"
mkdir -p "$MODEL_DIR" "$EUROSAT_DIR"

HF_BASE="https://huggingface.co/openai/clip-vit-base-patch32/resolve/main"
for file in \
    config.json \
    preprocessor_config.json \
    tokenizer_config.json \
    vocab.json \
    merges.txt \
    special_tokens_map.json \
    pytorch_model.bin
do
    if [ ! -s "$MODEL_DIR/$file" ]; then
        wget -O "$MODEL_DIR/$file" "$HF_BASE/$file"
    fi
done

if [ ! -s "$EUROSAT_DIR/EuroSAT.zip" ]; then
    wget --no-check-certificate -O "$EUROSAT_DIR/EuroSAT.zip" \
        "https://madm.dfki.de/files/sentinel/EuroSAT.zip"
fi

echo "Downloads are ready under data/downloads/."
