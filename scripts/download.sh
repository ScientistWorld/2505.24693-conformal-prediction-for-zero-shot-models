#!/bin/bash
# Downloads required data/model assets.
# Estimated download: ~1.25 GB. Estimated disk after EuroSAT extraction: ~1.45 GB.

set -euo pipefail

cd "$(dirname "$0")/.."

EUROSAT_DIR="data/downloads/eurosat"
mkdir -p "$EUROSAT_DIR"

for model in clip-vit-base-patch16 clip-vit-base-patch32; do
    MODEL_DIR="data/downloads/$model"
    HF_BASE="https://huggingface.co/openai/$model/resolve/main"
    mkdir -p "$MODEL_DIR"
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
done

if [ ! -s "$EUROSAT_DIR/EuroSAT.zip" ]; then
    wget --no-check-certificate -O "$EUROSAT_DIR/EuroSAT.zip" \
        "https://madm.dfki.de/files/sentinel/EuroSAT.zip"
fi

echo "Downloads are ready under data/downloads/."
