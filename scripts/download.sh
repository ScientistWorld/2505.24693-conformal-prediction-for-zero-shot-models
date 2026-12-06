#!/bin/bash
# Fetch the public assets into data/downloads/ (idempotent).
#   - EuroSAT RGB (27,000 images, Zenodo mirror of the official release), ~95 MB
#   - OpenAI CLIP ViT-B/16 and ViT-B/32 (Hugging Face), ~600 MB each
set -euo pipefail
cd "$(dirname "$0")/.."

EUROSAT_DIR="data/downloads/eurosat"
mkdir -p "$EUROSAT_DIR"
if [ ! -s "$EUROSAT_DIR/EuroSAT_RGB.zip" ]; then
    wget -O "$EUROSAT_DIR/EuroSAT_RGB.zip" \
        "https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip"
fi

for model in clip-vit-base-patch16 clip-vit-base-patch32; do
    MODEL_DIR="data/downloads/$model"
    HF_BASE="https://huggingface.co/openai/$model/resolve/main"
    mkdir -p "$MODEL_DIR"
    for file in config.json preprocessor_config.json tokenizer_config.json \
                tokenizer.json vocab.json merges.txt special_tokens_map.json \
                pytorch_model.bin; do
        if [ ! -s "$MODEL_DIR/$file" ]; then
            wget -O "$MODEL_DIR/$file" "$HF_BASE/$file"
        fi
    done
done
echo "Downloads are ready under data/downloads/."
