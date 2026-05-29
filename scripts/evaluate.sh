#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."

INPUT="${1:-checkpoints/eurosat_outputs.npz}"
OUTPUT="${2:-scoring/scores.json}"

python eval/evaluate_outputs.py --input "$INPUT" --output "$OUTPUT"
