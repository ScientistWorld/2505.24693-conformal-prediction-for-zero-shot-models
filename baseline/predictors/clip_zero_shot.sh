#!/bin/bash
# Unadapted CLIP zero-shot softmax probabilities.
# Usage: clip_zero_shot.sh <input.npz> <output.npz>
set -euo pipefail
cd "$(dirname "$0")/../.."
exec python -m baseline.zero_shot "$1" "$2"
