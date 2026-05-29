#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."

bash scripts/download.sh
bash scripts/method.sh
python validate.py --compare
