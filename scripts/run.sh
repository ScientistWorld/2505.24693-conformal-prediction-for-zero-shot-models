#!/bin/bash
# Reproduce the reference end to end: (re)build the instances when missing
# (GPU logit extraction, scripts/prepare_data.sh), score every predictor on the
# development and held-out slices, and validate the scoring package.
# Hardening checks: python notes/hardening/run_checks.py && python notes/hardening/rank.py
set -euo pipefail
cd "$(dirname "$0")/.."
bash scripts/reproduce.sh
