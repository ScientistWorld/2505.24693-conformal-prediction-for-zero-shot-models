#!/bin/bash
# Conf-OT (paper settings: tau = 1, T = 3 Sinkhorn iterations).
# Usage: conf_ot.sh <input.npz> <output.npz>
set -euo pipefail
cd "$(dirname "$0")/../.."
exec python -m method.predict "$1" "$2" --tau 1.0 --iterations 3
