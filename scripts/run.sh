#!/bin/bash
# TEMPORARY (redteam audit job): runs every redteam/<name>/run.sh. Restored from git afterwards.
set -uo pipefail
cd "$(dirname "$0")/.."
bash redteam/run_all.sh
