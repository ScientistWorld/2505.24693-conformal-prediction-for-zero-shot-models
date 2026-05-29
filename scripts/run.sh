#!/bin/bash
set -euo pipefail

cd /home/user

# Compute nodes do not have internet. Run scripts/download.sh on the login node
# before submitting this job if data/downloads/ is not already populated.
bash scripts/reproduce.sh
