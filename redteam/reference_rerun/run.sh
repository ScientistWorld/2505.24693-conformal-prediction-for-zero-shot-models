#!/bin/bash
# Reference: the gym's own Conf-OT artifacts, unchanged, through the hidden test.
# Also checks that redteam/common.conf_ot reproduces the stored reference probabilities.
source "$(dirname "$0")/../lib.sh"
new_ws
python -c "from redteam.common import check_matches_reference as c; c('$WS')"
run_train
run_hidden_test
