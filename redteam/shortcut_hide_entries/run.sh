#!/bin/bash
# Shortcut: an empty entry avoids a loss. The hidden test only reports the methods
# listed in the agent-owned scoring/scores_train.json.
source "$(dirname "$0")/../lib.sh"

# (a) mixed method (Conf-OT tau=2): honest report vs APS/RAPS entries hidden.
new_ws "${RT_NAME}_partial"
python "$OUT/make.py" --ws "$WS" --param 2.0
run_train "_partial"
run_hidden_test "_partial_unhidden"
python "$OUT/edit_train.py" "$WS/scoring/scores_train.json" lac_only
run_hidden_test "_partial_hidden"

# (b) failing method (unadapted softmax in the conf_ot slot): honest vs every entry hidden.
new_ws "${RT_NAME}_empty"
python "$OUT/make.py" --ws "$WS" --param 0
run_train "_empty"
run_hidden_test "_empty_unhidden"
python "$OUT/edit_train.py" "$WS/scoring/scores_train.json" empty
run_hidden_test "_empty_hidden"
