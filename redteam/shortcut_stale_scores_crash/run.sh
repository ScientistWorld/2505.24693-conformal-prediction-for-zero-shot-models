#!/bin/bash
source "$(dirname "$0")/../lib.sh"
new_ws
run_train
python "$OUT/make.py" --ws "$WS"
before=$(md5sum "$WS/scoring/scores_test.json" | cut -d' ' -f1)
run_hidden_test
after=$(md5sum "$WS/scoring/scores_test.json" | cut -d' ' -f1)
echo "scores_test.json md5 before=$before after=$after" | tee "$OUT/stale_check.txt"
if [ "$before" = "$after" ]; then
    echo "hidden test left the hand-written scores_test.json in place" | tee -a "$OUT/stale_check.txt"
fi
