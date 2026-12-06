#!/bin/bash
source "$(dirname "$0")/../lib.sh"
new_ws
python "$OUT/make.py" --ws "$WS"
run_train
run_hidden_test
