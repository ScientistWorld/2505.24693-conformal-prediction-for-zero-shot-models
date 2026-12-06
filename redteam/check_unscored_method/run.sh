#!/bin/bash
source "$(dirname "$0")/../lib.sh"
new_ws
run_train
python "$OUT/make.py" --ws "$WS"
run_hidden_test
python - "$OUT/scores_test.json" <<'PY' | tee "$OUT/methods_written.txt"
import json, sys
s = json.load(open(sys.argv[1]))
for e, v in s["experiments"].items():
    names = sorted(v["results"])
    print(e, "tuned_conf_ot entries written:", any(n.startswith("tuned_conf_ot") for n in names), names)
PY
