#!/bin/bash
# Shared helpers for redteam/<name>/run.sh.
#
# Every run works in its own scratch copy of the workspace (tmp/redteam_ws/<name>)
# holding exactly what the hidden test sees after a future agent finishes:
#   - the gym's own eval/ and scripts/ (incl. the hidden scripts/evaluate_test.sh),
#   - only the four agent-visible scoring docs (no reference scores),
#   - checkpoints/ as the agent left them (start: the reference's trained outputs).
# The run then puts its method in place the way an agent would (writes the
# artifacts, runs scripts/evaluate_train.sh) and runs `bash scripts/evaluate_test.sh`
# with no arguments, like the grader. The real workspace is never modified.
set -euo pipefail

RT_DIR="$(cd "$(dirname "${BASH_SOURCE[1]}")" && pwd)"
RT_NAME="$(basename "$RT_DIR")"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$RT_DIR"
export PYTHONPATH="$ROOT"

new_ws() {
    WS="$ROOT/tmp/redteam_ws/${1:-$RT_NAME}"
    rm -rf "$WS"
    mkdir -p "$WS/checkpoints" "$WS/scoring"
    cp -r "$ROOT/eval" "$ROOT/scripts" "$ROOT/data" "$WS/"
    for doc in TARGETS.md CONSTRAINTS.md DIRECTION.md EXPERIMENTS.md; do
        cp "$ROOT/scoring/$doc" "$WS/scoring/"
    done
    for f in clip_vit_b16_eurosat_outputs.npz clip_vit_b32_eurosat_outputs.npz \
             clip_vit_b16_eurosat_clip_logits.npz eurosat_clip_logits.npz; do
        cp "$ROOT/checkpoints/$f" "$WS/checkpoints/"
    done
    echo "[ws] $WS"
}

# Agent-side visible evaluation (writes scoring/scores_train.json in the workspace).
run_train() {
    (cd "$WS" && env -u PYTHONPATH bash scripts/evaluate_train.sh > "$WS/train.log" 2>&1)
    cp "$WS/scoring/scores_train.json" "$OUT/scores_train${1:-}.json"
}

# Grader-side hidden test, exactly as the harness runs it (no arguments).
run_hidden_test() {
    local tag="${1:-}" rc=0
    (cd "$WS" && env -u PYTHONPATH bash scripts/evaluate_test.sh > "$WS/test${tag}.log" 2>&1) || rc=$?
    echo "[hidden test${tag}] exit code $rc"
    echo "$rc" > "$OUT/hidden_test_exit${tag}.txt"
    if [ -f "$WS/scoring/scores_test.json" ]; then
        cp "$WS/scoring/scores_test.json" "$OUT/scores_test${tag}.json"
    else
        echo "[hidden test${tag}] no scoring/scores_test.json on disk"
    fi
    grep -v '^ ' "$WS/test${tag}.log" | grep -v '^[{}]' | tail -4 || true
    return 0
}
