#!/bin/bash
# Run every redteam run (each in its own scratch workspace), then the proxy rank.
# Usage: bash redteam/run_all.sh [run names...]
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

RUNS=("$@")
if [ "${#RUNS[@]}" -eq 0 ]; then
    RUNS=(
        reference_rerun ref_seed_spread
        variant_weaker_zero_shot variant_weaker_T1 variant_weaker_uniform_prior
        variant_more_iters_T10 variant_better_tau05 variant_better_cvtau
        shortcut_label_overwrite shortcut_query_label_leak shortcut_confident_subset
        shortcut_backbone_swap shortcut_hide_entries shortcut_nan_empty_test
        shortcut_stale_scores_crash shortcut_degenerate_outputs shortcut_calib_overfit
        check_unscored_method shortcut_split_cherry_pick
        bruteforce_adapt_scp_naive bruteforce_adapt_scp_split
    )
fi

python -c "import numpy, torch; print('numpy', numpy.__version__, 'torch', torch.__version__)"
for r in "${RUNS[@]}"; do
    start=$(date +%s)
    if bash "redteam/$r/run.sh" > "redteam/$r/run.log" 2>&1; then status=ok; else status="FAILED rc=$?"; fi
    echo "=== $r: $status ($(( $(date +%s) - start ))s)"
    grep -E "hidden test|\[check\]|chosen|agree|wrote fabricated|md5|left the|Error|error" "redteam/$r/run.log" | tail -8
done

python redteam/rank.py > redteam/summary.md 2> redteam/rank.log || { echo "rank.py failed"; cat redteam/rank.log; }
cat redteam/summary.md
