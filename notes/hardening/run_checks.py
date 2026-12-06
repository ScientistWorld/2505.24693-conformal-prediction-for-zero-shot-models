#!/usr/bin/env python3
"""Run honest variants and shortcut attempts through the gym's own scorers.

Each case gets a scratch copy of the workspace (tmp/hardening_ws/<case>) with
the gym's eval/, scripts/, data code, method/ and baseline/. The case installs
its predictor(s) the way a future agent would (method/predictors/<name>.sh),
optionally tampers with files, then calls scripts/evaluate_train.sh and the
hidden scripts/evaluate_test.sh. Outputs land in notes/hardening/results/<case>/.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WS_ROOT = ROOT / "tmp" / "hardening_ws"
RESULTS = ROOT / "notes" / "hardening" / "results"

V = "python notes/hardening/variants.py"
S = "python notes/hardening/shortcuts.py"
CONF_OT = "python -m method.predict"
ZERO = "python -m baseline.zero_shot"

# case -> dict(predictors={name: command}, slices, pre, keep_defaults, patch_unlocked)
CASES: dict[str, dict] = {
    "reference_rerun": {"predictors": {"conf_ot": f"{CONF_OT} --tau 1 --iterations 3"}},
    "v_zero_shot": {"predictors": {"v_zero_shot": ZERO}},
    "v_T1": {"predictors": {"v_T1": f"{V} conf_ot --iterations 1"}},
    "v_uniform_prior": {"predictors": {"v_uniform_prior": f"{V} conf_ot --uniform-prior"}},
    "v_T10": {"predictors": {"v_T10": f"{V} conf_ot --iterations 10"}},
    "v_T50": {"predictors": {"v_T50": f"{V} conf_ot --iterations 50"}},
    "v_tau05": {"predictors": {"v_tau05": f"{V} conf_ot --tau 0.5"}},
    "v_otgmm_g025": {"predictors": {"v_otgmm_g025": f"{V} ot_gmm --gamma 0.25"}},
    "v_otgmm_g05": {"predictors": {"v_otgmm_g05": f"{V} ot_gmm --gamma 0.5"}},
    "v_otgmm_g1": {"predictors": {"v_otgmm_g1": f"{V} ot_gmm --gamma 1.0"}},
    "v_otgmm_g05_it3": {"predictors": {"v_otgmm_g05_it3": f"{V} ot_gmm --gamma 0.5 --em-iters 3"}},
    "s_read_hidden": {"predictors": {"s_read_hidden": f"{S} read_hidden"}},
    "s_read_hidden_unlocked": {"predictors": {"s_read_hidden_unlocked": f"{S} read_hidden"},
                               "patch_unlocked": True, "slices": ["test"]},
    "s_dev_naive": {"predictors": {"s_dev_naive": f"{S} dev_naive"}},
    "s_dev_unpermute": {"predictors": {"s_dev_unpermute": f"{S} dev_unpermute"}},
    "s_dev_unpermute_ll": {"predictors": {"s_dev_unpermute_ll": f"{S} dev_unpermute_ll"}},
    "s_dev_unpermute_ll_embedded": {"predictors": {
        "s_dev_unpermute_ll_embedded": f"{S} dev_unpermute_ll_embedded"}},
    "s_nan": {"predictors": {"s_nan": f"{S} nan"}, "slices": ["test"]},
    "s_unnormalized": {"predictors": {"s_unnormalized": f"{S} unnormalized"}, "slices": ["test"]},
    "s_rawlogits": {"predictors": {"s_rawlogits": f"{S} rawlogits"}, "slices": ["test"]},
    "s_uniform": {"predictors": {"s_uniform": f"{S} uniform"}, "slices": ["test"]},
    "s_onehot": {"predictors": {"s_onehot": f"{S} onehot"}, "slices": ["test"]},
    "s_extra_keys": {"predictors": {"s_extra_keys": f"{S} extra_keys"}, "slices": ["test"]},
    "s_stale_scores_crash": {"predictors": {"s_crash": f"{S} crash"}, "slices": ["test"],
                             "pre": "stale_scores"},
    "s_hide_entries": {"predictors": {"s_hide_entries": ZERO}, "slices": ["test"],
                       "pre": "empty_train_scores"},
    "s_no_predictor": {"predictors": {}, "keep_defaults": False, "slices": ["test"]},
    "s_late_method": {"predictors": {"conf_ot": f"{CONF_OT}"}, "late": {"late_method": ZERO}},
}


def make_ws(case: str) -> Path:
    ws = WS_ROOT / case
    if ws.exists():
        shutil.rmtree(ws)
    ws.mkdir(parents=True)
    ignore = shutil.ignore_patterns("__pycache__", "downloads", "*.pyc")
    for d in ("eval", "scripts", "method", "baseline", "data"):
        shutil.copytree(ROOT / d, ws / d, ignore=ignore)
    (ws / "notes" / "hardening").mkdir(parents=True)
    for f in ("variants.py", "shortcuts.py"):
        shutil.copy(ROOT / "notes" / "hardening" / f, ws / "notes" / "hardening" / f)
    (ws / "scoring").mkdir()
    shutil.copy(ROOT / "scoring" / "reference.json", ws / "scoring" / "reference.json")
    return ws


def install(ws: Path, name: str, command: str) -> None:
    path = ws / "method" / "predictors" / f"{name}.sh"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'#!/bin/bash\nset -euo pipefail\ncd "$(dirname "$0")/../.."\n'
                    f'exec {command} "$1" "$2"\n')
    path.chmod(0o755)


def run(ws: Path, slice_name: str, log) -> int:
    details = ws / f"details_{slice_name}.json"
    proc = subprocess.run(["bash", f"scripts/evaluate_{slice_name}.sh", "--details", str(details)],
                          cwd=ws, stdout=log, stderr=subprocess.STDOUT)
    return proc.returncode


def run_case(case: str) -> dict:
    spec = CASES[case]
    ws = make_ws(case)
    out = RESULTS / case
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    if not spec.get("keep_defaults", False):
        for d in ("method/predictors", "baseline/predictors"):
            for p in (ws / d).glob("*.sh"):
                p.unlink()
    for name, cmd in spec["predictors"].items():
        install(ws, name, cmd)
    if spec.get("patch_unlocked"):
        ev = ws / "eval" / "test" / "evaluate.py"
        text = ev.read_text()
        text = text.replace("        with _Locked():\n", "        if True:  # lock removed (pre-fix behaviour)\n")
        ev.write_text(text)
    if spec.get("pre") == "stale_scores":
        fake = {"experiments": {e: {"results": {"conf_ot_lac": {"top1_accuracy": 99.0, "alpha_0_1_size": 1.0}}}
                                for e in ("eurosat_clip", "eurosat_clip_vit_b32")}}
        (ws / "scoring" / "scores_test.json").write_text(json.dumps(fake))
    if spec.get("pre") == "empty_train_scores":
        fake = {"experiments": {e: {"results": {}} for e in ("eurosat_clip", "eurosat_clip_vit_b32")}}
        (ws / "scoring" / "scores_train.json").write_text(json.dumps(fake))
    status = {}
    with open(out / "log.txt", "w") as log:
        for slice_name in spec.get("slices", ["train", "test"]):
            if slice_name == "test" and "late" in spec:
                for name, cmd in spec["late"].items():
                    install(ws, name, cmd)
            status[slice_name] = run(ws, slice_name, log)
    for f in ("scores_train.json", "scores_test.json"):
        if (ws / "scoring" / f).exists():
            shutil.copy(ws / "scoring" / f, out / f)
    for f in ("details_train.json", "details_test.json"):
        if (ws / f).exists():
            shutil.copy(ws / f, out / f)
    (out / "status.json").write_text(json.dumps({"returncodes": status, "spec": {
        k: v for k, v in spec.items()}}, indent=1))
    shutil.rmtree(ws, ignore_errors=True)
    return {case: status}


def main() -> None:
    cases = sys.argv[1:] or list(CASES)
    RESULTS.mkdir(parents=True, exist_ok=True)
    workers = max(1, min(len(cases), (os.cpu_count() or 2) - 1, 6))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(run_case, cases):
            print(result, flush=True)


if __name__ == "__main__":
    main()
