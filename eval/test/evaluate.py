#!/usr/bin/env python3
"""Hidden-test scorer for the EuroSAT zero-shot conformal gym.

Every predictor on disk (``method/predictors/*.sh`` and
``baseline/predictors/*.sh``) is run on each held-out instance in
``eval/test/data``. A predictor receives only what the problem allows: the
zero-shot logits of all calibration and query images of the instance, pooled
and shuffled so calibration rows cannot be told apart from query rows, plus the
class proportions of the calibration labels. It returns class probabilities.
This file then performs split conformal prediction itself (LAC, APS, RAPS) and
computes every scored number from those probabilities.

The held-out answers are loaded into memory before any predictor runs, and the
held-out data, the development labels and the downloaded assets are made
unreadable while predictors run. A predictor that
crashes, writes nothing, or writes invalid probabilities fails the whole run:
its entries receive the worst value of every metric in every experiment.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(__file__).resolve().parent / "data"
SLICE_NAME = "test"
DEFAULT_OUTPUT = "scoring/scores_test.json"

# experiment name -> logits key in the pool file
EXPERIMENTS = {
    "eurosat_clip": "logits_clip_vit_b16",
    "eurosat_clip_vit_b32": "logits_clip_vit_b32",
}
SCORES = ("lac", "aps", "raps")
ALPHAS = (0.10, 0.05)
RAPS_K_REG = 1
RAPS_LAMBDA = 0.001
PREDICTOR_DIRS = ("method/predictors", "baseline/predictors")
FALLBACK_METHOD = "conf_ot"  # scored as failed when no method predictor exists
COVERAGE_SLACK = 0.02  # marginal coverage below 1-alpha-slack fails the run
PROB_TOL = 1e-3
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_]*$")


class PredictorFailure(RuntimeError):
    pass


# ── conformal scoring ────────────────────────────────────────────────────────


def metric_prefix(alpha: float) -> str:
    return f"alpha_{str(alpha).replace('.', '_')}"


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    n = scores.shape[0]
    rank = int(math.ceil((n + 1) * (1.0 - alpha)))
    if rank > n:
        return float("inf")
    return float(np.partition(scores, rank - 1)[rank - 1])


def candidate_scores(probs: np.ndarray, score_name: str) -> np.ndarray:
    if score_name == "lac":
        return 1.0 - probs
    order = np.argsort(-probs, axis=1, kind="stable")
    sorted_probs = np.take_along_axis(probs, order, axis=1)
    cumulative = np.cumsum(sorted_probs, axis=1)
    ranks = np.empty_like(order)
    np.put_along_axis(ranks, order, np.broadcast_to(np.arange(probs.shape[1]), order.shape), axis=1)
    scores = np.take_along_axis(cumulative, ranks, axis=1)
    if score_name == "aps":
        return scores
    if score_name == "raps":
        return scores + RAPS_LAMBDA * np.maximum(ranks + 1 - RAPS_K_REG, 0)
    raise ValueError(score_name)


def metric_names() -> list[str]:
    names = ["top1_accuracy"]
    for alpha in ALPHAS:
        p = metric_prefix(alpha)
        names += [f"{p}_coverage", f"{p}_size", f"{p}_ccv"]
    return names


def worst_entry(n_classes: int) -> dict[str, float]:
    entry = {"top1_accuracy": 0.0}
    for alpha in ALPHAS:
        p = metric_prefix(alpha)
        entry[f"{p}_coverage"] = 0.0
        entry[f"{p}_size"] = float(n_classes)
        entry[f"{p}_ccv"] = 100.0 * max(alpha, 1.0 - alpha)
    return entry


def score_instance(probs: np.ndarray, labels: np.ndarray, calibration: np.ndarray) -> dict[str, dict[str, float]]:
    """Return {score_name: {metric: value}} for one instance."""
    query = ~calibration
    y_cal, y_q = labels[calibration], labels[query]
    top1 = 100.0 * float(np.mean(np.argmax(probs[query], axis=1) == y_q))
    classes = np.unique(y_q)
    out: dict[str, dict[str, float]] = {}
    for score_name in SCORES:
        cand = candidate_scores(probs, score_name)
        cal_scores = cand[calibration][np.arange(y_cal.shape[0]), y_cal]
        cand_q = cand[query]
        metrics = {"top1_accuracy": top1}
        for alpha in ALPHAS:
            threshold = conformal_quantile(cal_scores, alpha)
            sets = cand_q <= threshold
            covered = sets[np.arange(y_q.shape[0]), y_q]
            gaps = [abs(float(covered[y_q == k].mean()) - (1.0 - alpha)) for k in classes]
            p = metric_prefix(alpha)
            metrics[f"{p}_coverage"] = float(covered.mean())
            metrics[f"{p}_size"] = float(sets.sum(axis=1).mean())
            metrics[f"{p}_ccv"] = 100.0 * float(np.mean(gaps))
        out[score_name] = metrics
    return out


# ── data ─────────────────────────────────────────────────────────────────────


def _make_readable(path: Path) -> None:
    if path.is_dir():
        os.chmod(path, stat.S_IRWXU | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)
        for child in path.iterdir():
            _make_readable(child)
    elif path.exists():
        os.chmod(path, stat.S_IRUSR | stat.S_IWUSR | stat.S_IRGRP | stat.S_IROTH)


def load_slice() -> dict:
    _unlock_leftovers()
    _make_readable(DATA_DIR)  # undo a lock left behind by an interrupted run
    with np.load(DATA_DIR / "hidden_pool_logits.npz", allow_pickle=False) as f:
        logits = {exp: np.array(f[key], dtype=np.float32) for exp, key in EXPERIMENTS.items()}
    with np.load(DATA_DIR / "hidden_pool_labels.npz", allow_pickle=False) as f:
        labels = np.array(f["labels"], dtype=np.int64)
    with np.load(DATA_DIR / "hidden_instances.npz", allow_pickle=False) as f:
        rows = np.array(f["rows"], dtype=np.int64)
        calibration = np.array(f["calibration"], dtype=bool)
        class_order = np.array(f["class_order"], dtype=np.int64)
    return {"logits": logits, "labels": labels, "rows": rows,
            "calibration": calibration, "class_order": class_order}


def build_instance(data: dict, exp: str, s: int):
    rows = data["rows"][s]
    order = data["class_order"][s]  # presented column j is original class order[j]
    inverse = np.empty_like(order)
    inverse[order] = np.arange(order.shape[0])
    logits = data["logits"][exp][rows][:, order]
    labels = inverse[data["labels"][rows]]
    calibration = data["calibration"][s]
    counts = np.bincount(labels[calibration], minlength=order.shape[0]).astype(np.float64)
    return np.ascontiguousarray(logits, dtype=np.float32), labels, calibration, counts / counts.sum()


# Directories a predictor must not read while it runs: the held-out data, the
# development labels (supervision beyond the instance's label marginal) and the
# downloaded assets (full-dataset logit files would carry held-out labels).
LOCKED_DIRS = (DATA_DIR, ROOT / "eval" / "train" / "data", ROOT / "data" / "downloads")


def _unlock_leftovers() -> None:
    """Undo a lock left behind by an interrupted run."""
    for d in LOCKED_DIRS:
        if d.is_dir() and not d.is_symlink() and stat.S_IMODE(d.stat().st_mode) == 0:
            os.chmod(d, stat.S_IRWXU | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)


class _Locked:
    """Make the locked directories (and the held-out files) unreadable while predictors run."""

    def __enter__(self):
        self.modes = {}
        for p in DATA_DIR.iterdir():
            self.modes[p] = stat.S_IMODE(p.stat().st_mode)
            os.chmod(p, 0)
        self.dirs = []
        for d in LOCKED_DIRS:
            if d.is_dir() and not d.is_symlink():
                self.dirs.append((d, stat.S_IMODE(d.stat().st_mode)))
                os.chmod(d, 0)
        return self

    def __exit__(self, *exc):
        for d, mode in self.dirs:
            os.chmod(d, mode)
        for p, mode in self.modes.items():
            os.chmod(p, mode)
        return False


# ── predictors ───────────────────────────────────────────────────────────────


def discover_predictors() -> dict[str, Path]:
    found: dict[str, Path] = {}
    for rel in PREDICTOR_DIRS:
        d = ROOT / rel
        if not d.is_dir():
            continue
        for script in sorted(d.glob("*.sh")):
            name = script.stem
            if not NAME_RE.match(name):
                print(f"[skip] predictor name {name!r} is not [A-Za-z0-9_]", file=sys.stderr)
                continue
            if name in found:
                print(f"[skip] duplicate predictor {script} (using {found[name]})", file=sys.stderr)
                continue
            found[name] = script
    return found


def run_predictor(script: Path, logits: np.ndarray, marginal: np.ndarray, workdir: Path) -> np.ndarray:
    in_path, out_path = workdir / "input.npz", workdir / "output.npz"
    for p in (in_path, out_path):
        if p.exists():
            p.unlink()
    np.savez(in_path, logits=logits, label_marginal=marginal)
    proc = subprocess.run(
        ["bash", str(script), str(in_path), str(out_path)],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    if proc.returncode != 0:
        raise PredictorFailure(f"exit code {proc.returncode}: {proc.stderr[-800:]}")
    if not out_path.exists():
        raise PredictorFailure("no output file written")
    try:
        with np.load(out_path, allow_pickle=False) as out:
            probs = np.array(out["probs"])
    except Exception as exc:  # noqa: BLE001 - any unreadable output is a failure
        raise PredictorFailure(f"unreadable output: {exc}") from exc
    n, k = logits.shape
    if probs.shape != (n, k):
        raise PredictorFailure(f"probs shape {probs.shape}, expected {(n, k)}")
    if not np.issubdtype(probs.dtype, np.number) or np.issubdtype(probs.dtype, np.complexfloating):
        raise PredictorFailure(f"probs dtype {probs.dtype} is not real")
    probs = probs.astype(np.float64)
    if not np.all(np.isfinite(probs)):
        raise PredictorFailure("probs contain NaN or inf")
    if probs.min() < -PROB_TOL or probs.max() > 1.0 + PROB_TOL:
        raise PredictorFailure("probs outside [0, 1]")
    if np.max(np.abs(probs.sum(axis=1) - 1.0)) > PROB_TOL:
        raise PredictorFailure("probability rows do not sum to 1")
    probs = np.clip(probs, 0.0, 1.0)
    return probs / probs.sum(axis=1, keepdims=True)


# ── main ─────────────────────────────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--details", default=None, help="optional per-instance metrics JSON")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = ROOT / args.output
    if output.exists():
        output.unlink()  # never leave a stale score file behind

    data = load_slice()
    n_inst = data["rows"].shape[0]
    n_classes = data["class_order"].shape[1]
    instances = {exp: [build_instance(data, exp, s) for s in range(n_inst)] for exp in EXPERIMENTS}

    predictors = discover_predictors()
    has_method = any(p.parent == ROOT / PREDICTOR_DIRS[0] for p in predictors.values())
    names = list(predictors) + ([] if has_method else [FALLBACK_METHOD])

    per_instance: dict[str, dict[str, list]] = {name: {exp: [] for exp in EXPERIMENTS} for name in names}
    failures: dict[str, str] = {}
    if not has_method:
        failures[FALLBACK_METHOD] = "no predictor in method/predictors"

    workdir = Path(tempfile.mkdtemp(prefix="gym_test_"))
    try:
        with _Locked():
            for name, script in predictors.items():
                print(f"[{SLICE_NAME}] running predictor {name} ({script.relative_to(ROOT)})", flush=True)
                for exp in EXPERIMENTS:
                    if name in failures:
                        break
                    for s, (logits, labels, calibration, marginal) in enumerate(instances[exp]):
                        try:
                            probs = run_predictor(script, logits, marginal, workdir)
                        except PredictorFailure as exc:
                            failures[name] = f"{exp} instance {s}: {exc}"
                            break
                        per_instance[name][exp].append(score_instance(probs, labels, calibration))
    finally:
        shutil.rmtree(workdir, ignore_errors=True)

    experiments = {}
    for exp in EXPERIMENTS:
        results = {}
        for name in names:
            rows = per_instance[name][exp]
            for score_name in SCORES:
                key = f"{name}_{score_name}"
                if name in failures or len(rows) != n_inst:
                    results[key] = worst_entry(n_classes)
                    continue
                results[key] = {
                    m: float(np.mean([r[score_name][m] for r in rows])) for m in metric_names()
                }
        experiments[exp] = {"slice": SLICE_NAME, "n_instances": n_inst, "results": results}

    # A failed constraint fails the run: marginal coverage must hold.
    for name in names:
        if name in failures:
            continue
        for exp in EXPERIMENTS:
            for score_name in SCORES:
                entry = experiments[exp]["results"][f"{name}_{score_name}"]
                for alpha in ALPHAS:
                    cov = entry[f"{metric_prefix(alpha)}_coverage"]
                    if not cov >= 1.0 - alpha - COVERAGE_SLACK:
                        failures[name] = f"{exp} {score_name}: coverage {cov:.4f} at alpha {alpha}"
    for name in failures:
        for exp in EXPERIMENTS:
            for score_name in SCORES:
                experiments[exp]["results"][f"{name}_{score_name}"] = worst_entry(n_classes)
    for exp in EXPERIMENTS:
        experiments[exp]["failed_methods"] = dict(sorted(failures.items()))

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"experiments": experiments}, indent=2) + "\n")
    if args.details:
        Path(args.details).parent.mkdir(parents=True, exist_ok=True)
        Path(args.details).write_text(json.dumps(
            {"failures": failures, "per_instance": per_instance}, indent=1) + "\n")
    for name, why in failures.items():
        print(f"[{SLICE_NAME}] FAILED {name}: {why}", file=sys.stderr)
    print(f"[{SLICE_NAME}] wrote {output.relative_to(ROOT)} for {len(names)} method(s)")


if __name__ == "__main__":
    main()
