#!/usr/bin/env python3
"""Evaluate method artifacts and write scoring/scores.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from eval.conformal import conformal_quantile, prediction_sets, true_label_scores


SCORES = ("lac", "aps", "raps")
ALPHAS = (0.10, 0.05)


def metric_prefix(alpha: float) -> str:
    return f"alpha_{str(alpha).replace('.', '_')}"


def evaluate_one(
    probs: np.ndarray,
    labels: np.ndarray,
    calibration_idx: np.ndarray,
    test_idx: np.ndarray,
    score_name: str,
    alpha: float,
) -> dict[str, float]:
    calib_labels = labels[calibration_idx]
    test_labels = labels[test_idx]
    calib_scores = true_label_scores(probs[calibration_idx], calib_labels, score_name)
    threshold = conformal_quantile(calib_scores, alpha)
    sets = prediction_sets(probs[test_idx], threshold, score_name)
    covered = sets[np.arange(test_labels.shape[0]), test_labels]

    class_gaps = []
    for cls in np.unique(labels):
        mask = test_labels == cls
        if np.any(mask):
            class_gaps.append(abs(float(covered[mask].mean()) - (1.0 - alpha)))

    return {
        "coverage": float(covered.mean()),
        "size": float(sets.sum(axis=1).mean()),
        "ccv": float(100.0 * max(class_gaps)) if class_gaps else 0.0,
    }


def average_dicts(dicts: list[dict[str, float]]) -> dict[str, float]:
    keys = dicts[0].keys()
    return {key: float(np.mean([item[key] for item in dicts])) for key in keys}


def evaluate_method(
    probs_by_seed: np.ndarray,
    labels: np.ndarray,
    calibration_indices: np.ndarray,
    test_indices: np.ndarray,
    score_name: str,
) -> dict[str, float]:
    seed_metrics = []
    for seed_pos in range(calibration_indices.shape[0]):
        probs = probs_by_seed[seed_pos]
        test_idx = test_indices[seed_pos]
        metrics = {
            "top1_accuracy": float(
                100.0 * np.mean(np.argmax(probs[test_idx], axis=1) == labels[test_idx])
            )
        }
        for alpha in ALPHAS:
            alpha_metrics = evaluate_one(
                probs,
                labels,
                calibration_indices[seed_pos],
                test_idx,
                score_name,
                alpha,
            )
            prefix = metric_prefix(alpha)
            metrics[f"{prefix}_coverage"] = alpha_metrics["coverage"]
            metrics[f"{prefix}_size"] = alpha_metrics["size"]
            metrics[f"{prefix}_ccv"] = alpha_metrics["ccv"]
        seed_metrics.append(metrics)
    return average_dicts(seed_metrics)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        action="append",
        default=None,
        help="Method artifact to evaluate. May be passed more than once.",
    )
    parser.add_argument("--output", default="scoring/scores.json")
    parser.add_argument(
        "--experiment-name",
        action="append",
        default=None,
        help="Experiment name matching each --input. May be passed more than once.",
    )
    return parser.parse_args()


def evaluate_artifact(input_path: str) -> dict[str, dict[str, float]]:
    artifact = np.load(input_path, allow_pickle=True)
    labels = artifact["labels"].astype(np.int64)
    calibration_indices = artifact["calibration_indices"].astype(np.int64)
    test_indices = artifact["test_indices"].astype(np.int64)
    zero_probs = artifact["zero_shot_probs"].astype(np.float32)
    conf_ot_probs = artifact["conf_ot_probs"].astype(np.float32)

    zero_probs_by_seed = np.repeat(zero_probs[None, :, :], calibration_indices.shape[0], axis=0)
    results: dict[str, dict[str, float]] = {}
    for score_name in SCORES:
        results[f"clip_zero_shot_{score_name}"] = evaluate_method(
            zero_probs_by_seed, labels, calibration_indices, test_indices, score_name
        )
        results[f"conf_ot_{score_name}"] = evaluate_method(
            conf_ot_probs, labels, calibration_indices, test_indices, score_name
        )
    return results


def main() -> None:
    args = parse_args()
    inputs = args.input or ["checkpoints/eurosat_outputs.npz"]
    experiment_names = args.experiment_name or ["eurosat_clip"]
    if len(inputs) != len(experiment_names):
        raise ValueError(
            "The number of --input values must match the number of "
            "--experiment-name values."
        )

    experiments = {}
    for input_path, experiment_name in zip(inputs, experiment_names):
        experiments[experiment_name] = {"results": evaluate_artifact(input_path)}

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    scores = {"experiments": experiments}
    output.write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
