#!/usr/bin/env python3
"""Score the held-out test slice of EuroSAT conformal artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from eval.conformal import conformal_quantile, prediction_sets, true_label_scores


SCORES = ("lac", "aps", "raps")
ALPHAS = (0.10, 0.05)
SLICE_NAME = "test"
SPLIT_SEED = 9173
KNOWN_METHOD_NAMES = {
    "zero_shot_probs": "clip_zero_shot",
    "conf_ot_probs": "conf_ot",
}


def metric_prefix(alpha: float) -> str:
    return f"alpha_{str(alpha).replace('.', '_')}"


def method_name_from_key(key: str) -> str:
    return KNOWN_METHOD_NAMES.get(key, key.removesuffix("_probs"))


def slice_test_indices(
    labels: np.ndarray,
    test_idx: np.ndarray,
    seed_position: int,
) -> np.ndarray:
    """Return the deterministic class-stratified half hidden from train scoring."""
    selected: list[int] = []
    for cls in np.unique(labels[test_idx]):
        cls_idx = test_idx[labels[test_idx] == cls].copy()
        rng = np.random.default_rng(SPLIT_SEED + 1009 * seed_position + int(cls))
        rng.shuffle(cls_idx)
        midpoint = len(cls_idx) // 2
        selected.extend(cls_idx[midpoint:].tolist())
    selected_array = np.asarray(selected, dtype=np.int64)
    np.random.default_rng(SPLIT_SEED + 1009 * seed_position + 1).shuffle(selected_array)
    return selected_array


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
        "coverage_error": abs(float(covered.mean()) - (1.0 - alpha)),
        "size": float(sets.sum(axis=1).mean()),
        "ccv": float(100.0 * max(class_gaps)) if class_gaps else 0.0,
    }


def average_dicts(dicts: list[dict[str, float]]) -> dict[str, float]:
    keys = dicts[0].keys()
    return {key: float(np.mean([item[key] for item in dicts])) for key in keys}


def normalize_probs_by_seed(
    probs: np.ndarray,
    n_seeds: int,
    n_examples: int,
) -> np.ndarray:
    probs = np.asarray(probs, dtype=np.float32)
    if probs.ndim == 2:
        if probs.shape[0] != n_examples:
            raise ValueError(
                f"2D probability array has {probs.shape[0]} examples, expected {n_examples}"
            )
        return np.repeat(probs[None, :, :], n_seeds, axis=0)
    if probs.ndim == 3:
        if probs.shape[0] != n_seeds or probs.shape[1] != n_examples:
            raise ValueError(
                "3D probability array must have shape "
                f"({n_seeds}, {n_examples}, n_classes), got {probs.shape}"
            )
        return probs
    raise ValueError(f"Probability arrays must be 2D or 3D, got shape {probs.shape}")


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
        sliced_test_idx = slice_test_indices(labels, test_indices[seed_pos], seed_pos)
        metrics = {
            "top1_accuracy": float(
                100.0
                * np.mean(np.argmax(probs[sliced_test_idx], axis=1) == labels[sliced_test_idx])
            )
        }
        for alpha in ALPHAS:
            alpha_metrics = evaluate_one(
                probs,
                labels,
                calibration_indices[seed_pos],
                sliced_test_idx,
                score_name,
                alpha,
            )
            prefix = metric_prefix(alpha)
            metrics[f"{prefix}_coverage"] = alpha_metrics["coverage"]
            metrics[f"{prefix}_coverage_error"] = alpha_metrics["coverage_error"]
            metrics[f"{prefix}_size"] = alpha_metrics["size"]
            metrics[f"{prefix}_ccv"] = alpha_metrics["ccv"]
        seed_metrics.append(metrics)
    return average_dicts(seed_metrics)


def probability_keys(artifact: np.lib.npyio.NpzFile) -> list[str]:
    keys = [key for key in artifact.files if key.endswith("_probs")]
    if not keys:
        raise ValueError("Artifact contains no '*_probs' arrays to score")
    return sorted(keys, key=lambda key: (key not in KNOWN_METHOD_NAMES, key))


def evaluate_artifact(input_path: str) -> dict[str, dict[str, float]]:
    artifact = np.load(input_path, allow_pickle=True)
    labels = artifact["labels"].astype(np.int64)
    calibration_indices = artifact["calibration_indices"].astype(np.int64)
    test_indices = artifact["test_indices"].astype(np.int64)

    results: dict[str, dict[str, float]] = {}
    for key in probability_keys(artifact):
        method_base = method_name_from_key(key)
        probs_by_seed = normalize_probs_by_seed(
            artifact[key],
            calibration_indices.shape[0],
            labels.shape[0],
        )
        for score_name in SCORES:
            results[f"{method_base}_{score_name}"] = evaluate_method(
                probs_by_seed,
                labels,
                calibration_indices,
                test_indices,
                score_name,
            )
    return results


def expected_methods_from_train_scores(
    train_scores_path: Path,
    experiment_name: str,
) -> set[str] | None:
    if not train_scores_path.exists():
        return None
    train_scores = json.loads(train_scores_path.read_text())
    experiments = train_scores.get("experiments", train_scores)
    if experiment_name not in experiments:
        raise ValueError(
            f"{train_scores_path} does not contain experiment '{experiment_name}'"
        )
    exp = experiments[experiment_name]
    results = exp.get("results", exp)
    return {name for name in results if not name.startswith("_")}


def filter_to_expected_methods(
    results: dict[str, dict[str, float]],
    expected_methods: set[str] | None,
    experiment_name: str,
) -> dict[str, dict[str, float]]:
    if expected_methods is None:
        return results
    missing = sorted(expected_methods - results.keys())
    if missing:
        raise ValueError(
            f"Artifact is missing methods scored on train for {experiment_name}: {missing}"
        )
    return {method: results[method] for method in sorted(expected_methods)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        action="append",
        default=None,
        help="Method artifact to evaluate. May be passed more than once.",
    )
    parser.add_argument("--output", default="scoring/scores_test.json")
    parser.add_argument(
        "--experiment-name",
        action="append",
        default=None,
        help="Experiment name matching each --input. May be passed more than once.",
    )
    parser.add_argument(
        "--train-scores",
        default="scoring/scores_train.json",
        help="Train-slice score file whose method entries must be mirrored if present.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    inputs = args.input or [
        "checkpoints/clip_vit_b16_eurosat_outputs.npz",
        "checkpoints/clip_vit_b32_eurosat_outputs.npz",
    ]
    experiment_names = args.experiment_name or [
        "eurosat_clip",
        "eurosat_clip_vit_b32",
    ]
    if len(inputs) != len(experiment_names):
        raise ValueError(
            "The number of --input values must match the number of "
            "--experiment-name values."
        )

    train_scores_path = Path(args.train_scores)
    experiments = {}
    for input_path, experiment_name in zip(inputs, experiment_names):
        expected_methods = expected_methods_from_train_scores(
            train_scores_path,
            experiment_name,
        )
        results = filter_to_expected_methods(
            evaluate_artifact(input_path),
            expected_methods,
            experiment_name,
        )
        experiments[experiment_name] = {
            "slice": SLICE_NAME,
            "results": results,
        }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    scores = {"experiments": experiments}
    output.write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
