"""Conformal prediction scores used by the paper."""

from __future__ import annotations

import math

import numpy as np


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    scores = np.asarray(scores, dtype=np.float64)
    n = scores.shape[0]
    rank = int(math.ceil((n + 1) * (1.0 - alpha)))
    if rank > n:
        return float("inf")
    return float(np.partition(scores, rank - 1)[rank - 1])


def _sorted_stats(probs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    order = np.argsort(-probs, axis=1)
    sorted_probs = np.take_along_axis(probs, order, axis=1)
    cumulative = np.cumsum(sorted_probs, axis=1)
    ranks = np.empty_like(order)
    positions = np.broadcast_to(np.arange(probs.shape[1]), order.shape)
    np.put_along_axis(ranks, order, positions, axis=1)
    return order, cumulative, ranks


def candidate_scores(
    probs: np.ndarray,
    score_name: str,
    k_reg: int = 1,
    lambda_reg: float = 0.001,
) -> np.ndarray:
    probs = np.asarray(probs, dtype=np.float64)
    if score_name == "lac":
        return 1.0 - probs

    order, cumulative, ranks = _sorted_stats(probs)
    scores = np.take_along_axis(cumulative, ranks, axis=1)
    if score_name == "aps":
        return scores
    if score_name == "raps":
        one_based_rank = ranks + 1
        penalty = lambda_reg * np.maximum(one_based_rank - k_reg, 0)
        return scores + penalty
    raise ValueError(f"Unknown conformal score: {score_name}")


def true_label_scores(
    probs: np.ndarray,
    labels: np.ndarray,
    score_name: str,
    k_reg: int = 1,
    lambda_reg: float = 0.001,
) -> np.ndarray:
    scores = candidate_scores(probs, score_name, k_reg=k_reg, lambda_reg=lambda_reg)
    return scores[np.arange(labels.shape[0]), labels]


def prediction_sets(
    probs: np.ndarray,
    threshold: float,
    score_name: str,
    k_reg: int = 1,
    lambda_reg: float = 0.001,
) -> np.ndarray:
    scores = candidate_scores(probs, score_name, k_reg=k_reg, lambda_reg=lambda_reg)
    return scores <= threshold
