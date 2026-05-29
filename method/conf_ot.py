"""Conf-OT transductive transport from the paper.

Inputs are zero-shot logits for calibration and query examples. The algorithm
uses the calibration label marginal as the target class marginal, then applies
Sinkhorn scaling to the exponentiated logit matrix before column-normalizing
the resulting soft codes for conformal prediction.
"""

from __future__ import annotations

import numpy as np


def softmax(logits: np.ndarray, axis: int = 1) -> np.ndarray:
    shifted = logits - np.max(logits, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=axis, keepdims=True)


def conf_ot_probs(
    logits: np.ndarray,
    calibration_labels: np.ndarray,
    calibration_indices: np.ndarray,
    tau: float = 1.0,
    iterations: int = 3,
    eps: float = 1e-12,
) -> np.ndarray:
    """Run Conf-OT and return per-example class probabilities.

    Parameters
    ----------
    logits:
        Array with shape ``(num_examples, num_classes)``.
    calibration_labels:
        Ground-truth labels for all examples. Only labels at
        ``calibration_indices`` are used to estimate the class marginal.
    calibration_indices:
        Indices of the calibration examples in ``logits``.
    tau:
        Entropic temperature used before Sinkhorn scaling.
    iterations:
        Number of Sinkhorn updates. The paper uses T=3.
    """

    logits = np.asarray(logits, dtype=np.float64)
    calibration_labels = np.asarray(calibration_labels, dtype=np.int64)
    calibration_indices = np.asarray(calibration_indices, dtype=np.int64)
    n_examples, n_classes = logits.shape

    counts = np.bincount(calibration_labels[calibration_indices], minlength=n_classes)
    class_marginal = counts.astype(np.float64) / counts.sum()
    sample_marginal = np.full(n_examples, 1.0 / n_examples, dtype=np.float64)

    scores = (logits.T / tau)
    q0 = np.exp(scores - np.max(scores))
    q0 /= np.maximum(q0.sum(), eps)

    c = np.ones(n_examples, dtype=np.float64)
    r = np.ones(n_classes, dtype=np.float64)
    for _ in range(iterations):
        r = class_marginal / np.maximum(q0 @ c, eps)
        c = sample_marginal / np.maximum(q0.T @ r, eps)

    q = (r[:, None] * q0) * c[None, :]
    q /= np.maximum(q.sum(axis=0, keepdims=True), eps)
    return q.T.astype(np.float32)
