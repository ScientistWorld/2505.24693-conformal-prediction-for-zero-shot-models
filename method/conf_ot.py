"""Conf-OT transductive transport (paper Algorithm 1, Block 1).

Inputs are the zero-shot logits of all calibration and query examples and the
label marginal observed on the calibration labels. The exponentiated logit
matrix is rescaled with Sinkhorn-Knopp so its row (class) marginal matches the
calibration label marginal and its column (sample) marginal is uniform; the
resulting codes are column-normalised into per-example class probabilities.
Block 2 (split conformal prediction on these probabilities) is done by the
evaluator.
"""

from __future__ import annotations

import numpy as np


def softmax(logits: np.ndarray, axis: int = 1) -> np.ndarray:
    shifted = logits - np.max(logits, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=axis, keepdims=True)


def conf_ot_probs(
    logits: np.ndarray,
    class_marginal: np.ndarray,
    tau: float = 1.0,
    iterations: int = 3,
    eps: float = 1e-12,
) -> np.ndarray:
    """Run Conf-OT and return per-example class probabilities.

    Parameters
    ----------
    logits:
        ``(num_examples, num_classes)`` zero-shot logits of calibration and
        query examples together (the matrix S of Eq. 5, transposed).
    class_marginal:
        ``(num_classes,)`` label marginal m measured on the calibration labels.
    tau:
        Entropic temperature (paper: 1).
    iterations:
        Sinkhorn iterations T (paper: 3).
    """

    logits = np.asarray(logits, dtype=np.float64)
    m = np.asarray(class_marginal, dtype=np.float64)
    m = m / m.sum()
    n_examples, _ = logits.shape
    u = np.full(n_examples, 1.0 / n_examples)

    scores = logits.T / tau                     # S / tau, shape (K, N+M)
    q0 = np.exp(scores - np.max(scores))        # Q(0) = exp(S/tau) / sum(exp(S/tau))
    q0 /= q0.sum()

    c = np.ones(n_examples)                     # c(0) = 1
    r = np.ones(m.shape[0])
    for _ in range(iterations):
        r = m / np.maximum(q0 @ c, eps)         # Eq. (9)
        c = u / np.maximum(q0.T @ r, eps)       # Eq. (10)

    q = (r[:, None] * q0) * c[None, :]          # Q* = Diag(r) Q(0) Diag(c)
    q /= np.maximum(q.sum(axis=0, keepdims=True), eps)  # normalise each sample
    return q.T
