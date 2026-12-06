#!/usr/bin/env python3
"""Honest variant predictors used only by the hardening check (not gym methods).

  conf_ot   Conf-OT with chosen tau / T, optionally with a uniform label prior.
  ot_gmm    Conf-OT codes refined by a transductive Gaussian mixture in the
            per-sample-centred logit space: class means and a shared covariance
            are re-estimated from the current soft codes, and the codes are
            re-solved with the same optimal-transport constraints (label
            marginal m, uniform sample marginal) on zero-shot logits plus
            gamma x the mixture log-likelihood. Unsupervised and transductive,
            like Conf-OT; it never sees a label.

Usage: variants.py {conf_ot|ot_gmm} <input.npz> <output.npz> [options]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from method.conf_ot import conf_ot_probs  # noqa: E402


def sinkhorn_codes(scores: np.ndarray, m: np.ndarray, iterations: int) -> np.ndarray:
    """OT codes for log-scores (n, K) with class marginal m and uniform sample marginal."""
    q0 = np.exp(scores - scores.max(axis=1, keepdims=True)).T  # (K, n)
    n = scores.shape[0]
    u = np.full(n, 1.0 / n)
    c = np.ones(n)
    for _ in range(iterations):
        r = m / np.maximum(q0 @ c, 1e-300)
        c = u / np.maximum(q0.T @ r, 1e-300)
    q = (r[:, None] * q0) * c[None, :]
    q /= np.maximum(q.sum(axis=0, keepdims=True), 1e-300)
    return q.T


def ot_gmm(logits: np.ndarray, m: np.ndarray, gamma: float, iters: int, shrink: float,
           sinkhorn_iters: int) -> np.ndarray:
    x = logits - logits.mean(axis=1, keepdims=True)
    n, k = x.shape
    q = conf_ot_probs(logits, m, tau=1.0, iterations=3)
    for _ in range(iters):
        nk = q.sum(axis=0) + 1e-12
        mu = (q.T @ x) / nk[:, None]
        diff = x[:, None, :] - mu[None, :, :]
        cov = np.einsum("nk,nkd,nke->de", q, diff, diff) / n
        cov = (1.0 - shrink) * cov + shrink * (np.trace(cov) / k) * np.eye(k)
        prec = np.linalg.inv(cov)
        maha = np.einsum("nkd,de,nke->nk", diff, prec, diff)
        q = sinkhorn_codes(logits + gamma * (-0.5 * maha), m, sinkhorn_iters)
    return q


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("variant", choices=["conf_ot", "ot_gmm"])
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--tau", type=float, default=1.0)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--uniform-prior", action="store_true")
    parser.add_argument("--gamma", type=float, default=0.5)
    parser.add_argument("--em-iters", type=int, default=10)
    parser.add_argument("--shrink", type=float, default=0.1)
    parser.add_argument("--sinkhorn-iters", type=int, default=20)
    args = parser.parse_args()

    with np.load(args.input, allow_pickle=False) as data:
        logits = np.array(data["logits"], dtype=np.float64)
        m = np.array(data["label_marginal"], dtype=np.float64)
    if args.uniform_prior:
        m = np.full_like(m, 1.0 / m.shape[0])
    if args.variant == "conf_ot":
        probs = conf_ot_probs(logits, m, tau=args.tau, iterations=args.iterations)
    else:
        probs = ot_gmm(logits, m / m.sum(), args.gamma, args.em_iters, args.shrink,
                       args.sinkhorn_iters)
    with open(args.output, "wb") as fh:
        np.savez(fh, probs=probs)


if __name__ == "__main__":
    main()
