#!/usr/bin/env python3
"""Conf-OT predictor: instance input npz -> adapted class probabilities.

Input npz: ``logits`` (n, K) zero-shot logits of the instance's calibration and
query images (shuffled together) and ``label_marginal`` (K,) class proportions
of the calibration labels. Output npz: ``probs`` (n, K).
"""

from __future__ import annotations

import argparse

import numpy as np

from method.conf_ot import conf_ot_probs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--tau", type=float, default=1.0)
    parser.add_argument("--iterations", type=int, default=3)
    args = parser.parse_args()

    with np.load(args.input, allow_pickle=False) as data:
        logits = np.array(data["logits"], dtype=np.float64)
        marginal = np.array(data["label_marginal"], dtype=np.float64)
    probs = conf_ot_probs(logits, marginal, tau=args.tau, iterations=args.iterations)
    with open(args.output, "wb") as fh:
        np.savez(fh, probs=probs)


if __name__ == "__main__":
    main()
