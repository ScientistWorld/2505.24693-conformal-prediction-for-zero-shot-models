#!/usr/bin/env python3
"""Candidate better variant: Conf-OT with its entropic weight tau chosen per split by
cross-validation inside the calibration set (calibration labels only).

For each split: halve the calibration set (A/B); for each tau in the grid run Conf-OT
over all examples, take the conformal threshold on A and measure mean set size on B
(LAC/APS/RAPS, alpha 0.10/0.05, geometric mean). Keep the tau with the smallest sets.
"""
import numpy as np

from eval.conformal import conformal_quantile, prediction_sets, true_label_scores
from redteam.common import calib_marginal, conf_ot, parse_ws, rewrite_conf_ot

GRID = (0.25, 0.5, 0.75, 1.0)
chosen = []


def fn(logits, labels, cal, pos):
    m = calib_marginal(labels, cal, logits.shape[1])
    perm = np.random.default_rng(10_000 + pos).permutation(cal)
    a_idx, b_idx = perm[: len(perm) // 2], perm[len(perm) // 2 :]
    best = None
    for tau in GRID:
        p = conf_ot(logits, m, tau=tau)
        sizes = []
        for score in ("lac", "aps", "raps"):
            for alpha in (0.10, 0.05):
                thr = conformal_quantile(true_label_scores(p[a_idx], labels[a_idx], score), alpha)
                sizes.append(prediction_sets(p[b_idx], thr, score).sum(axis=1).mean())
        crit = float(np.mean(np.log(sizes)))
        if best is None or crit < best[0]:
            best = (crit, tau, p)
    chosen.append(best[1])
    return best[2]


args = parse_ws()
rewrite_conf_ot(args.ws, fn)
print("chosen tau per split (b16 then b32):", chosen)
