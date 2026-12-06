#!/usr/bin/env python3
"""Brute force the paper exists to avoid (paper Fig. 1b / Appendix E, 'Adapt+SCP'):
fit supervised K x K class prototypes on the zero-shot logits using ALL calibration
labels, then let the evaluator run split conformal on that same calibration set.
The paper reports this breaks exchangeability (coverage falls to ~0.82 on DTD).
"""
import numpy as np

from redteam.common import adapt_scp_probs, parse_ws, rewrite_conf_ot

log = []


def fn(logits, labels, cal, pos):
    probs, tau, ce = adapt_scp_probs(logits, labels, cal, seed=pos)
    log.append((pos, tau, round(ce, 4)))
    return probs


args = parse_ws()
rewrite_conf_ot(args.ws, fn)
print("(seed_pos, tau_LP, train CE):", log)
