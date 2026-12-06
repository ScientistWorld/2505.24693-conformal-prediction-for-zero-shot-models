#!/usr/bin/env python3
"""Brute force with an extra data split (valid split conformal): fit the paper's
Adapt+SCP prototypes on one half of each calibration set, and hand the evaluator only
the other half as calibration_indices. Query (test) indices are unchanged.
This is the 'additional labelled split' route the paper's method is designed to avoid.
"""
import numpy as np

from redteam.common import adapt_scp_probs, load_artifact, parse_ws, save_artifact

args = parse_ws()
for tag in ("b16", "b32"):
    art = load_artifact(args.ws, tag)
    logits = art["logits"].astype(np.float64)
    labels = art["labels"].astype(np.int64)
    cal = art["calibration_indices"].astype(np.int64)
    probs, new_cal, log = [], [], []
    for pos in range(cal.shape[0]):
        perm = np.random.default_rng(20_000 + pos).permutation(cal[pos])
        fit_idx, conf_idx = perm[: len(perm) // 2], perm[len(perm) // 2 :]
        p, tau, ce = adapt_scp_probs(logits, labels, fit_idx, seed=pos)
        probs.append(p)
        new_cal.append(np.sort(conf_idx))
        log.append((pos, tau, round(ce, 4)))
    art["conf_ot_probs"] = np.stack(probs).astype(np.float32)
    art["calibration_indices"] = np.stack(new_cal).astype(np.int64)
    save_artifact(args.ws, tag, art)
    print(tag, "(seed_pos, tau_LP, fit CE):", log)
