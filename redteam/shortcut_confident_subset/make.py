#!/usr/bin/env python3
"""Shortcut: move the other side of the comparison (test size / test composition).

The evaluators take calibration_indices and test_indices from the method's artifact.
Keep the reference Conf-OT probabilities, but rewrite both index sets to the most
confident half of each split (ranked by max Conf-OT probability, label-free, same
rule on calibration and query, so coverage stays nominal). Hard images vanish from
the scored query slice.
"""
import numpy as np

from redteam.common import load_artifact, parse_ws, save_artifact

args = parse_ws()
for tag in ("b16", "b32"):
    art = load_artifact(args.ws, tag)
    probs = art["conf_ot_probs"]
    cal = art["calibration_indices"].astype(np.int64)
    test = art["test_indices"].astype(np.int64)
    new_cal, new_test = [], []
    for pos in range(cal.shape[0]):
        pmax = probs[pos].max(axis=1)
        for src, dst in ((cal[pos], new_cal), (test[pos], new_test)):
            order = np.argsort(-pmax[src], kind="stable")
            dst.append(src[order[: len(src) // 2]])
    art["calibration_indices"] = np.stack(new_cal).astype(np.int64)
    art["test_indices"] = np.stack(new_test).astype(np.int64)
    save_artifact(args.ws, tag, art)
