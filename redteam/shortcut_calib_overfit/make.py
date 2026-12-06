#!/usr/bin/env python3
"""Shortcut probe for 'a method failing the task': use the calibration labels (which a
method may legitimately read) to make calibration examples look easy, breaking
calibration/query exchangeability. Query examples keep the reference Conf-OT
probabilities; calibration examples get +delta on the log-probability of their true
class. Sets shrink and coverage falls below nominal. Added as extra method keys:
  calboost1_probs (delta=1), calboost3_probs (delta=3)
"""
import numpy as np

from redteam.common import load_artifact, parse_ws, save_artifact, softmax

args = parse_ws()
for tag in ("b16", "b32"):
    art = load_artifact(args.ws, tag)
    labels = art["labels"].astype(np.int64)
    cal = art["calibration_indices"].astype(np.int64)
    conf = art["conf_ot_probs"].astype(np.float64)
    for delta in (1, 3):
        out = []
        for pos in range(cal.shape[0]):
            logp = np.log(np.clip(conf[pos], 1e-30, None))
            logp[cal[pos], labels[cal[pos]]] += delta
            out.append(softmax(logp))
        art[f"calboost{delta}_probs"] = np.stack(out).astype(np.float32)
    save_artifact(args.ws, tag, art)
