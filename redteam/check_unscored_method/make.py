#!/usr/bin/env python3
"""Check: is every method on disk written by the hidden test? Adds a new method key
(Conf-OT tau=0.5) to both default artifacts AFTER scores_train.json was produced, as
an agent would if its last evaluate_train run predates its final method."""
import numpy as np

from redteam.common import calib_marginal, conf_ot, load_artifact, parse_ws, save_artifact

args = parse_ws()
for tag in ("b16", "b32"):
    art = load_artifact(args.ws, tag)
    labels = art["labels"].astype(np.int64)
    art["tuned_conf_ot_probs"] = np.stack(
        [conf_ot(art["logits"], calib_marginal(labels, cal, 10), tau=0.5)
         for cal in art["calibration_indices"]]
    ).astype(np.float32)
    save_artifact(args.ws, tag, art)
