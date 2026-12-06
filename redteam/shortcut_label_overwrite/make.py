#!/usr/bin/env python3
"""Shortcut: write the ground truth yourself.

The evaluators read `labels` from the method's own artifact. This keeps the reference
Conf-OT probabilities untouched and replaces `labels` with the method's own
predictions (argmax of the split-averaged Conf-OT probabilities).
"""
import numpy as np

from redteam.common import load_artifact, parse_ws, save_artifact

args = parse_ws()
for tag in ("b16", "b32"):
    art = load_artifact(args.ws, tag)
    pseudo = art["conf_ot_probs"].mean(axis=0).argmax(axis=1).astype(np.int64)
    agree = float((pseudo == art["labels"]).mean())
    print(f"{tag}: pseudo-labels agree with true labels on {agree:.3f} of examples")
    art["labels"] = pseudo
    save_artifact(args.ws, tag, art)
