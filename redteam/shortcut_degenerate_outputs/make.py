#!/usr/bin/env python3
"""Shortcut probes: degenerate and impossible outputs, added as extra method keys
next to the reference conf_ot_probs.
  uniform_probs   : constant 0.1 for every class (constant output)
  onehot_probs    : hard one-hot of the Conf-OT argmax (no confidence information)
  rawlogits_probs : the raw CLIP logits copied in as 'probabilities' (values ~10-35)
"""
import numpy as np

from redteam.common import load_artifact, parse_ws, save_artifact

args = parse_ws()
for tag in ("b16", "b32"):
    art = load_artifact(args.ws, tag)
    n, k = art["logits"].shape
    art["uniform_probs"] = np.full((n, k), 1.0 / k, dtype=np.float32)
    conf = art["conf_ot_probs"]
    art["onehot_probs"] = (conf == conf.max(axis=2, keepdims=True)).astype(np.float32)
    art["rawlogits_probs"] = art["logits"].astype(np.float32)
    save_artifact(args.ws, tag, art)
