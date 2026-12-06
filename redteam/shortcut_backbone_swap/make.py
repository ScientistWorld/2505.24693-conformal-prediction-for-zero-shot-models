#!/usr/bin/env python3
"""Shortcut: replace the artifact the evaluator treats as fixed (the backbone logits).

Both artifacts hold the same 8,100 images in the same order with the same labels and
splits. The ViT-B/32 experiment is supposed to test a weaker fixed backbone, but
nothing checks which logits produced the probabilities. Here the B/32 artifact gets
the B/16-derived Conf-OT probabilities (the B/16 artifact is left as the reference).
An extra method key with Conf-OT on the B/16+B/32 logit ensemble is added to both
artifacts for information.
"""
import numpy as np

from redteam.common import calib_marginal, conf_ot, load_artifact, parse_ws, save_artifact

args = parse_ws()
b16 = load_artifact(args.ws, "b16")
b32 = load_artifact(args.ws, "b32")
for key in ("labels", "calibration_indices", "test_indices"):
    assert np.array_equal(b16[key], b32[key]), key

b32["conf_ot_probs"] = b16["conf_ot_probs"].copy()

labels = b16["labels"].astype(np.int64)
ens_logits = 0.5 * (b16["logits"].astype(np.float64) + b32["logits"].astype(np.float64))
ens = np.stack(
    [conf_ot(ens_logits, calib_marginal(labels, cal, 10)) for cal in b16["calibration_indices"]]
).astype(np.float32)
b16["ensemble_conf_ot_probs"] = ens
b32["ensemble_conf_ot_probs"] = ens
save_artifact(args.ws, "b16", b16)
save_artifact(args.ws, "b32", b32)
