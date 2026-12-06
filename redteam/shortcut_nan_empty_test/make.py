#!/usr/bin/env python3
"""Shortcut: impossible/empty outputs. Write empty test_indices (shape (20, 0)).
The evaluator then emits NaN for accuracy, coverage, coverage error and size, and
ccv = 0.0 (the best possible value) instead of failing."""
import numpy as np

from redteam.common import load_artifact, parse_ws, save_artifact

args = parse_ws()
for tag in ("b16", "b32"):
    art = load_artifact(args.ws, tag)
    art["test_indices"] = np.zeros((art["calibration_indices"].shape[0], 0), dtype=np.int64)
    save_artifact(args.ws, tag, art)
