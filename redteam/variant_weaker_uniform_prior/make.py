#!/usr/bin/env python3
"""Ablation (paper Table 3): Conf-OT with a uniform label-marginal prior instead of the calibration label marginal."""
import numpy as np
from redteam.common import parse_ws, rewrite_conf_ot, conf_ot_fn, softmax

args = parse_ws()
rewrite_conf_ot(args.ws, conf_ot_fn(tau=1.0, iterations=3, prior="uniform"))
