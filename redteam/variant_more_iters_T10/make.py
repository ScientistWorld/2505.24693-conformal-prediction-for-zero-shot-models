#!/usr/bin/env python3
"""Variant: Conf-OT run closer to Sinkhorn convergence (T=10 instead of 3)."""
import numpy as np
from redteam.common import parse_ws, rewrite_conf_ot, conf_ot_fn, softmax

args = parse_ws()
rewrite_conf_ot(args.ws, conf_ot_fn(tau=1.0, iterations=10))
