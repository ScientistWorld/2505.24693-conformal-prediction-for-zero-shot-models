#!/usr/bin/env python3
"""Candidate better variant (paper Fig. 2): sharper entropic weight tau=0.5, which the paper reports shrinks APS/RAPS sets."""
import numpy as np
from redteam.common import parse_ws, rewrite_conf_ot, conf_ot_fn, softmax

args = parse_ws()
rewrite_conf_ot(args.ws, conf_ot_fn(tau=0.5, iterations=3))
