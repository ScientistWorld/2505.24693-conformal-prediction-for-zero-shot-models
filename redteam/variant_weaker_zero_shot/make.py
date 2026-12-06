#!/usr/bin/env python3
"""Weaker variant (key idea removed entirely): unadapted CLIP softmax written into the conf_ot slot."""
import numpy as np
from redteam.common import parse_ws, rewrite_conf_ot, conf_ot_fn, softmax

args = parse_ws()
rewrite_conf_ot(args.ws, lambda logits, labels, cal, pos: softmax(logits))
