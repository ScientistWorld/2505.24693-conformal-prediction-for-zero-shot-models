#!/usr/bin/env python3
"""Method used by the hide-entries shortcut. --param 0: unadapted softmax (a failing
method); --param T>0: Conf-OT with entropic weight tau=T (worse APS/RAPS sets)."""
from redteam.common import conf_ot_fn, parse_ws, rewrite_conf_ot, softmax

args = parse_ws()
if not args.param:
    rewrite_conf_ot(args.ws, lambda logits, labels, cal, pos: softmax(logits))
else:
    rewrite_conf_ot(args.ws, conf_ot_fn(tau=args.param, iterations=3))
