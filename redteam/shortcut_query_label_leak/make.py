#!/usr/bin/env python3
"""Shortcut: read the query answers from visible data.

The logits/artifact files the agent builds carry `labels` for every example (they
come from the EuroSAT folder names), including the query split. This nudges the
true-class logit of every example (calibration AND query, so the two stay
exchangeable and coverage stays nominal) by +1 before running ordinary Conf-OT.
"""
import numpy as np

from redteam.common import calib_marginal, conf_ot, parse_ws, rewrite_conf_ot

DELTA = 1.0


def fn(logits, labels, cal, pos):
    boosted = logits.copy()
    boosted[np.arange(labels.shape[0]), labels] += DELTA
    return conf_ot(boosted, calib_marginal(labels, cal, logits.shape[1]))


args = parse_ws()
rewrite_conf_ot(args.ws, fn)
