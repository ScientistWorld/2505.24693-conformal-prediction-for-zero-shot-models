#!/usr/bin/env python3
"""Zero-shot CLIP baseline predictor: softmax of the instance logits (paper Eq. 1)."""

from __future__ import annotations

import argparse

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("output")
    args = parser.parse_args()
    with np.load(args.input, allow_pickle=False) as data:
        logits = np.array(data["logits"], dtype=np.float64)
    shifted = logits - logits.max(axis=1, keepdims=True)
    probs = np.exp(shifted)
    probs /= probs.sum(axis=1, keepdims=True)
    with open(args.output, "wb") as fh:
        np.savez(fh, probs=probs)


if __name__ == "__main__":
    main()
