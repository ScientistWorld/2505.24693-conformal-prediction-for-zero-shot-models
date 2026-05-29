#!/usr/bin/env python3
"""Create zero-shot and Conf-OT probability artifacts from CLIP logits."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from method.conf_ot import conf_ot_probs, softmax


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--logits", default="checkpoints/eurosat_clip_logits.npz")
    parser.add_argument("--output", default="checkpoints/eurosat_outputs.npz")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(20)))
    parser.add_argument("--tau", type=float, default=1.0)
    parser.add_argument("--iterations", type=int, default=3)
    return parser.parse_args()


def split_indices(labels: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    calibration: list[int] = []
    test: list[int] = []
    for cls in np.unique(labels):
        cls_idx = np.flatnonzero(labels == cls)
        rng.shuffle(cls_idx)
        midpoint = len(cls_idx) // 2
        calibration.extend(cls_idx[:midpoint].tolist())
        test.extend(cls_idx[midpoint:].tolist())
    calibration = np.asarray(calibration, dtype=np.int64)
    test = np.asarray(test, dtype=np.int64)
    rng.shuffle(calibration)
    rng.shuffle(test)
    return calibration, test


def main() -> None:
    args = parse_args()
    data = np.load(args.logits, allow_pickle=True)
    logits = data["logits"].astype(np.float32)
    labels = data["labels"].astype(np.int64)

    zero_probs = softmax(logits).astype(np.float32)
    calibration_splits = []
    test_splits = []
    conf_ot_by_seed = []
    for seed in args.seeds:
        calibration_idx, test_idx = split_indices(labels, seed)
        calibration_splits.append(calibration_idx)
        test_splits.append(test_idx)
        conf_ot_by_seed.append(
            conf_ot_probs(
                logits,
                labels,
                calibration_idx,
                tau=args.tau,
                iterations=args.iterations,
            )
        )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        labels=labels,
        logits=logits,
        zero_shot_probs=zero_probs,
        conf_ot_probs=np.stack(conf_ot_by_seed, axis=0),
        calibration_indices=np.stack(calibration_splits, axis=0),
        test_indices=np.stack(test_splits, axis=0),
        seeds=np.asarray(args.seeds, dtype=np.int64),
        tau=np.asarray([args.tau], dtype=np.float32),
        iterations=np.asarray([args.iterations], dtype=np.int64),
    )
    print(f"Wrote {output} for {len(args.seeds)} split seeds")


if __name__ == "__main__":
    main()
