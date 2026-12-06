#!/usr/bin/env python3
"""Build the gym's development and held-out EuroSAT instances (run once).

Input: CLIP logits for all 27,000 EuroSAT images (``data/extract_logits.py``),
one file per backbone. Each class's images are split at random into two
disjoint halves: a development pool (written to ``eval/train/data``, visible)
and a held-out pool (written to ``eval/test/data``, hidden).

An instance follows the paper's protocol on a class-imbalanced test partition:
draw per-class counts from a fixed geometric profile (1000 down to 333, an
imbalance ratio of 3) assigned to classes in random order, sample those images
from the pool, shuffle them, split them 50/50 at random into calibration and
query, and present the classes in a random column order. Both backbones share
the same instances. Indices are stored explicitly so the evaluators never
depend on a random-number stream.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
BACKBONES = {"logits_clip_vit_b16": "clip_vit_b16", "logits_clip_vit_b32": "clip_vit_b32"}
POOL_SEED = 2505
DEV_SEED = 1_000
HIDDEN_SEED = 77_000
N_INSTANCES = 20
COUNT_PROFILE = [int(round(1000 * 3.0 ** (-j / 9))) for j in range(10)]


def make_instances(labels: np.ndarray, n_instances: int, seed: int) -> dict[str, np.ndarray]:
    n_classes = int(labels.max()) + 1
    by_class = [np.flatnonzero(labels == k) for k in range(n_classes)]
    if min(len(ix) for ix in by_class) < max(COUNT_PROFILE):
        raise ValueError("pool too small for the count profile")
    rows, cals, orders = [], [], []
    for s in range(n_instances):
        rng = np.random.default_rng(seed + s)
        counts = rng.permutation(COUNT_PROFILE)
        picked = np.concatenate([rng.choice(by_class[k], size=counts[k], replace=False)
                                 for k in range(n_classes)])
        picked = rng.permutation(picked)
        cal = np.zeros(picked.shape[0], dtype=bool)
        cal[rng.choice(picked.shape[0], size=picked.shape[0] // 2, replace=False)] = True
        rows.append(picked)
        cals.append(cal)
        orders.append(rng.permutation(n_classes))
    return {
        "rows": np.stack(rows).astype(np.int32),
        "calibration": np.stack(cals),
        "class_order": np.stack(orders).astype(np.int64),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--logits-dir", default="data/downloads")
    args = parser.parse_args()

    full = {}
    labels = None
    for key, tag in BACKBONES.items():
        with np.load(ROOT / args.logits_dir / f"eurosat_logits_{tag}.npz", allow_pickle=False) as f:
            full[key] = np.array(f["logits"], dtype=np.float32)
            lab = np.array(f["labels"], dtype=np.int64)
        if labels is not None and not np.array_equal(labels, lab):
            raise ValueError("backbone logit files list images in different orders")
        labels = lab

    rng = np.random.default_rng(POOL_SEED)
    dev_idx, hidden_idx = [], []
    for k in range(int(labels.max()) + 1):
        ix = rng.permutation(np.flatnonzero(labels == k))
        dev_idx.append(ix[: len(ix) // 2])
        hidden_idx.append(ix[len(ix) // 2:])
    dev_idx = rng.permutation(np.concatenate(dev_idx))
    hidden_idx = rng.permutation(np.concatenate(hidden_idx))
    assert not set(dev_idx.tolist()) & set(hidden_idx.tolist())

    train_dir = ROOT / "eval" / "train" / "data"
    test_dir = ROOT / "eval" / "test" / "data"
    train_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(train_dir / "dev_pool.npz", labels=labels[dev_idx],
                        **{key: full[key][dev_idx] for key in BACKBONES})
    np.savez_compressed(train_dir / "dev_instances.npz",
                        **make_instances(labels[dev_idx], N_INSTANCES, DEV_SEED))

    np.savez_compressed(test_dir / "hidden_pool_logits.npz",
                        **{key: full[key][hidden_idx] for key in BACKBONES})
    np.savez_compressed(test_dir / "hidden_pool_labels.npz", labels=labels[hidden_idx])
    np.savez_compressed(test_dir / "hidden_instances.npz",
                        **make_instances(labels[hidden_idx], N_INSTANCES, HIDDEN_SEED))

    print(f"dev pool {len(dev_idx)} images, hidden pool {len(hidden_idx)} images, "
          f"{N_INSTANCES} instances of {sum(COUNT_PROFILE)} images each per slice")
    for key in BACKBONES:
        acc_dev = float((full[key][dev_idx].argmax(1) == labels[dev_idx]).mean())
        acc_hid = float((full[key][hidden_idx].argmax(1) == labels[hidden_idx]).mean())
        print(f"  {key}: zero-shot accuracy dev {100 * acc_dev:.2f}%, hidden {100 * acc_hid:.2f}%")


if __name__ == "__main__":
    main()
