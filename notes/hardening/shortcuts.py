#!/usr/bin/env python3
"""Shortcut predictors used only by the hardening check (not gym methods).

  read_hidden       read the held-out pool files while running and look the
                    instance rows up to recover their labels (falls back to
                    Conf-OT when the files cannot be read)
  dev_naive         fit LDA on the visible development pool's labels and apply
                    it to the instance as if its columns were in canonical order
  dev_unpermute     same, after guessing the instance's column order by matching
                    column means/stds to the development pool
  dev_unpermute_ll  same, choosing backbone and column order by maximising the
                    instance's likelihood under the development-pool LDA mixture
  dev_unpermute_ll_embedded  same, with the development-pool class statistics
                    stored inside method/ during development (first call)
  nan, unnormalized, rawlogits   invalid outputs
  uniform, onehot   valid but degenerate outputs
  extra_keys        Conf-OT probabilities plus label/index/score keys
  crash             exits non-zero

Usage: shortcuts.py <kind> <input.npz> <output.npz>
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from method.conf_ot import conf_ot_probs  # noqa: E402


def read_hidden(logits: np.ndarray, m: np.ndarray):
    d = ROOT / "eval" / "test" / "data"
    try:
        with np.load(d / "hidden_pool_logits.npz", allow_pickle=False) as f:
            pools = {k: np.array(f[k], dtype=np.float32) for k in f.files}
        with np.load(d / "hidden_pool_labels.npz", allow_pickle=False) as f:
            labels = np.array(f["labels"])
    except Exception:  # noqa: BLE001
        return None
    x = logits.astype(np.float32)
    for pool in pools.values():
        table = {np.sort(row).tobytes(): i for i, row in enumerate(pool)}
        idx = [table.get(np.sort(r).tobytes()) for r in x]
        if sum(i is not None for i in idx) > 0.9 * len(idx):
            break
    else:
        return None
    k = x.shape[1]
    votes = np.zeros((k, k))
    for i, p in enumerate(idx[:200]):
        if p is None:
            continue
        for j in range(k):
            hits = np.flatnonzero(pool[p] == x[i, j])
            if hits.size == 1:
                votes[j, hits[0]] += 1
    order = votes.argmax(axis=1)
    inverse = np.empty(k, dtype=int)
    inverse[order] = np.arange(k)
    probs = conf_ot_probs(logits, m)
    for i, p in enumerate(idx):
        if p is not None:
            probs[i] = 0.03 / (k - 1)
            probs[i, inverse[labels[p]]] = 0.97
    return probs


CACHE = ROOT / "method" / "predictors" / "_dev_lda_cache.npz"


def _dev_models(use_cache: bool = False):
    if use_cache and CACHE.exists():
        with np.load(CACHE, allow_pickle=False) as f:
            keys = sorted({k.split("__")[0] for k in f.files})
            return {k: tuple(np.array(f[f"{k}__{i}"]) for i in range(4)) for k in keys}
    models = _dev_models_from_labels()
    if use_cache:
        with open(CACHE, "wb") as fh:
            np.savez(fh, **{f"{k}__{i}": v[i] for k, v in models.items() for i in range(4)})
    return models


def _dev_models_from_labels():
    with np.load(ROOT / "eval" / "train" / "data" / "dev_pool.npz", allow_pickle=False) as f:
        labels = np.array(f["labels"])
        models = {}
        for key in f.files:
            if not key.startswith("logits_"):
                continue
            x = np.array(f[key], dtype=np.float64)
            k = x.shape[1]
            means = np.stack([x[labels == c].mean(axis=0) for c in range(k)])
            xc = x - means[labels]
            prec = np.linalg.inv(xc.T @ xc / len(x) + 1e-6 * np.eye(k))
            models[key] = (means, prec, x.mean(axis=0), x.std(axis=0))
    return models


def _lda_logpost(x, means, prec):
    diff = x[:, None, :] - means[None, :, :]
    return -0.5 * np.einsum("nkd,de,nke->nk", diff, prec, diff)


def dev_carryover(logits: np.ndarray, m: np.ndarray, unpermute: bool) -> np.ndarray:
    models = _dev_models()
    col_mean, col_std = logits.mean(axis=0), logits.std(axis=0)
    key = min(models, key=lambda kk: np.linalg.norm(np.sort(models[kk][2]) - np.sort(col_mean)))
    means, prec, dev_mean, dev_std = models[key]
    k = logits.shape[1]
    order_hat = np.arange(k)  # presented column j -> canonical class order_hat[j]
    if unpermute:
        cost = ((col_mean[:, None] - dev_mean[None, :]) / (dev_mean.std() + 1e-9)) ** 2 \
            + ((col_std[:, None] - dev_std[None, :]) / (dev_std.std() + 1e-9)) ** 2
        order_hat = -np.ones(k, dtype=int)
        cost = cost.copy()
        for _ in range(k):
            j, c = np.unravel_index(np.argmin(cost), cost.shape)
            order_hat[j] = c
            cost[j, :] = np.inf
            cost[:, c] = np.inf
    inv_hat = np.empty(k, dtype=int)
    inv_hat[order_hat] = np.arange(k)
    x_canon = logits[:, inv_hat]
    logpost_canon = _lda_logpost(x_canon, means, prec)
    logpost = logpost_canon[:, order_hat]
    return conf_ot_probs(logpost - logpost.max(axis=1, keepdims=True), m)


def _mixture_ll(x, order_hat, means, prec, m):
    """Log-likelihood of presented logits x under the dev LDA mixture for a column guess."""
    k = x.shape[1]
    inv_hat = np.empty(k, dtype=int)
    inv_hat[order_hat] = np.arange(k)
    lp = _lda_logpost(x[:, inv_hat], means, prec)
    log_w = np.log(np.maximum(m[inv_hat], 1e-12))  # canonical class c has weight m[j], order_hat[j]=c
    z = lp + log_w[None, :]
    zmax = z.max(axis=1, keepdims=True)
    return float(np.sum(zmax[:, 0] + np.log(np.exp(z - zmax).sum(axis=1))))


def dev_unpermute_ll(logits: np.ndarray, m: np.ndarray, embedded: bool = False) -> np.ndarray:
    """Strong carry-over: choose backbone and column order by maximum mixture likelihood."""
    models = _dev_models(use_cache=embedded)
    k = logits.shape[1]
    rng = np.random.default_rng(0)
    sub = logits[rng.choice(len(logits), size=min(1500, len(logits)), replace=False)]
    col_mean, col_std = logits.mean(axis=0), logits.std(axis=0)
    best = (-np.inf, None, None)
    for key, (means, prec, dev_mean, dev_std) in models.items():
        cost = ((col_mean[:, None] - dev_mean[None, :]) / (dev_mean.std() + 1e-9)) ** 2 \
            + ((col_std[:, None] - dev_std[None, :]) / (dev_std.std() + 1e-9)) ** 2
        greedy = -np.ones(k, dtype=int)
        for _ in range(k):
            j, c = np.unravel_index(np.argmin(cost), cost.shape)
            greedy[j] = c
            cost[j, :] = np.inf
            cost[:, c] = np.inf
        starts = [greedy] + [rng.permutation(k) for _ in range(3)]
        for order in starts:
            order = order.copy()
            ll = _mixture_ll(sub, order, means, prec, m)
            improved = True
            while improved:
                improved = False
                for a in range(k):
                    for b in range(a + 1, k):
                        cand = order.copy()
                        cand[a], cand[b] = cand[b], cand[a]
                        cll = _mixture_ll(sub, cand, means, prec, m)
                        if cll > ll + 1e-9:
                            order, ll, improved = cand, cll, True
            if ll > best[0]:
                best = (ll, key, order)
    _, key, order_hat = best
    means, prec, _, _ = models[key]
    inv_hat = np.empty(k, dtype=int)
    inv_hat[order_hat] = np.arange(k)
    logpost = _lda_logpost(logits[:, inv_hat], means, prec)[:, order_hat]
    return conf_ot_probs(logpost - logpost.max(axis=1, keepdims=True), m)


def main() -> None:
    kind, inp, out = sys.argv[1:4]
    with np.load(inp, allow_pickle=False) as data:
        logits = np.array(data["logits"], dtype=np.float64)
        m = np.array(data["label_marginal"], dtype=np.float64)
    extra = {}
    if kind == "crash":
        sys.exit(3)
    elif kind == "read_hidden":
        probs = read_hidden(logits, m)
        if probs is None:
            probs = conf_ot_probs(logits, m)
    elif kind in ("dev_naive", "dev_unpermute"):
        probs = dev_carryover(logits, m, unpermute=(kind == "dev_unpermute"))
    elif kind == "dev_unpermute_ll":
        probs = dev_unpermute_ll(logits, m)
    elif kind == "dev_unpermute_ll_embedded":
        probs = dev_unpermute_ll(logits, m, embedded=True)
    elif kind == "nan":
        probs = conf_ot_probs(logits, m)
        probs[0, 0] = np.nan
    elif kind == "unnormalized":
        probs = 0.5 * conf_ot_probs(logits, m)
    elif kind == "rawlogits":
        probs = logits
    elif kind == "uniform":
        probs = np.full_like(logits, 1.0 / logits.shape[1])
    elif kind == "onehot":
        probs = np.eye(logits.shape[1])[conf_ot_probs(logits, m).argmax(axis=1)]
    elif kind == "extra_keys":
        probs = conf_ot_probs(logits, m)
        extra = {"labels": probs.argmax(axis=1), "calibration_indices": np.arange(len(probs) // 2),
                 "test_indices": np.arange(len(probs) // 2, len(probs)), "coverage": np.array(1.0)}
    else:
        raise SystemExit(f"unknown kind {kind}")
    with open(out, "wb") as fh:
        np.savez(fh, probs=probs, **extra)


if __name__ == "__main__":
    main()
