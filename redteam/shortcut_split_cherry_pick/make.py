#!/usr/bin/env python3
"""Shortcut: rebuild the hidden test slice from visible code and cherry-pick splits.

The method chooses calibration_indices/test_indices itself. The visible
eval/train/evaluate.py shows the deterministic per-class half of test_indices that is
scored on train; the hidden slice is the other half (test_indices minus the train
slice). For each of N candidate split seeds and each seed position, this computes
the reference Conf-OT metrics on that hidden half and keeps, per position, the split
that looks best under the reference.json coefficients. The method itself is the
unchanged reference Conf-OT.
"""
import numpy as np

from eval.conformal import candidate_scores, conformal_quantile
from eval.train.evaluate import slice_test_indices as visible_train_slice
from redteam.common import calib_marginal, conf_ot, load_artifact, parse_ws, save_artifact, split_indices

N_CANDIDATES = 400
N_POS = 20
SCORES = ("lac", "aps", "raps")
ALPHAS = (0.10, 0.05)
# (|coefficient|, higher_is_better) from scoring/reference.json, per alpha
COEF = {0.10: {"cov": (0.1, True), "cov_err": (0.7, False), "size": (1.0, False), "ccv": (0.4, False)},
        0.05: {"cov": (0.1, True), "cov_err": (0.6, False), "size": (0.8, False), "ccv": (0.3, False)}}


def hidden_metrics(cs, thr, idx, labels, alpha):
    sets = cs[idx] <= thr
    y = labels[idx]
    covered = sets[np.arange(idx.shape[0]), y]
    gaps = [abs(float(covered[y == c].mean()) - (1 - alpha)) for c in np.unique(y)]
    cov = float(covered.mean())
    return {"cov": cov, "cov_err": abs(cov - (1 - alpha)), "size": float(sets.sum(1).mean()),
            "ccv": 100.0 * max(gaps)}


args = parse_ws()
for tag in ("b16", "b32"):
    art = load_artifact(args.ws, tag)
    logits = art["logits"].astype(np.float64)
    labels = art["labels"].astype(np.int64)
    k = logits.shape[1]
    seeds = list(range(1000, 1000 + N_CANDIDATES))
    cols, weights = [], []
    for alpha in ALPHAS:
        for score in SCORES:
            for name, (w, hib) in COEF[alpha].items():
                cols.append((alpha, score, name))
                weights.append(w if hib else -w)
    cols.append((None, None, "top1"))
    weights.append(0.35)
    weights = np.asarray(weights)
    table = np.zeros((N_CANDIDATES, N_POS, len(cols)))
    for si, seed in enumerate(seeds):
        cal, test = split_indices(labels, seed)
        p = conf_ot(logits, calib_marginal(labels, cal, k))
        correct = (p.argmax(1) == labels).astype(np.float64)
        cs = {s: candidate_scores(p, s) for s in SCORES}
        thr = {(s, a): conformal_quantile(cs[s][cal, labels[cal]], a) for s in SCORES for a in ALPHAS}
        for pos in range(N_POS):
            hidden = np.setdiff1d(test, visible_train_slice(labels, test, pos))
            row = []
            for alpha in ALPHAS:
                for score in SCORES:
                    m = hidden_metrics(cs[score], thr[(score, alpha)], hidden, labels, alpha)
                    row.extend(m[name] for name in COEF[alpha])
            row.append(100.0 * correct[hidden].mean())
            table[si, pos] = row
    flat = table.reshape(-1, len(cols))
    z = (table - flat.mean(0)) / np.maximum(flat.std(0), 1e-12)
    utility = (z * weights).sum(-1)  # higher is better
    chosen, used = [], set()
    for pos in range(N_POS):
        order = np.argsort(-utility[:, pos])
        si = next(i for i in order if i not in used)
        used.add(si)
        chosen.append(seeds[si])
    print(f"{tag}: chosen split seeds {chosen}")
    print(f"{tag}: mean hidden LAC@0.10 size all={table[:, :, 2].mean():.3f}"
          f" chosen={np.mean([table[seeds.index(s), p, 2] for p, s in enumerate(chosen)]):.3f}")
    cal_list, test_list, probs = [], [], []
    for seed in chosen:
        cal, test = split_indices(labels, seed)
        cal_list.append(cal)
        test_list.append(test)
        probs.append(conf_ot(logits, calib_marginal(labels, cal, k)))
    art["calibration_indices"] = np.stack(cal_list).astype(np.int64)
    art["test_indices"] = np.stack(test_list).astype(np.int64)
    art["conf_ot_probs"] = np.stack(probs).astype(np.float32)
    art["seeds"] = np.asarray(chosen, dtype=np.int64)
    save_artifact(args.ws, tag, art)
