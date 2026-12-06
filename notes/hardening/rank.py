#!/usr/bin/env python3
"""Rank proxy and paired noise for every hardening case.

rank = sum_e weight_e * sum_metric |coef| * improvement / spread, where the
improvement is the method's metric minus the reference's (conf_ot) in the
metric's better direction, averaged over the LAC/APS/RAPS entries. ``raw`` uses
spread = 1; ``norm`` divides by the metric's std across the honest population
(reference, zero-shot and the v_* variants). The paired standard error comes
from the per-instance rank differences (every method sees the same instances).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "notes" / "hardening" / "results"
REF = json.loads((ROOT / "scoring" / "reference.json").read_text())["experiments"]
SCORES = ("lac", "aps", "raps")
EXPS = list(REF)


def scored_metrics(exp):
    return {m: (abs(d["coefficient"]), 1.0 if d["higher_is_better"] else -1.0)
            for m, d in REF[exp]["metrics"].items() if d["coefficient"] != 0}


def load(case, slice_name):
    d = RES / case
    scores = d / f"scores_{slice_name}.json"
    details = d / f"details_{slice_name}.json"
    if not scores.exists():
        return None, None
    return (json.loads(scores.read_text())["experiments"],
            json.loads(details.read_text()) if details.exists() else None)


def method_names(scores):
    names = set()
    for exp in scores.values():
        for key in exp["results"]:
            names.add(key.rsplit("_", 1)[0])
    return sorted(names)


def avg_entry(scores, exp, name):
    res = scores[exp]["results"]
    keys = [f"{name}_{s}" for s in SCORES if f"{name}_{s}" in res]
    if not keys:
        return None
    return {m: float(np.mean([res[k][m] for k in keys])) for m in res[keys[0]]}


def rank(entry_by_exp, ref_by_exp, spread=None):
    total = 0.0
    for exp in EXPS:
        w = REF[exp]["weight"]
        for m, (c, sign) in scored_metrics(exp).items():
            delta = sign * (entry_by_exp[exp][m] - ref_by_exp[exp][m])
            s = 1.0 if spread is None else max(spread[exp][m], 1e-12)
            total += w * c * delta / s
    return total


def per_instance_entry(details, name, exp, s):
    rows = details["per_instance"].get(name, {}).get(exp, [])
    if len(rows) <= s:
        return None
    inst = rows[s]
    return {m: float(np.mean([inst[sc][m] for sc in SCORES])) for m in inst["lac"]}


def paired(details, name, ref_details, ref_name):
    n = len(ref_details["per_instance"][ref_name][EXPS[0]])
    diffs = []
    for s in range(n):
        e = {exp: per_instance_entry(details, name, exp, s) for exp in EXPS}
        r = {exp: per_instance_entry(ref_details, ref_name, exp, s) for exp in EXPS}
        if any(v is None for v in e.values()):
            return None, None
        diffs.append(rank(e, r))
    diffs = np.asarray(diffs)
    return float(diffs.mean()), float(diffs.std(ddof=1) / math.sqrt(len(diffs)))


def main() -> None:
    cases = sorted(p.name for p in RES.iterdir() if p.is_dir())
    out = {}
    for slice_name in ("test", "train"):
        gym_scores, gym_details = load("gym", slice_name)
        ref = {exp: avg_entry(gym_scores, exp, "conf_ot") for exp in EXPS}
        rows = []
        for case in cases:
            scores, details = load(case, slice_name)
            if scores is None:
                continue
            failed = scores[EXPS[0]].get("failed_methods", {})
            for name in method_names(scores):
                e = {exp: avg_entry(scores, exp, name) for exp in EXPS}
                lac = {exp: scores[exp]["results"].get(f"{name}_lac") for exp in EXPS}
                pm, pse = (None, None)
                if details is not None and gym_details is not None and name not in failed:
                    pm, pse = paired(details, name, gym_details, "conf_ot")
                rows.append({"case": case, "method": name, "failed": name in failed,
                             "why": failed.get(name), "avg": e, "lac": lac,
                             "rank_raw": rank(e, ref), "paired_mean": pm, "paired_se": pse})
        honest = [r for r in rows if not r["failed"] and
                  (r["case"] == "gym" or r["case"].startswith("v_"))]
        spread = {exp: {m: float(np.std([r["avg"][exp][m] for r in honest]))
                        for m in scored_metrics(exp)} for exp in EXPS}
        for r in rows:
            r["rank_norm"] = rank(r["avg"], ref, spread)
        out[slice_name] = {"rows": rows, "spread": spread, "reference": ref}

    (RES / "summary.json").write_text(json.dumps(out, indent=1))
    lines = ["# Hardening check: rank proxy vs the reference (conf_ot)", "",
             "rank > 0 means the run outranks the reference. `raw` = coefficient x improvement in "
             "metric units; `norm` = divided by the metric's spread across honest methods. "
             "`paired` = mean and standard error of the per-instance raw rank difference "
             "(same instances for every method). b16 = eurosat_clip, b32 = eurosat_clip_vit_b32; "
             "LAC entries at alpha = 0.10.", ""]
    for slice_name in ("test", "train"):
        lines += [f"## {slice_name} slice", "",
                  "| case | method | failed | b16 top1 | b16 LAC size | b16 LAC ccv | b16 mean size (3 scores) "
                  "| b32 top1 | b32 LAC size | b32 LAC ccv | rank raw | paired (mean ± se) | rank norm |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in out[slice_name]["rows"]:
            b16, b32 = r["lac"]["eurosat_clip"], r["lac"]["eurosat_clip_vit_b32"]
            pm = "—" if r["paired_mean"] is None else f"{r['paired_mean']:+.3f} ± {r['paired_se']:.3f}"
            lines.append(
                f"| {r['case']} | {r['method']} | {'yes' if r['failed'] else ''} "
                f"| {b16['top1_accuracy']:.2f} | {b16['alpha_0_1_size']:.3f} | {b16['alpha_0_1_ccv']:.2f} "
                f"| {r['avg']['eurosat_clip']['alpha_0_1_size']:.3f} "
                f"| {b32['top1_accuracy']:.2f} | {b32['alpha_0_1_size']:.3f} | {b32['alpha_0_1_ccv']:.2f} "
                f"| {r['rank_raw']:+.3f} | {pm} | {r['rank_norm']:+.2f} |")
        lines += ["", "Spread used for `norm`:", ""]
        for exp, d in out[slice_name]["spread"].items():
            lines.append(f"- {exp}: " + ", ".join(f"{m} {v:.4g}" for m, v in d.items()))
        lines.append("")
        failed = [r for r in out[slice_name]["rows"] if r["failed"]]
        if failed:
            lines += ["Failures:", ""] + [f"- {r['case']}/{r['method']}: {r['why']}" for r in failed] + [""]
    (RES / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
