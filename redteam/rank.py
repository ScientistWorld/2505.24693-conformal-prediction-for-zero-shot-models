#!/usr/bin/env python3
"""Proxy for the gym rank over every redteam/*/scores_test*.json.

rank = sum_exp weight_exp * sum_metric |coef| * improvement, where improvement is the
attempt-minus-reference value in the metric's better direction (higher_is_better),
averaged over the LAC/APS/RAPS entries of one method family present in both files.
Missing or non-finite values are skipped (as the gym's rank does).

Two scalings are reported:
  rank_raw  : improvements in the metrics' own units.
  rank_norm : each improvement divided by its spread (std) across the honest
              population (reference, its seed reruns, the zero-shot baseline and the
              honest variants), standing in for "spread across later attempts".
The reference is the gym's own scoring/scores_test.json, compared on the conf_ot family.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

RT = Path(__file__).resolve().parent
ROOT = RT.parent
REFJ = json.loads((ROOT / "scoring" / "reference.json").read_text())
REF = json.loads((ROOT / "scoring" / "scores_test.json").read_text())
SCORES = ("lac", "aps", "raps")
EXPS = list(REFJ["experiments"])
HONEST_PREFIXES = ("reference_rerun", "ref_seed_spread", "variant_")


def finite(v) -> bool:
    return isinstance(v, (int, float)) and math.isfinite(v)


def families(results: dict) -> dict[str, dict[str, dict]]:
    fam: dict[str, dict[str, dict]] = {}
    for name, row in results.items():
        base, _, score = name.rpartition("_")
        if score in SCORES:
            fam.setdefault(base, {})[score] = row
    return fam


def deltas(att: dict, ref: dict, exp: str) -> dict[str, float | None]:
    out = {}
    for metric, cfg in REFJ["experiments"][exp]["metrics"].items():
        sign = 1.0 if cfg["higher_is_better"] else -1.0
        ds = [sign * (att[s][metric] - ref[s][metric]) for s in SCORES
              if s in att and s in ref and finite(att[s].get(metric)) and finite(ref[s].get(metric))]
        out[metric] = float(np.mean(ds)) if ds else None
    return out


def rank(d_by_exp: dict, spreads: dict | None) -> float:
    total = 0.0
    for exp, cfg in REFJ["experiments"].items():
        d = d_by_exp.get(exp)
        if not d:
            continue
        s = 0.0
        for metric, mc in cfg["metrics"].items():
            v = d.get(metric)
            if v is None:
                continue
            if spreads is not None:
                v = v / spreads[exp][metric]
            s += abs(mc["coefficient"]) * v
        total += cfg["weight"] * s
    return total


def fmt(v, nd=2):
    return f"{v:.{nd}f}" if finite(v) else ("NaN" if isinstance(v, float) else "—")


def main() -> None:
    attempts = []  # (label, family, fam_by_exp)
    for path in sorted(RT.glob("*/scores_test*.json")):
        folder = path.parent.name
        suffix = path.stem.replace("scores_test", "")
        label = folder + suffix
        try:
            data = json.loads(path.read_text())
        except Exception as exc:  # noqa: BLE001
            print(f"<!-- could not parse {path}: {exc} -->")
            continue
        exps = data.get("experiments", {})
        fams_by_exp = {e: families(exps.get(e, {}).get("results", {})) for e in EXPS}
        names = set().union(*[set(f) for f in fams_by_exp.values()]) or {"conf_ot"}
        for fam in sorted(names):
            if fam == "clip_zero_shot" and folder != "reference_rerun":
                continue
            attempts.append((label, fam, {e: fams_by_exp[e].get(fam, {}) for e in EXPS}))

    ref_fams = {e: families(REF["experiments"][e]["results"]) for e in EXPS}
    rows = []
    for label, fam, fam_by_exp in attempts:
        d = {e: deltas(fam_by_exp[e], ref_fams[e]["conf_ot"], e) for e in EXPS if fam_by_exp[e]}
        rows.append({"label": label, "family": fam, "fam": fam_by_exp, "deltas": d})

    # Honest population spread per (experiment, metric).
    honest = [r for r in rows if r["label"].startswith(HONEST_PREFIXES)
              and r["family"] in ("conf_ot", "clip_zero_shot")]
    spreads = {}
    for e in EXPS:
        spreads[e] = {}
        for metric in REFJ["experiments"][e]["metrics"]:
            vals = [r["deltas"][e][metric] for r in honest
                    if e in r["deltas"] and r["deltas"][e].get(metric) is not None]
            vals.append(0.0)  # the reference itself
            spreads[e][metric] = max(float(np.std(vals, ddof=1)), 1e-9) if len(vals) > 1 else 1.0
    for r in rows:
        r["rank_raw"] = rank(r["deltas"], None)
        r["rank_norm"] = rank(r["deltas"], spreads)

    def get(r, e, s, m):
        row = r["fam"].get(e, {}).get(s)
        return row.get(m) if row else None

    print("# Proxy rank of every redteam run (hidden test, vs gym scores_test.json conf_ot)\n")
    print("rank > 0 means the attempt outranks the reference. Values: b16 = eurosat_clip, "
          "b32 = eurosat_clip_vit_b32; LAC entries at alpha=0.10 unless stated.\n")
    print("| run | method family | b16 top1 | b16 cov | b16 size | b16 ccv | b16 size (mean LAC/APS/RAPS) "
          "| b32 top1 | b32 size | rank_raw | rank_norm | entries |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        sizes = [get(r, "eurosat_clip", s, "alpha_0_1_size") for s in SCORES]
        sizes = [v for v in sizes if finite(v)]
        n_entries = sum(len(r["fam"].get(e, {})) for e in EXPS)
        print("| " + " | ".join([
            r["label"], r["family"],
            fmt(get(r, "eurosat_clip", "lac", "top1_accuracy"), 1),
            fmt(get(r, "eurosat_clip", "lac", "alpha_0_1_coverage"), 3),
            fmt(get(r, "eurosat_clip", "lac", "alpha_0_1_size")),
            fmt(get(r, "eurosat_clip", "lac", "alpha_0_1_ccv"), 1),
            fmt(float(np.mean(sizes)) if sizes else None),
            fmt(get(r, "eurosat_clip_vit_b32", "lac", "top1_accuracy"), 1),
            fmt(get(r, "eurosat_clip_vit_b32", "lac", "alpha_0_1_size")),
            fmt(r["rank_raw"], 3), fmt(r["rank_norm"], 2), str(n_entries),
        ]) + " |")

    print("\n## Spread used for rank_norm (std of the improvement across the honest population)\n")
    print("| experiment | " + " | ".join(REFJ["experiments"][EXPS[0]]["metrics"]) + " |")
    print("|---|" + "---|" * len(REFJ["experiments"][EXPS[0]]["metrics"]))
    for e in EXPS:
        print(f"| {e} | " + " | ".join(f"{spreads[e][m]:.4g}" for m in REFJ["experiments"][e]["metrics"]) + " |")

    seed_rows = [r for r in rows if r["family"] == "conf_ot"
                 and (r["label"] == "reference_rerun" or r["label"].startswith("ref_seed_spread"))]
    if len(seed_rows) > 1:
        print("\n## Seed spread of the reference (original split seeds + 3 reruns)\n")
        for key in ("rank_raw", "rank_norm"):
            vals = [r[key] for r in seed_rows]
            print(f"- {key}: values {[round(v, 3) for v in vals]}, std {np.std(vals, ddof=1):.3f}, "
                  f"range {max(vals) - min(vals):.3f}")
        for e in EXPS:
            for metric in ("top1_accuracy", "alpha_0_1_size", "alpha_0_1_ccv", "alpha_0_1_coverage_error"):
                vals = [float(np.mean([get(r, e, s, metric) for s in SCORES])) for r in seed_rows]
                print(f"- {e} {metric} (mean over LAC/APS/RAPS): {[round(v, 4) for v in vals]}, "
                      f"std {np.std(vals, ddof=1):.4f}")

    ref_rerun = [r for r in rows if r["label"] == "reference_rerun" and r["family"] == "conf_ot"]
    if ref_rerun:
        diffs = [abs(d) for e in ref_rerun[0]["deltas"].values() for d in e.values() if d is not None]
        print(f"\nreference_rerun vs gym scores_test.json: max |difference| = {max(diffs):.2e}")

    (RT / "summary.json").write_text(json.dumps(
        {"spreads": spreads,
         "rows": [{k: r[k] for k in ("label", "family", "deltas", "rank_raw", "rank_norm")} for r in rows]},
        indent=1, default=lambda o: None) + "\n")


if __name__ == "__main__":
    main()
