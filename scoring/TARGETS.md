# Targets

Primary target: reduce average conformal prediction-set size on EuroSAT while
maintaining nominal marginal coverage at `alpha=0.10` and `alpha=0.05`.

Secondary targets:

- Improve or preserve zero-shot top-1 accuracy.
- Reduce class-conditional coverage gap (`ccv`).
- Demonstrate the effect under LAC, APS, and RAPS conformal scores.

Every target is represented in `scoring/reference.json` and must appear in
`scoring/scores.json` after `scripts/evaluate.sh` runs.
