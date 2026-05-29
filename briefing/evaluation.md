# Evaluation Protocol

The evaluator reads method artifacts such as `checkpoints/eurosat_outputs.npz`
and `checkpoints/clip_vit_b16_eurosat_outputs.npz`. Each artifact must contain
labels, calibration/test split indices, and per-class probability tables for
each method. `eval/` does not import implementation code from `method/`.

For each split seed and conformal score, the calibration half is used to choose
the split-conformal quantile, and metrics are computed on the held-out query
half. Reported scores are averaged over split seeds.

Metrics:

- `top1_accuracy`: percent of query examples whose highest-probability class is
  correct.
- `coverage`: fraction of query examples whose prediction set contains the true
  class, measured separately at `alpha=0.10` and `alpha=0.05`.
- `size`: average number of labels in the query prediction set.
- `ccv`: maximum class-conditional coverage gap in percentage points, computed
  as the largest absolute difference between per-class coverage and `1-alpha`.

The reproduced benchmark uses LAC, APS, and RAPS conformal scores. For RAPS the
regularization settings follow the paper: `k_reg=1` and `lambda=0.001`.
