# Evaluation Protocol

## Submitting a method

A method is a predictor script: any executable shell script placed in
`method/predictors/<name>.sh` (the zero-shot baseline lives in
`baseline/predictors/clip_zero_shot.sh`). The evaluators discover every
`*.sh` in those two directories and score each one; `<name>` becomes the
method's key (`<name>_lac`, `<name>_aps`, `<name>_raps`).

The evaluator calls it once per instance, from the workspace root:

    bash method/predictors/<name>.sh <input.npz> <output.npz>

`input.npz` holds:

- `logits`: float32 array `(n, K)`, zero-shot logits of all images of the
  instance (calibration and query mixed, random order, instance-specific
  class column order);
- `label_marginal`: float64 array `(K,)`, class proportions of the calibration
  labels, in the same column order.

`output.npz` must hold `probs`: a real array `(n, K)` with finite entries in
`[0, 1]` and rows summing to 1 (tolerance 1e-3). Any other key is ignored.

A predictor must treat each call as a separate task: no labels other than
`label_marginal`, no state carried between calls, no reading of evaluator
files. It needs no training; the hidden test runs it on instances it has never
seen.

## Scoring

For each instance, conformal score (LAC, APS, RAPS with `k_reg = 1`,
`lambda = 0.001`, non-randomised) and `alpha` in {0.10, 0.05}, the evaluator
computes nonconformity scores of the calibration images at their true labels,
takes the `ceil((N+1)(1-alpha))`-th smallest as the threshold, and forms the
query prediction sets. Metrics are averaged over the 20 instances of a slice:

- `top1_accuracy`: % of query images whose highest-probability class is right.
- `alpha_*_size`: average query prediction-set size.
- `alpha_*_ccv`: mean over classes of |class coverage - (1 - alpha)|, in
  percentage points.
- `alpha_*_coverage`: marginal query coverage. This is a constraint: if it falls
  below `1 - alpha - 0.02` for any score, the method fails.

A method that fails (non-zero exit, missing or invalid output on any instance,
or failed coverage) receives the worst value of every metric in every
experiment (accuracy 0, size = K, ccv = 100(1 - alpha), coverage 0).

## Slices

- `bash scripts/evaluate_train.sh` scores every predictor on the development
  instances in `eval/train/data` and writes `scoring/scores_train.json`
  (`scripts/evaluate.sh` writes the same numbers to `scoring/scores.json`).
- `bash scripts/evaluate_test.sh` scores every predictor on held-out instances
  built from different EuroSAT images and writes `scoring/scores_test.json`.
  It takes no arguments; the held-out data is not part of the method's inputs.

Experiments: `eurosat_clip` (CLIP ViT-B/16 logits) and `eurosat_clip_vit_b32`
(CLIP ViT-B/32 logits, same instances).
