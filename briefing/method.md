# Method

The paper proposes Conf-OT, a transductive post-processing step for zero-shot
models before split conformal prediction (Algorithm 1).

Given the zero-shot logits of all calibration and query examples, Conf-OT
builds the class-by-example matrix `Q(0) = exp(S / tau) / sum(exp(S / tau))`
with `tau = 1`, and runs `T = 3` Sinkhorn-Knopp iterations so the row (class)
marginal matches the label marginal `m` observed on the calibration labels and
the column (example) marginal is uniform. The rescaled codes
`Diag(r) Q(0) Diag(c)` are normalised per example into class probabilities.
Standard split conformal prediction (LAC, APS or RAPS) is then run on these
probabilities; in this gym the evaluator performs that step.

Implementation: `method/conf_ot.py` (the transport), `method/predict.py`
(reads an instance, writes probabilities) and `method/predictors/conf_ot.sh`
(the predictor the evaluators run). The zero-shot baseline (softmax of the
logits) is `baseline/predictors/clip_zero_shot.sh`.
