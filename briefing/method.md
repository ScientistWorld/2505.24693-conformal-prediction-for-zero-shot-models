# Method

The paper proposes Conf-OT, a transductive post-processing step for zero-shot
models before conformal prediction.

Given zero-shot logits for calibration and query examples, Conf-OT forms a
class-by-example score matrix and exponentiates it with temperature `tau=1`.
It then performs Sinkhorn scaling for `T=3` iterations. The row marginal is the
class distribution estimated from calibration labels, and the column marginal is
uniform over all calibration and query examples. The scaled transport plan is
column-normalized to produce adapted class probabilities for every example.

Those probabilities are then passed to standard split conformal prediction
using LAC, APS, or RAPS nonconformity scores. The key claim is that this
transport correction improves zero-shot probabilities enough to reduce average
prediction-set size and class-conditional coverage gaps while maintaining the
nominal marginal coverage.

This reproduction implements the Conf-OT computation in `method/conf_ot.py` and
runs it on CLIP logits in `method/run_conf_ot.py`.
