# Overview

The paper (Conformal Prediction for Zero-Shot Models, arXiv 2505.24693) studies
split conformal prediction on top of zero-shot vision-language models. CLIP's
zero-shot probabilities are poorly adapted to a new target domain, which makes
conformal prediction sets unnecessarily large; adapting the model with the
calibration labels would break the exchangeability that conformal guarantees
rely on. The paper's method, Conf-OT, adapts the zero-shot probabilities
transductively and without labels, using only the calibration label marginal,
so coverage guarantees are preserved.

This workspace reproduces the EuroSAT experiment with CLIP ViT-B/16 and
ViT-B/32 under LAC, APS and RAPS conformal scores at alpha 0.10 and 0.05,
measuring top-1 accuracy, set size, class-conditional coverage violation and
marginal coverage. Methods are predictor scripts that the evaluator runs on
each instance (see `briefing/evaluation.md`); the held-out test runs them on
instances built from EuroSAT images they never see during development.

---

# Problem Definition

Zero-shot image classifiers such as CLIP can be applied to a new dataset
without training on it, but their class probabilities are often poorly suited
to the target domain. The problem is to attach reliable prediction sets to such
a black-box classifier: for each test image, output a set of candidate labels
that contains the true label with probability at least `1 - alpha`, while
keeping the sets as small as possible and the coverage as even as possible
across classes.

The setting is split conformal prediction on EuroSAT satellite images
(10 land-use classes). For each task instance you get:

- the fixed CLIP zero-shot logits (temperature-scaled cosine similarities to the
  class text prompts) of every image in the instance: a labelled calibration
  half and an unlabelled query half, mixed together in random order;
- the label marginal of the calibration half (fraction of calibration images in
  each class).

You do not get per-image labels, and you are not told which images are the
calibration ones. Your method returns a class-probability vector for every
image of the instance. The evaluator then runs standard split conformal
prediction on those probabilities: it uses the calibration images and their
labels to set the conformal threshold, and builds prediction sets for the query
images.

Instances are class-imbalanced (per-class counts differ by up to a factor of 3,
and which classes are frequent changes between instances), and each instance
presents its classes in its own column order. Two CLIP backbones are evaluated
(ViT-B/16 and ViT-B/32). The development instances (`eval/train/data`) and the
held-out instances use disjoint EuroSAT images.

Validity is not negotiable: marginal coverage must stay at the requested level.
Within that constraint, smaller prediction sets, more uniform per-class
coverage and higher top-1 accuracy are better.

---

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

---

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

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 14m | **GPU**: 0.1h
- **Jobs**: 3 total (2 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-29 01:55] - none
- Read the paper and identified Conf-OT as the core algorithm to implement.
- Downloaded the required EuroSAT archive and CLIP ViT-B/32 model files.
- Implemented the method and evaluator, but have not yet run a compute-node job.

### [2026-05-29 02:05] - none
- Reviewed failed job `83ac9440-2d3`; dependency setup succeeded, but inference
  did not start because direct script execution could not import `data.eurosat`.
- Patched scripts to use module entry points and added package markers.

### [2026-05-29 02:12] - core_claim
- Job `94ea3295-591` ran the actual Conf-OT algorithm end-to-end on EuroSAT.
- Conf-OT preserved target coverage and reduced set size and class-conditional
  coverage gaps across LAC, APS, and RAPS while improving top-1 accuracy.
- Added the CLIP ViT-B/16 setting for a closer follow-up run against the paper's
  reported EuroSAT backbone.

### [2026-05-29 02:18] - core_claim_plus
- Job `dbacfa4c-f84` completed the same Conf-OT pipeline with CLIP ViT-B/16,
  matching the backbone used by the paper's reported EuroSAT reference.
- Conf-OT improved top-1 accuracy from 49.69 to 59.36 on the public EuroSAT
  subset while preserving 0.90/0.95 nominal coverage.
- For the primary LAC setting at `alpha=0.10`, set size dropped from 3.82 to
  3.09 and class-conditional coverage gap dropped from 19.22 to 10.14 points.
- The reusable environment now includes data download, method execution,
  baseline scoring, artifact-based evaluation, and validated score comparison.

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 4 total (3 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-29 02:20] - core_claim_plus
- Audited the existing implementation and confirmed it implements the paper's
  Conf-OT Sinkhorn transport over zero-shot CLIP logits, not a surrogate.
- Added paper reference values and scoring support for the EuroSAT CLIP
  ViT-B/32 backbone setting from Appendix Table 13.
- Job `4cd36e05-8ad` regenerated the ViT-B/32 Conf-OT artifact, evaluated both
  ViT-B/16 and ViT-B/32 experiments, and passed `validate.py --compare`.

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 8m | **GPU**: 0.0h
- **Jobs**: 4 total (3 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-29 02:21] - core_claim_plus
- Continuation audit verified that `method/` implements the paper's Conf-OT optimal-transport/Sinkhorn adaptation over CLIP logits, not a surrogate model.
- Evaluation is method-independent: `eval/` reads saved artifacts and computes split-conformal LAC, APS, and RAPS metrics without importing from `method/`.
- `python validate.py --compare` passes, and the scored ViT-B/16 and ViT-B/32 artifacts support the core claim on two settings, so the milestone is restored to `core_claim_plus`.

### [2026-05-29 02:17] - core_claim_plus
- Conf-OT is implemented as the paper's optimal-transport/Sinkhorn adaptation over zero-shot CLIP logits, followed by split conformal prediction.
- The EuroSAT CLIP ViT-B/16 experiment supports the core claim: Conf-OT preserves marginal coverage while reducing LAC set size from 3.82 to 3.09 and improving top-1 accuracy from 49.69 to 59.36.
- An additional CLIP ViT-B/32 backbone setting also supports the claim, with LAC set size reduced from 4.96 to 3.48 while coverage remains near the 0.90 target.

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 5m | **GPU**: 0.0h
- **Jobs**: 4 total (3 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-29 02:21] - core_claim_plus
- Continuation audit verified that `method/` implements the paper's Conf-OT optimal-transport/Sinkhorn adaptation over CLIP logits, not a surrogate model.
- Evaluation is method-independent: `eval/` reads saved artifacts and computes split-conformal LAC, APS, and RAPS metrics without importing from `method/`.
- `python validate.py --compare` passes, and the scored ViT-B/16 and ViT-B/32 artifacts support the core claim on two settings, so the milestone is restored to `core_claim_plus`.

### [2026-05-29 02:17] - core_claim_plus
- Conf-OT is implemented as the paper's optimal-transport/Sinkhorn adaptation over zero-shot CLIP logits, followed by split conformal prediction.
- The EuroSAT CLIP ViT-B/16 experiment supports the core claim: Conf-OT preserves marginal coverage while reducing LAC set size from 3.82 to 3.09 and improving top-1 accuracy from 49.69 to 59.36.
- An additional CLIP ViT-B/32 backbone setting also supports the claim, with LAC set size reduced from 4.96 to 3.48 while coverage remains near the 0.90 target.

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 4 total (3 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-29 02:21] - core_claim_plus
- Continuation audit verified that `method/` implements the paper's Conf-OT optimal-transport/Sinkhorn adaptation over CLIP logits, not a surrogate model.
- Evaluation is method-independent: `eval/` reads saved artifacts and computes split-conformal LAC, APS, and RAPS metrics without importing from `method/`.
- `python validate.py --compare` passes, and the scored ViT-B/16 and ViT-B/32 artifacts support the core claim on two settings, so the milestone is restored to `core_claim_plus`.

### [2026-05-29 02:17] - core_claim_plus
- Conf-OT is implemented as the paper's optimal-transport/Sinkhorn adaptation over zero-shot CLIP logits, followed by split conformal prediction.
- The EuroSAT CLIP ViT-B/16 experiment supports the core claim: Conf-OT preserves marginal coverage while reducing LAC set size from 3.82 to 3.09 and improving top-1 accuracy from 49.69 to 59.36.
- An additional CLIP ViT-B/32 backbone setting also supports the claim, with LAC set size reduced from 4.96 to 3.48 while coverage remains near the 0.90 target.

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 1m | **GPU**: 0.0h
- **Jobs**: 5 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-29 02:21] - core_claim_plus
- Continuation audit verified that `method/` implements the paper's Conf-OT optimal-transport/Sinkhorn adaptation over CLIP logits, not a surrogate model.
- Evaluation is method-independent: `eval/` reads saved artifacts and computes split-conformal LAC, APS, and RAPS metrics without importing from `method/`.
- `python validate.py --compare` passes, and the scored ViT-B/16 and ViT-B/32 artifacts support the core claim on two settings, so the milestone is restored to `core_claim_plus`.

### [2026-05-29 02:17] - core_claim_plus
- Conf-OT is implemented as the paper's optimal-transport/Sinkhorn adaptation over zero-shot CLIP logits, followed by split conformal prediction.
- The EuroSAT CLIP ViT-B/16 experiment supports the core claim: Conf-OT preserves marginal coverage while reducing LAC set size from 3.82 to 3.09 and improving top-1 accuracy from 49.69 to 59.36.
- An additional CLIP ViT-B/32 backbone setting also supports the claim, with LAC set size reduced from 4.96 to 3.48 while coverage remains near the 0.90 target.

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 5 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-29 02:21] - core_claim_plus
- Continuation audit verified that `method/` implements the paper's Conf-OT optimal-transport/Sinkhorn adaptation over CLIP logits, not a surrogate model.
- Evaluation is method-independent: `eval/` reads saved artifacts and computes split-conformal LAC, APS, and RAPS metrics without importing from `method/`.
- `python validate.py --compare` passes, and the scored ViT-B/16 and ViT-B/32 artifacts support the core claim on two settings, so the milestone is restored to `core_claim_plus`.

### [2026-05-29 02:17] - core_claim_plus
- Conf-OT is implemented as the paper's optimal-transport/Sinkhorn adaptation over zero-shot CLIP logits, followed by split conformal prediction.
- The EuroSAT CLIP ViT-B/16 experiment supports the core claim: Conf-OT preserves marginal coverage while reducing LAC set size from 3.82 to 3.09 and improving top-1 accuracy from 49.69 to 59.36.
- An additional CLIP ViT-B/32 backbone setting also supports the claim, with LAC set size reduced from 4.96 to 3.48 while coverage remains near the 0.90 target.

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 5 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-29 02:21] - core_claim_plus
- Continuation audit verified that `method/` implements the paper's Conf-OT optimal-transport/Sinkhorn adaptation over CLIP logits, not a surrogate model.
- Evaluation is method-independent: `eval/` reads saved artifacts and computes split-conformal LAC, APS, and RAPS metrics without importing from `method/`.
- `python validate.py --compare` passes, and the scored ViT-B/16 and ViT-B/32 artifacts support the core claim on two settings, so the milestone is restored to `core_claim_plus`.

### [2026-05-29 02:17] - core_claim_plus
- Conf-OT is implemented as the paper's optimal-transport/Sinkhorn adaptation over zero-shot CLIP logits, followed by split conformal prediction.
- The EuroSAT CLIP ViT-B/16 experiment supports the core claim: Conf-OT preserves marginal coverage while reducing LAC set size from 3.82 to 3.09 and improving top-1 accuracy from 49.69 to 59.36.
- An additional CLIP ViT-B/32 backbone setting also supports the claim, with LAC set size reduced from 4.96 to 3.48 while coverage remains near the 0.90 target.

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 5 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-29 02:47] - core_claim_plus
- Final verification found no critical issues and kept the milestone at `core_claim_plus`.
- Confirmed URL portability, method/eval separation, scoring structure, and method-agnostic documentation.
- `python validate.py --compare` passes; local direct evaluation requires the packaged environment because the login-node Python lacks `numpy`.

### [2026-05-29 02:21] - core_claim_plus
- Continuation audit verified that `method/` implements the paper's Conf-OT optimal-transport/Sinkhorn adaptation over CLIP logits, not a surrogate model.
- Evaluation is method-independent: `eval/` reads saved artifacts and computes split-conformal LAC, APS, and RAPS metrics without importing from `method/`.
- `python validate.py --compare` passes, and the scored ViT-B/16 and ViT-B/32 artifacts support the core claim on two settings, so the milestone is restored to `core_claim_plus`.

### [2026-05-29 02:17] - core_claim_plus
- Conf-OT is implemented as the paper's optimal-transport/Sinkhorn adaptation over zero-shot CLIP logits, followed by split conformal prediction.
- The EuroSAT CLIP ViT-B/16 experiment supports the core claim: Conf-OT preserves marginal coverage while reducing LAC set size from 3.82 to 3.09 and improving top-1 accuracy from 49.69 to 59.36.
- An additional CLIP ViT-B/32 backbone setting also supports the claim, with LAC set size reduced from 4.96 to 3.48 while coverage remains near the 0.90 target.

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 14m | **GPU**: 0.0h
- **Jobs**: 1 total (1 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-29 02:47] - core_claim_plus
- Final verification found no critical issues and kept the milestone at `core_claim_plus`.
- Confirmed URL portability, method/eval separation, scoring structure, and method-agnostic documentation.
- `python validate.py --compare` passes; local direct evaluation requires the packaged environment because the login-node Python lacks `numpy`.

### [2026-05-29 02:21] - core_claim_plus
- Continuation audit verified that `method/` implements the paper's Conf-OT optimal-transport/Sinkhorn adaptation over CLIP logits, not a surrogate model.
- Evaluation is method-independent: `eval/` reads saved artifacts and computes split-conformal LAC, APS, and RAPS metrics without importing from `method/`.
- `python validate.py --compare` passes, and the scored ViT-B/16 and ViT-B/32 artifacts support the core claim on two settings, so the milestone is restored to `core_claim_plus`.

### [2026-05-29 02:17] - core_claim_plus
- Conf-OT is implemented as the paper's optimal-transport/Sinkhorn adaptation over zero-shot CLIP logits, followed by split conformal prediction.
- The EuroSAT CLIP ViT-B/16 experiment supports the core claim: Conf-OT preserves marginal coverage while reducing LAC set size from 3.82 to 3.09 and improving top-1 accuracy from 49.69 to 59.36.
- An additional CLIP ViT-B/32 backbone setting also supports the claim, with LAC set size reduced from 4.96 to 3.48 while coverage remains near the 0.90 target.

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 33m | **GPU**: 0.1h
- **Jobs**: 4 total (4 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-12-06] - core_claim_plus (hardening)
- Rebuilt the gym around evaluator-owned hidden instances: methods are predictor scripts run on held-out EuroSAT images (disjoint from development), given only logits and the calibration label marginal; the evaluator does split conformal prediction and scores everything.
- Paper prompts restored, CCV is the paper's class mean, instances are class-imbalanced so the label-marginal prior matters; weights favour set size.
- Conf-OT reproduces the paper's direction on both backbones (LAC size -23% B/16, -29% B/32 at nominal coverage); weaker variants rank below, a label-free OT-GMM variant ranks above by ~10 paired SE. See HARDENING.md.

### [2026-05-29 02:47] - core_claim_plus
- Final verification found no critical issues and kept the milestone at `core_claim_plus`.
- Confirmed URL portability, method/eval separation, scoring structure, and method-agnostic documentation.
- `python validate.py --compare` passes; local direct evaluation requires the packaged environment because the login-node Python lacks `numpy`.

### [2026-05-29 02:21] - core_claim_plus
- Continuation audit verified that `method/` implements the paper's Conf-OT optimal-transport/Sinkhorn adaptation over CLIP logits, not a surrogate model.
- Evaluation is method-independent: `eval/` reads saved artifacts and computes split-conformal LAC, APS, and RAPS metrics without importing from `method/`.
- `python validate.py --compare` passes, and the scored ViT-B/16 and ViT-B/32 artifacts support the core claim on two settings, so the milestone is restored to `core_claim_plus`.

### [2026-05-29 02:17] - core_claim_plus
- Conf-OT is implemented as the paper's optimal-transport/Sinkhorn adaptation over zero-shot CLIP logits, followed by split conformal prediction.
- The EuroSAT CLIP ViT-B/16 experiment supports the core claim: Conf-OT preserves marginal coverage while reducing LAC set size from 3.82 to 3.09 and improving top-1 accuracy from 49.69 to 59.36.
- An additional CLIP ViT-B/32 backbone setting also supports the claim, with LAC set size reduced from 4.96 to 3.48 while coverage remains near the 0.90 target.

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.
