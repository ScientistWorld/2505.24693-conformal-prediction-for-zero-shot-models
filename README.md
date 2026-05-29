# Overview

The paper studies conformal prediction for zero-shot vision-language models.
Its central observation is that vanilla CLIP probabilities can be poorly
calibrated on a new target domain, producing unnecessarily large conformal
prediction sets. Conf-OT uses calibration-label class marginals and optimal
transport scaling over calibration plus query logits to adapt the zero-shot
probabilities without training the model.

This workspace reproduces the EuroSAT experiment with CLIP ViT-B/16 and an
additional CLIP ViT-B/32 backbone setting. It compares the unadapted zero-shot
probabilities against Conf-OT under LAC, APS, and RAPS conformal scores,
measuring top-1 accuracy, coverage, set size, and class-conditional coverage
gap.

---

# Problem Definition

Zero-shot image classifiers are useful because they can be applied to a new
dataset without target-domain training. The problem is to attach reliable
prediction sets to such classifiers: for each test image, output a set of
candidate labels that contains the true label with probability at least
`1 - alpha`, while keeping the set as small as possible.

This environment focuses on EuroSAT satellite image classification. The label
space has 10 land-use classes, and the classifier is evaluated without training
on EuroSAT images. A method receives fixed zero-shot logits for calibration and
query examples, labels for the calibration split only, and a target
miscoverage level.

Evaluation checks both usefulness and validity. Smaller sets and higher top-1
accuracy are beneficial only if marginal and class-conditional coverage remain
close to the requested confidence level.

---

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

---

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


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.
