# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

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

## Stop Justification
- Completed at milestone `core_claim_plus`.
