# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-05-29 02:17] - core_claim_plus
- Conf-OT is implemented as the paper's optimal-transport/Sinkhorn adaptation over zero-shot CLIP logits, followed by split conformal prediction.
- The EuroSAT CLIP ViT-B/16 experiment supports the core claim: Conf-OT preserves marginal coverage while reducing LAC set size from 3.82 to 3.09 and improving top-1 accuracy from 49.69 to 59.36.
- An additional CLIP ViT-B/32 backbone setting also supports the claim, with LAC set size reduced from 4.96 to 3.48 while coverage remains near the 0.90 target.

## Stop Justification
- Completed at milestone `core_claim_plus`: the reusable environment includes method, baseline, evaluation, download, reproduction, scoring, and documentation files, and `python validate.py --compare` passes.
