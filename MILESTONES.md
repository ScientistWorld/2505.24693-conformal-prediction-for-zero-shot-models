# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-05-29 02:20] - core_claim_plus
- Audited the existing implementation and confirmed it implements the paper's
  Conf-OT Sinkhorn transport over zero-shot CLIP logits, not a surrogate.
- Added paper reference values and scoring support for the EuroSAT CLIP
  ViT-B/32 backbone setting from Appendix Table 13.
- Job `4cd36e05-8ad` regenerated the ViT-B/32 Conf-OT artifact, evaluated both
  ViT-B/16 and ViT-B/32 experiments, and passed `validate.py --compare`.

## Stop Justification
- Completed at milestone `core_claim_plus`.
