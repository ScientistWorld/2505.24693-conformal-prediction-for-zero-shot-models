# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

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
