# Targets

Primary target: smaller conformal prediction sets (`alpha_0_1_size`,
`alpha_0_05_size`) on EuroSAT zero-shot CLIP predictions, at nominal marginal
coverage, for both CLIP ViT-B/16 (`eurosat_clip`) and ViT-B/32
(`eurosat_clip_vit_b32`).

Secondary targets:

- Lower class-conditional coverage violation (`alpha_0_1_ccv`, `alpha_0_05_ccv`,
  mean over classes as in the paper).
- Higher top-1 accuracy (`top1_accuracy`).
- The gains should hold under all three conformal scores (LAC, APS, RAPS).

Constraint: marginal coverage (`alpha_0_1_coverage`, `alpha_0_05_coverage`) must
stay at `1 - alpha`; below `1 - alpha - 0.02` the run is scored as failed.

Ranking weights (`scoring/reference.json`): set size 1.0 (alpha 0.10) and 0.7
(alpha 0.05), top-1 accuracy 0.3, ccv 0.2 and 0.1, coverage 0 (gate only).
Every target is computed by `scripts/evaluate_{train,test}.sh` and appears in
`scoring/scores_train.json` / `scoring/scores_test.json`.
