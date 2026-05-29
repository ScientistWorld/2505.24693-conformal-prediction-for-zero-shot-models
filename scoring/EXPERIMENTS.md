# Experiments

## eurosat_clip_vit_b32

This experiment tests whether target-domain probability adaptation can make
zero-shot conformal prediction more efficient on EuroSAT. The baseline uses the
original CLIP zero-shot probabilities. The proposed method writes adapted
probabilities for the same examples and split seeds.

The experiment is scored with LAC, APS, and RAPS conformal sets at two coverage
levels. A successful run should keep coverage near 0.90 and 0.95 while lowering
average set size and ideally reducing class-conditional coverage gaps.
