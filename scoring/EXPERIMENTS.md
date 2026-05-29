# Experiments

## eurosat_clip

This experiment tests whether target-domain probability adaptation can make
zero-shot conformal prediction more efficient on EuroSAT. The baseline uses the
original CLIP zero-shot probabilities. The proposed method writes adapted
probabilities for the same examples and split seeds. The default reproduction
uses CLIP ViT-B/16, matching the paper's reported backbone for this reference.

The experiment is scored with LAC, APS, and RAPS conformal sets at two coverage
levels. A successful run should keep coverage near 0.90 and 0.95 while lowering
average set size and ideally reducing class-conditional coverage gaps.

## eurosat_clip_vit_b32

This experiment repeats the same EuroSAT conformal-prediction test with a
smaller CLIP ViT-B/32 zero-shot backbone. It checks whether the adaptation
effect is preserved when the black-box classifier changes.

The metrics and success criteria match `eurosat_clip`: coverage should remain
near the requested levels while average set size falls relative to the
zero-shot baseline.
