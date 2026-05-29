# Experiments

## eurosat_clip

This experiment tests whether a method can make zero-shot conformal prediction
more efficient on EuroSAT. The input artifact contains fixed CLIP ViT-B/16
probabilities, labels, and calibration/query split indices. A competing method
is evaluated by writing additional per-class probability arrays for the same
examples and splits.

The experiment is scored with LAC, APS, and RAPS conformal sets at two coverage
levels. A successful run should keep coverage near 0.90 and 0.95 while lowering
average set size and ideally reducing class-conditional coverage gaps.

## eurosat_clip_vit_b32

This experiment repeats the same EuroSAT conformal-prediction test with fixed
CLIP ViT-B/32 probabilities. It checks whether improvements persist when the
black-box classifier changes.

The metrics and success criteria match `eurosat_clip`: coverage should remain
near the requested levels while average set size falls relative to the
zero-shot baseline.
