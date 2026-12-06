# Experiments

## eurosat_clip

Establishes whether a method can make split conformal prediction on top of a
fixed zero-shot classifier (CLIP ViT-B/16) more efficient on a domain-shifted
task, EuroSAT satellite imagery, without giving up the coverage guarantee.
Each of the 20 instances per slice is a class-imbalanced EuroSAT test partition
(6,135 images, class sizes differing by up to 3x, frequent classes changing
between instances) split at random into equal calibration and query halves. A
method sees the instance's logits and the calibration label marginal only, and
returns class probabilities; the evaluator calibrates and builds the sets.

Measured with LAC, APS and RAPS sets at alpha 0.10 and 0.05: average set size
(main benefit), class-conditional coverage violation and top-1 accuracy
(secondary), and marginal coverage (a constraint: falling below the nominal
level by more than 0.02 fails the run). The held-out instances use EuroSAT
images disjoint from the development instances.

## eurosat_clip_vit_b32

The same test with a weaker black-box classifier (CLIP ViT-B/32 logits) on the
same instances. It checks that an improvement is not specific to one backbone.
