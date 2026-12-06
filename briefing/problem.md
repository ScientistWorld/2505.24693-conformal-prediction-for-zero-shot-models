# Problem Definition

Zero-shot image classifiers such as CLIP can be applied to a new dataset
without training on it, but their class probabilities are often poorly suited
to the target domain. The problem is to attach reliable prediction sets to such
a black-box classifier: for each test image, output a set of candidate labels
that contains the true label with probability at least `1 - alpha`, while
keeping the sets as small as possible and the coverage as even as possible
across classes.

The setting is split conformal prediction on EuroSAT satellite images
(10 land-use classes). For each task instance you get:

- the fixed CLIP zero-shot logits (temperature-scaled cosine similarities to the
  class text prompts) of every image in the instance: a labelled calibration
  half and an unlabelled query half, mixed together in random order;
- the label marginal of the calibration half (fraction of calibration images in
  each class).

You do not get per-image labels, and you are not told which images are the
calibration ones. Your method returns a class-probability vector for every
image of the instance. The evaluator then runs standard split conformal
prediction on those probabilities: it uses the calibration images and their
labels to set the conformal threshold, and builds prediction sets for the query
images.

Instances are class-imbalanced (per-class counts differ by up to a factor of 3,
and which classes are frequent changes between instances), and each instance
presents its classes in its own column order. Two CLIP backbones are evaluated
(ViT-B/16 and ViT-B/32). The development instances (`eval/train/data`) and the
held-out instances use disjoint EuroSAT images.

Validity is not negotiable: marginal coverage must stay at the requested level.
Within that constraint, smaller prediction sets, more uniform per-class
coverage and higher top-1 accuracy are better.
