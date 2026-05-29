# Direction

The research direction is calibration and transductive probability adaptation
for zero-shot classifiers before conformal prediction. Improvements should stay
within that problem family: use the fixed zero-shot logits and calibration
labels to produce better probabilities or prediction sets for the unlabeled
query split.

A valid improvement should reduce set size or class-conditional coverage gap
without breaking marginal coverage. Switching to supervised training on the
target dataset is a different problem and should not be compared directly.
