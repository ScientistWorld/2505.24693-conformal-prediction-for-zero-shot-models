# Problem Definition

Zero-shot image classifiers are useful because they can be applied to a new
dataset without target-domain training. The problem is to attach reliable
prediction sets to such classifiers: for each test image, output a set of
candidate labels that contains the true label with probability at least
`1 - alpha`, while keeping the set as small as possible.

This environment focuses on EuroSAT satellite image classification. The label
space has 10 land-use classes, and the classifier is evaluated without training
on EuroSAT images. A method receives fixed zero-shot logits for calibration and
query examples, labels for the calibration split only, and a target
miscoverage level.

Evaluation checks both usefulness and validity. Smaller sets and higher top-1
accuracy are beneficial only if marginal and class-conditional coverage remain
close to the requested confidence level.
