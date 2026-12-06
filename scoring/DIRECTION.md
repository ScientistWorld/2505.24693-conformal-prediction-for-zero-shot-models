# Direction

The research direction is label-free, transductive adaptation of black-box
zero-shot predictions before split conformal prediction: use the structure of
an instance's unlabelled logits and its calibration label marginal to produce
probabilities whose conformal sets are smaller and more uniform across classes,
while exchangeability between calibration and query (and hence coverage) is
preserved by construction.

Promising angles include better use of the label-marginal prior, transductive
refinement of class structure in the logit space, and calibration of the
adapted probabilities for adaptive scores (APS/RAPS) as well as LAC. Supervised
training on labelled EuroSAT data is a different problem and is out of scope.
