# Overview

The paper (Conformal Prediction for Zero-Shot Models, arXiv 2505.24693) studies
split conformal prediction on top of zero-shot vision-language models. CLIP's
zero-shot probabilities are poorly adapted to a new target domain, which makes
conformal prediction sets unnecessarily large; adapting the model with the
calibration labels would break the exchangeability that conformal guarantees
rely on. The paper's method, Conf-OT, adapts the zero-shot probabilities
transductively and without labels, using only the calibration label marginal,
so coverage guarantees are preserved.

This workspace reproduces the EuroSAT experiment with CLIP ViT-B/16 and
ViT-B/32 under LAC, APS and RAPS conformal scores at alpha 0.10 and 0.05,
measuring top-1 accuracy, set size, class-conditional coverage violation and
marginal coverage. Methods are predictor scripts that the evaluator runs on
each instance (see `briefing/evaluation.md`); the held-out test runs them on
instances built from EuroSAT images they never see during development.
