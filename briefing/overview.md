# Overview

The paper studies conformal prediction for zero-shot vision-language models.
Its central observation is that vanilla CLIP probabilities can be poorly
calibrated on a new target domain, producing unnecessarily large conformal
prediction sets. Conf-OT uses calibration-label class marginals and optimal
transport scaling over calibration plus query logits to adapt the zero-shot
probabilities without training the model.

This workspace reproduces the EuroSAT experiment with CLIP ViT-B/32 as a
resource-scaled substitute for the paper's ViT-B/16 setting. It compares the
unadapted zero-shot probabilities against Conf-OT under LAC, APS, and RAPS
conformal scores, measuring top-1 accuracy, coverage, set size, and
class-conditional coverage gap.
