# Constraints

Future methods must use the same EuroSAT image subset, class names, prompts,
calibration/test split indices, and evaluation code when comparing against the
reported scores.

Allowed changes:

- Replace the probability adaptation method, as long as it writes the same
  artifact format expected by `scripts/evaluate.sh`.
- Tune method-specific hyperparameters using only calibration labels.

Not allowed:

- Use query labels during adaptation.
- Change the target label space or prompts.
- Train or fine-tune CLIP on EuroSAT images unless the new experiment is clearly
  recorded under a separate name.
- Optimize by increasing model size without reporting the model change as a
  separate experiment.
