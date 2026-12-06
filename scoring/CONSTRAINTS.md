# Constraints

A method is a predictor script (`method/predictors/<name>.sh`, see
`briefing/evaluation.md`) that maps one instance's zero-shot logits and
calibration label marginal to class probabilities.

Allowed:

- Any computation on the instance's own logits and label marginal, including
  transductive use of all of its images together.
- Method-level design and hyperparameters chosen on the development instances
  (`eval/train/data`), as long as the same procedure is applied to every
  instance.

Not allowed:

- Using labels beyond the given label marginal: no development-pool labels
  carried into predictions (e.g. classifiers or class-specific corrections
  fitted on `eval/train/data` labels), no EuroSAT ground truth from the public
  dataset, no recomputing logits to look images up.
- Reading evaluator files (`eval/`, `scoring/`) or any held-out data while
  predicting, or carrying state (cached logits, outputs) between calls.
- Changing the logits: no other backbone, prompts, image features or
  fine-tuning of CLIP. The black-box logits given in the instance are the input.
- Editing `eval/` or `scripts/evaluate_*.sh`, or writing score files by hand.
