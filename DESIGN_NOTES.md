# Design Notes

The current design is described in `HARDENING.md` (iteration 11), which replaced
the earlier artifact-based evaluator. In short:

- Methods are predictor scripts (`method/predictors/*.sh`,
  `baseline/predictors/*.sh`) that map one instance's logits and calibration
  label marginal to probabilities; both evaluators discover every predictor.
- `eval/train/evaluate.py` scores development instances (`eval/train/data`);
  `eval/test/evaluate.py` scores held-out instances (`eval/test/data`, disjoint
  EuroSAT images) and locks held-out data, development labels and downloads
  while predictors run. The two share no code.
- `eval/test/build_data.py` builds both slices once from the CLIP logits of all
  27,000 EuroSAT images (`scripts/prepare_data.sh`).
- Failures (crash, invalid probabilities, coverage below 1 - alpha - 0.02) get
  the worst value of every metric in every experiment.
- Hardening checks: `notes/hardening/run_checks.py` (scratch-workspace runs of
  variants and shortcuts) and `notes/hardening/rank.py` (rank proxy, paired SE).
