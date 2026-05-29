# Design Notes

## Checks performed

- Reviewed `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side for copy-paste errors. The test script invokes `eval.test.evaluate` and writes `scoring/scores_test.json`; the train script invokes `eval.train.evaluate` and writes `scoring/scores_train.json`.
- Checked that `eval/train/` and `eval/test/` do not import from each other. Both slices use only the neutral `eval.conformal` helper.
- Checked the evaluators for method detachment. Both slices read probability artifacts from `checkpoints/*_eurosat_outputs.npz` and score every `*_probs` array found in those artifacts, so future method outputs can change the scores without editing evaluator code.
- Checked `scoring/reference.json` for paper-agreement metrics. The metrics score scientific quantities directly: accuracy, marginal coverage diagnostics, coverage error, set size, and class-conditional coverage gap.
- Confirmed no `scoring/scores_train.json` or `scoring/scores_test.json` stubs exist.
- Ran `bash -n` on both train/test evaluation scripts.

## Changes made

- Added `alpha_0_1_coverage_error` and `alpha_0_05_coverage_error` to both train and held-out test evaluators. These penalize distance from nominal coverage, which makes all-label overcoverage less attractive than the previous raw-coverage reward alone.
- Reduced the ranking weight of raw coverage in `scoring/reference.json` and added coverage-error penalties for both alphas. Raw coverage remains visible as a diagnostic, while the scored constraint is now closer to the paper claim: compact sets at nominal coverage.
- Added required metric descriptions for all metric entries in `scoring/reference.json`.
- Updated default train/test evaluation to cover both configured backbone experiments: `eurosat_clip` from `checkpoints/clip_vit_b16_eurosat_outputs.npz` and `eurosat_clip_vit_b32` from `checkpoints/clip_vit_b32_eurosat_outputs.npz`. Passing an explicit artifact path still scores a single experiment through the same artifact interface.

## Runtime concerns for the next iteration

- I did not run evaluators or load `.npz` artifacts in this design-only pass. The runner should verify that both default artifact paths are produced before `scripts/evaluate_{train,test}.sh` are run in the final workflow.
- Existing paper-reference result entries do not include the newly added coverage-error fields because those are paper-reported values and were left untouched. Fresh `scores_train.json` and `scores_test.json` should include them from the updated evaluators.
- The train/test split is a deterministic class-stratified half split of each method artifact's query set. This is appropriate for detecting slice overfit on EuroSAT, but it is still IID rather than a semantic OOD split because the current artifacts do not retain class/domain metadata beyond labels.
