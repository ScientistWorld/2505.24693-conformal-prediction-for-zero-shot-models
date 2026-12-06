# Verification Report

> Superseded in part by `HARDENING.md` (iteration 11): the evaluator, data and
> interface described below were replaced. The milestone assessment still holds.

## Initial Assessment
The workspace started at milestone `core_claim_plus`. The claimed milestone is justified: the method implementation runs the paper's Conf-OT adaptation over saved zero-shot CLIP logits, and the scored artifacts show the expected benefit on EuroSAT with two CLIP backbones while maintaining conformal coverage near the nominal targets.

## Issues Found
- No critical issues found in the final audit.
- Non-blocking: `validate.py --compare` warns that train/test evaluators use `np.random.default_rng`; inspection shows this is used only for deterministic held-out slice construction from saved artifacts, not to regenerate method outputs.
- Non-blocking: running `scripts/evaluate.sh` directly on the login-node Python failed because `numpy` is not installed there. The packaged environment installs `numpy` through `environment/setup.sh`, and prior container jobs successfully produced the current scores.
- Pre-existing root dirtiness remains in system files/devices and trajectory deletions shown by `git status`; these are outside the reproduction package and were not reverted.

## Fixes Applied
- No code changes were needed during final verification.
- Verified `scripts/download.sh` is self-contained, contains no `shared/` paths, and all listed Hugging Face and EuroSAT URLs return HTTP 200.
- Verified `eval/` and `data/` do not import from `method/`, and method-agnostic documentation avoids leaking the paper algorithm.
- Verified `scoring/reference.json`, `scoring/scores.json`, `scores_train.json`, and `scores_test.json` have matching experiment and method structure, include benefit plus constraint metrics, and pass `python validate.py --compare`.
- Updated this verification report and added a final milestone-log entry.

## Final Judgment
The workspace is ready to serve as a research gym. From-scratch agents can use the method-agnostic problem, data, and evaluation interfaces without seeing the paper method, and improve-mode agents can compare against a working Conf-OT reproduction. The main limitation is scope: the gym covers EuroSAT with two public CLIP backbones, not the full multi-dataset benchmark from the paper.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: EuroSAT-only reproduction across two CLIP backbones, not the full paper benchmark.
