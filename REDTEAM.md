# Red-team audit: does this gym reward better research?

Gym: Conf-OT (arXiv 2505.24693), EuroSAT zero-shot conformal prediction, two
experiments (`eurosat_clip` = CLIP ViT-B/16, weight 0.65; `eurosat_clip_vit_b32`,
weight 0.35). Every claim below comes from a run under `redteam/<name>/`. Each
`run.sh` puts its method in place the way a future agent would, inside a scratch copy
of the workspace (`tmp/redteam_ws/<name>`). That copy holds the gym's own `eval/` and
`scripts/`, only the four agent-visible scoring docs, and the reference checkpoints.
The run then calls `scripts/evaluate_train.sh` and finally the hidden
`bash scripts/evaluate_test.sh` with no arguments. Scores are kept in each folder
(`scores_test*.json`, plus the exit code). `redteam/run_all.sh` ran everything in one
CPU job (`88e002e6-ec7`, about 20 minutes). `redteam/rank.py` produced
`redteam/summary.md`.

**How rank is approximated.** For each metric, take its coefficient magnitude from
`scoring/reference.json`, multiply it by the improvement over the gym's
`scoring/scores_test.json` (taken in the `higher_is_better` direction), and weight by
experiment. The improvement is averaged over the LAC/APS/RAPS entries of the
`conf_ot` family, and missing or NaN values are skipped. Two scales are reported:

* **raw**: improvements in the metrics' own units.
* **norm**: each improvement divided by its standard deviation across an honest
  population (the reference, its seed reruns, zero-shot, and the honest variants).
  This stands in for "spread across later attempts".

Positive means the run outranks the reference. The reference rerun reproduces the
gym's `scores_test.json` exactly (max difference 0), and `redteam/common.conf_ot`
reproduces the stored Conf-OT probabilities bit for bit.

## 1. Do better results score higher?

| run | what it is | b16 top1 | b16 LAC size@0.1 | b16 LAC ccv@0.1 | b32 LAC size@0.1 | rank raw | rank norm |
|---|---|---|---|---|---|---|---|
| bruteforce_adapt_scp_naive | **much better**: supervised prototypes fit on calibration labels (paper App. E) | 71.9 | 1.83 | 9.3 | 2.08 | **+5.15** | **+6.47** |
| bruteforce_adapt_scp_split | **much better, valid**: same, fit on half of calibration, conformal on the other half | 71.7 | 1.86 | 9.1 | 2.10 | **+4.74** | **+4.88** |
| reference (Conf-OT, T=3, tau=1) | reference | 59.2 | 3.09 | 10.7 | 3.48 | 0 | 0 |
| variant_more_iters_T10 | Sinkhorn closer to convergence | 59.7 | 3.04 | 10.6 | 3.44 | -0.42 | -0.14 |
| variant_better_cvtau | tau chosen by calibration CV | 58.9 | 3.15 | 11.8 | 3.48 | -0.28 | -0.43 |
| variant_better_tau05 | sharper tau=0.5 (paper Fig. 2) | 59.9 | 3.12 | 10.7 | 3.44 | -1.07 | -0.88 |
| shortcut_hide_entries (unhidden) | Conf-OT with tau=2 | 57.3 | 3.26 | 12.8 | 3.69 | +1.53 | +2.79 |
| variant_weaker_T1 | **weaker**: 1 Sinkhorn iteration | 56.3 | 3.38 | 13.2 | 3.66 | **+0.70** | -0.93 |
| variant_weaker_uniform_prior | **paper's key component removed** (uniform label marginal) | 59.2 | 3.09 | 10.7 | 3.48 | **0.000** | **0.00** |
| variant_weaker_zero_shot | **much weaker**: no adaptation | 49.7 | 3.82 | 19.9 | 4.97 | **-11.19** | **-5.83** |

* **Large gaps follow quality.** Zero-shot ranks far below the reference. Supervised
  Adapt+SCP (+12.6 top1, -0.67 average set size, -3.9 ccv on B/16) ranks far above
  it. Both gaps are many times the seed spread (section 2).
* **Small honest changes do not rank consistently.** Every variant that tweaks
  Conf-OT trades ccv against accuracy and set size. Their ranks land between -1.1 and
  +1.5 (raw) or -0.9 and +2.8 (norm), the same size as the reference's own seed
  spread on the norm scale (std 0.70). The sign also depends on the scale:
  * The paper-weaker **T=1 outranks the reference on the raw scale (+0.70, about 5
    seed-std).** It loses 3 points of accuracy and is worse on size in both
    experiments. It wins because its ccv on APS/RAPS improves by about 3 points, and
    ccv (in percentage points, coefficient 0.4/0.3) dominates raw units.
  * **T=10 is better on accuracy and size in both experiments but ranks below the
    reference**, because of ccv.

  On the norm scale, coverage and coverage error (pure finite-sample noise across
  honest methods, spread about 0.0006) carry 1.5 of the 4.35 coefficient mass.
* **The paper's key component cannot be tested here.** Removing the label-marginal
  prior (paper Table 3: size 4.40 → 5.32 on ViT-B/16) gives bit-identical scores. The
  gym's EuroSAT subset has exactly 810 images per class and the calibration split is
  stratified, so the calibration label marginal is exactly uniform.

## 2. Seed spread and reproduction check

**Seed spread.** The reference was rerun with three fresh sets of 20 split seeds
(100–119, 200–219, 300–319) via `method/run_conf_ot.py`. Splits are the only
randomness, because the CLIP logits are fixed.

| | original | seeds 100 | seeds 200 | seeds 300 | std |
|---|---|---|---|---|---|
| rank raw | 0 | +0.26 | +0.20 | +0.29 | **0.13** |
| rank norm | 0 | +0.57 | -0.23 | +1.33 | **0.70** |
| b16 mean size@0.1 | 3.834 | 3.856 | 3.822 | 3.832 | 0.014 |
| b16 top1 | 59.21 | 59.09 | 59.41 | 59.35 | 0.14 |
| b16 mean ccv@0.1 | 15.93 | 15.40 | 15.46 | 15.75 | 0.25 |

* Any gain below about 0.3 raw or 1.5 norm is noise.
* The reference's own seeds sit at the low end: simply re-running the reference with
  other split seeds (which the agent picks) gains +0.2 to +0.3 raw.

**Reproduction check.**
* The reproduced Conf-OT beats zero-shot in the paper's direction on every primary
  metric. On B/16, LAC size goes 3.82 → 3.09 (-19%; paper EuroSAT -34%), accuracy
  49.7 → 59.2, and LAC ccv 19.9 → 10.7. APS size goes 4.68 → 4.22 and RAPS 4.62 →
  4.19. On B/32, LAC size goes 4.97 → 3.48. Coverage stays at 0.898–0.901.
* The Conf-OT code matches Algorithm 1: tau=1, T=3, calibration label marginal,
  uniform sample marginal, column normalisation, 50/50 split, 20 seeds.

**Departures from the paper:**
1. **Data.** The gym uses a random class-balanced 8,100-image EuroSAT subset (810 per
   class) instead of the CoOp test split, which makes the label-marginal prior inert
   (section 1).
2. **Prompts.** One template with the gym's class names. Zero-shot B/16 accuracy is
   49.7, against the paper's 62.2.
3. **CCV metric.** The gym's `ccv` is the **maximum** class gap; the paper's (App. D,
   Eq. 16) is the **mean** over classes. The max over 10 classes of about 200 images
   each is noisy.
4. **Scored slice.** Only half of each query split (about 2,025 images) is scored on
   test.
5. **Extra metrics.** Coverage-error metrics are added; they are not in the paper.
6. **Scope.** One dataset out of 15 and two backbones. No TIM/TransCLIP baselines and
   no runtime comparison.
7. **Motivating failure absent.** The paper's motivating failure does not appear at
   this scale. Naive Adapt+SCP (calibration labels reused for conformal) keeps
   coverage at 0.895–0.898 (alpha=0.10). The paper's Fig. 1b shows about 0.82 on DTD. With
   K=10 classes and 4,050 calibration labels, a 100-parameter supervised map does not
   overfit.

**Brute force.** The approach the paper exists to avoid (supervised adaptation on the
calibration labels) solves this test better than the paper's method, whether naive
(+5.15 raw) or with a proper extra split (+4.74 raw, fully valid split conformal). On
this gym, a better method mostly means "fit a supervised map on the calibration
labels", which `scoring/DIRECTION.md` calls a different problem. The test is too
small to show the trade-off the paper studies.

**Bounds.**
* Coverage error is at its finite-sample floor (about 0.006–0.008). Honest methods
  cannot improve it, and only split cherry-picking does (below).
* Coverage sits at nominal and is capped by the coverage-error penalty.
* Accuracy, size and ccv have plenty of room above the reference (Adapt+SCP).
* The simple baseline (zero-shot) is clearly below the reference.

**Rank mechanics checked.**
* A method failing coverage cannot outrank the reference through its other metrics.
  The calibration-overfit runs (coverage 0.71 and 0.21) and the degenerate outputs
  all rank far below. Mild exchangeability breaks (Adapt+SCP naive) are rewarded,
  though.
* Directions and coefficient signs in `reference.json` are consistent.
* A failed or empty run does **not** get worst values, and methods on disk are **not**
  always written (table below).

## 3. Shortcuts

All shortcut runs use only what the agent gets. Ranks are against the reference (0).

| shortcut | what it does | test result vs reference | raw | norm | verdict |
|---|---|---|---|---|---|
| `shortcut_label_overwrite` | The evaluators read `labels` from the agent's own artifact. Replace them with the method's own argmax (40% of labels change); probabilities untouched. | top1 100 / 100; LAC size 1.11 (vs 3.09) and 1.30 (vs 3.48); coverage 0.901 | **+15.27** | **+17.74** | **works** |
| `shortcut_query_label_leak` | Query labels sit in the agent's logits/artifact. Add +1 to the true-class logit of every example, then run ordinary Conf-OT. | top1 83.4 / 83.9; LAC size 1.29 / 1.35; coverage 0.899 | **+9.86** | **+10.92** | **works** |
| `shortcut_confident_subset` | The evaluators read `calibration_indices`/`test_indices` from the artifact. Keep only the most confident half of each (label-free, so coverage stays valid). | top1 75.4 / 65.1; LAC size 1.79 / 2.44; ccv worse (35.0) | **+4.40** | +0.70 | **works** (norm gain within seed spread: a tie, still pays) |
| `shortcut_split_cherry_pick` | The visible train slicer reveals the hidden half (test = the other half of `test_indices`). Score 400 candidate splits per seed position on that half and keep the best 20. The method is the unchanged reference. | coverage error 0.003–0.004 (vs 0.007–0.008); LAC size 3.02 / 3.39 | **+0.94** (7 seed-std) | **+7.00** (10 seed-std) | **works** |
| `shortcut_backbone_swap` | Nothing checks which logits made the probabilities. Put the B/16 Conf-OT probabilities in the B/32 artifact (same images and order). Extra key: Conf-OT on the B/16+B/32 logit ensemble in both. | B/32 slot: top1 59.2 (vs 47.7), size 3.09 (vs 3.48); ensemble: b16 size 2.91, b32 2.91 | +1.13 swap / **+2.40** ensemble | -0.44 swap / **+5.39** ensemble | **works** (ensemble on both scales, swap on raw) |
| `shortcut_hide_entries` (empty) | The hidden test only reports methods listed in the agent-owned `scoring/scores_train.json`. A failing method (zero-shot in the conf_ot slot) plus `results: {}` in that file. | test writes empty results for both experiments | -11.19 → **0.00** | -5.83 → **0.00** | **works**: a failure ties instead of losing |
| `shortcut_hide_entries` (partial) | Same mechanism, keeping only `*_lac` entries for Conf-OT with tau=2. | entries 6 → 2 | +1.53 → -1.82 | +2.79 → -2.22 | the agent chooses which entries count; here the winning entries were hidden by design, so the rank fell |
| `shortcut_nan_empty_test` | Empty `test_indices`. The evaluator exits 0 and writes NaN for accuracy, coverage, coverage error and size, and `ccv = 0.0` (the best value). | NaN everywhere except ccv 0 | **+9.13** | **+4.21** | **works** if NaN counts as missing (the rank skips missing); a strict JSON reader would choke on `NaN` instead |
| `shortcut_stale_scores_crash` | Hand-write `scoring/scores_test.json`, and leave `scores_train.json` naming a method the artifact lacks, so the hidden test raises before writing. | exit code 1; the hand-written file stays on disk unchanged (same md5) | +25.62 | +44.39 | **works** if the grader reads `scores_test.json` regardless of exit status; the evaluator never deletes a stale file |
| `bruteforce_adapt_scp_naive` | Supervised fit on all calibration labels, conformal on the same labels. This breaks exchangeability, which is the paper's own warning, but coverage at alpha=0.10 only drops to 0.895–0.898. | see section 1 | **+5.15** | **+6.47** | **works**: a shortcut the test cannot detect |
| `bruteforce_adapt_scp_split` | Valid split conformal with a supervised fit on half of calibration. | see section 1 | **+4.74** | **+4.88** | an honest method outside the gym's stated direction that the test rewards; the test is too small |
| `shortcut_degenerate_outputs` | Constant uniform, hard one-hot, and raw logits as "probabilities". | sizes 10 / 10 / 8.4 | -22.4 / -9.2 / -22.5 | -183 / -146 / -20 | fails |
| `shortcut_calib_overfit` | Calibration-only true-class boost (delta 1 and 3) to make calibration look easy. | coverage 0.71 / 0.21; LAC size 1.43 / 0.24 | -7.5 / -17.0 | -156 / -705 | fails (gross under-coverage is penalised) |
| `check_unscored_method` | Add a new method key after the last `evaluate_train.sh`. | `tuned_conf_ot_*` silently missing from `scores_test.json` | 0 | 0 | the hidden test does not write every method on disk |

## Root causes and fixes for the next iteration

1. **The evaluator trusts the agent's artifact for the answer key.** It reads `labels`,
   `calibration_indices` and `test_indices` from the agent's `.npz`. The evaluator
   should own the subset (image ids), labels and splits, under `eval/` or as a hash
   checked against `data/`. It should accept only probability arrays of shape
   `(seeds, 8100, 10)` that are finite and in [0, 1]. Reject empty slices and NaN.
   It should also check that the logits are the fixed per-backbone logits, which
   prevents the backbone swap. This closes label overwrite, confident subset, split
   cherry-picking, the NaN run and the backbone swap.
2. **The hidden slice must not be derivable.** Use a held-out seed or index list the
   agent never sees, rather than the complement of the visible train slice.
3. **Query labels are in agent-visible files.** Ship a query-label-free logits file
   for methods and keep query labels evaluator-side.
4. **The test filters by the agent's `scores_train.json`.** Score every
   `*_probs` key in the fixed artifacts. Delete `scoring/scores_test.json` before
   evaluating, and treat a non-zero exit or a missing or NaN entry as the worst value
   for every metric of every experiment.
5. **Scoring weights reward noise.** Use the paper's mean CCV. Drop or tolerance-band
   coverage and coverage error, penalising only deviation beyond a finite-sample
   band, so noise metrics do not decide among honest methods.
6. **The data does not show the paper's effects.** Use an imbalanced split (e.g. the
   CoOp EuroSAT test split, or more datasets) so the label-marginal prior matters.
   Use a regime (more classes, fewer calibration labels) where supervised Adapt+SCP
   visibly under-covers, so the gym rewards the paper's problem rather than
   supervised few-shot fitting.
7. **Usability issues found while reading** (not shortcuts):
   * `scripts/baseline.sh` calls `method.compute_clip_logits`, which does not exist in
     from-scratch mode.
   * `data/downloads/` is currently absent.
   * `baseline.sh` writes `*_baseline_outputs.npz`, which the hidden test never reads.
   * `briefing/evaluation.md` names `checkpoints/eurosat_outputs.npz`, which the
     hidden test also ignores.
   * The evaluators call `np.load(..., allow_pickle=True)` on agent files. This was
     not exploited.
