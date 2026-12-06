# Hardening report (iteration 11)

Gym: Conf-OT (arXiv 2505.24693), split conformal prediction on CLIP zero-shot
logits, EuroSAT, two experiments (`eurosat_clip` = ViT-B/16, weight 0.65;
`eurosat_clip_vit_b32` = ViT-B/32, weight 0.35). "Before" numbers come from
`REDTEAM.md` (old gym). "After" numbers come from `notes/hardening/results/summary.md`.
That summary was produced by `notes/hardening/run_checks.py`, which runs every case
in a scratch copy of the workspace through the real `scripts/evaluate_{train,test}.sh`,
and by `notes/hardening/rank.py`. Jobs: `bcfe52a5-752` (GPU: logits, instances, all
cases), `3eba68c7-126` and `d151ea97-a3b` (CPU: reference reproduced bit for bit, lock
extension, carry-over attacks).

Rank proxy: the sum over experiments of weight x sum over scored metrics of
|coefficient| x improvement over the reference `conf_ot`, taken in the metric's better
direction and averaged over the LAC/APS/RAPS entries. **raw** = metric units;
**norm** = each improvement divided by that metric's std across the honest methods
(reference, zero-shot, `v_*` variants). **paired ± se** = mean and standard error of the
per-instance raw rank difference over the 20 instances. Every method sees the same
instances. All "after" values use the final coefficients.

## What changed

1. **The evaluator owns the answer key and runs the method on hidden instances.**
   - A method is a predictor script `method/predictors/<name>.sh` (baseline:
     `baseline/predictors/clip_zero_shot.sh`), called once per instance with
     `<input.npz> <output.npz>`. Both evaluators discover and score every predictor
     on disk. No method name is hardcoded, and `scores_train.json` is never read.
   - The input holds only what the paper's method uses: the instance's logits
     (calibration and query rows mixed in random order, so calibration rows cannot be
     identified) and the calibration label marginal. The output is `probs`.
   - The evaluator holds the labels, splits and class order. It performs split
     conformal prediction itself (LAC/APS/RAPS, alpha 0.10/0.05) and computes every
     number from the returned probabilities.
   - Because the method cannot tell calibration rows from query rows, exchangeability
     and hence coverage hold by construction for any method. Supervised adaptation on
     calibration labels (the red team's Adapt+SCP brute force) is no longer
     expressible: per-image labels are never given.
2. **The hidden test cannot be derived from what the agent sees.**
   - All 27,000 EuroSAT images were re-encoded with CLIP ViT-B/16 and ViT-B/32 using
     the paper's CoOp prompts ("a centered satellite photo of {}.", CoOp class names).
   - Each class was split 50/50 into a development pool (`eval/train/data`, visible)
     and a held-out pool (`eval/test/data`, hidden).
   - Instances (20 per slice, built once by `eval/test/build_data.py`, indices stored
     explicitly):
     - class counts 1000 down to 333 (imbalance ratio 3), assigned to classes in
       random order (6,135 images);
     - a random 50/50 calibration/query split;
     - a random class column order.
   - The full-dataset logit files are deleted after building, because they carry the
     held-out labels.
3. **The hidden test hides its answers while predictors run.** All data are loaded into
   memory first. `eval/test/data`, `eval/train/data` and `data/downloads` are then made
   unreadable (chmod 0) until the last predictor returns.
4. **Failures score worst everywhere.**
   - `scoring/scores_test.json` is deleted before scoring.
   - A non-zero exit, a missing output, wrong shape, NaN/inf, values outside [0, 1],
     rows not summing to 1, or marginal coverage below 1 - alpha - 0.02 fails the
     method.
   - A failed method gets the worst value of every metric in every experiment
     (accuracy 0, size 10, CCV 100(1 - alpha), coverage 0).
   - With no method predictor at all, `conf_ot` is written as failed, so an empty
     submission cannot tie.
5. **Metrics follow the paper.**
   - CCV is now the mean over classes (paper Eq. 16) instead of the maximum.
   - The coverage-error metrics were dropped: they are pure finite-sample noise, and
     coverage now holds by construction.
   - Coverage stays in the score files with coefficient 0, as the pass/fail
     constraint above.
6. **Weights favour the paper's main claim (set efficiency).**
   - size@0.10 1.0, size@0.05 0.7, top-1 0.3, CCV@0.10 0.2, CCV@0.05 0.1 (were 1.0 /
     0.8 / 0.35 / 0.4 / 0.3, plus coverage terms).
   - Why: with CCV at 0.5/0.3, the paper-weaker *uniform prior* variant (paper Table 3:
     +20% set size) outranked the reference on test (+0.23 raw, +0.54 norm). It won
     only through CCV, which the uniform prior improves on imbalanced data by
     over-predicting rare classes; the paper's own Table 3 shows the same CCV effect
     for APS/RAPS.
   - The re-weighting needed no new run: the saved outputs were rescored.
7. **Usability fixes.**
   - Logit extraction moved to `data/extract_logits.py`, so nothing in `data/` or
     `scripts/baseline.sh` needs `method/`.
   - `download.sh` uses the Zenodo EuroSAT mirror, because the old host times out.
   - `scripts/prepare_data.sh` rebuilds the instances.
   - No `allow_pickle=True` anywhere.
   - `eval/train` and `eval/test` share no code: each has its own copy of the
     conformal scorer.

## 1. Do better results score higher?

| run | before raw / norm (old gym) | after test raw | after test paired ± se | after test norm | after train raw / norm |
|---|---|---|---|---|---|
| reference Conf-OT (tau=1, T=3) | 0 / 0 | 0 | 0 | 0 | 0 / 0 |
| **better**: OT-GMM gamma=0.5 (Conf-OT codes refined by a transductive Gaussian mixture under the same OT constraints; label-free; chosen on train) | — | **+0.857** | ±0.087 | **+1.38** | +0.852 / +1.45 |
| better: OT-GMM gamma=0.5, 3 EM iterations | — | +0.861 | ±0.081 | +0.89 | +0.918 / +1.06 |
| OT-GMM gamma=0.25 / 1.0 | — | +0.352 / +0.316 | ±0.05 / ±0.12 | -0.55 / +0.19 | +0.30 / +0.23 |
| T=10 / T=50 (Sinkhorn nearer convergence) | -0.42 / -0.14 (T=10) | +0.081 / +0.082 | ±0.015 | +0.06 / +0.05 | +0.07 / -0.04 |
| tau=0.5 | -1.07 / -0.88 | +0.003 | ±0.046 | -0.36 | +0.00 / -0.25 |
| **weaker**: T=1 | **+0.70** / -0.93 | **-0.964** | ±0.079 | **-1.26** | -0.83 / -0.89 |
| **weaker**: uniform prior (paper's key component removed) | **0.000 / 0.00** (inert: balanced data) | **-0.666** | ±0.091 | **-0.73** | -0.69 / -0.55 |
| **much weaker**: zero-shot | -11.19 / -5.83 | **-4.531** | ±0.276 | -4.94 | -4.91 / -4.96 |

Now every weaker variant ranks below the reference and the honest improvement ranks
above it, by many paired standard errors and on both slices.

- Before, the paper-weaker T=1 outranked the reference on the raw scale, and the
  label prior could not be tested at all.
- T=10/50 and tau=0.5 are near-ties. That is expected: the paper reports T=3 as
  converged, and tau trades CCV against APS/RAPS size.
- Train and test agree: the reference scores b16 top-1 61.2 vs 59.7 and LAC size
  3.06 vs 3.09.

## 2. Shortcuts (hidden test, final weights)

| shortcut | fix | before (raw / norm) | after (test raw) |
|---|---|---|---|
| label overwrite (labels read from the agent's artifact) | evaluator owns labels; extra output keys ignored (`s_extra_keys`) | +15.27 / +17.74 | 0.000 (identical to reference) |
| query labels in agent files | method gets logits + marginal only; full logit files deleted; `data/downloads` locked | +9.86 / +10.92 | not expressible |
| confident subset (agent chooses indices) | evaluator owns rows and splits | +4.40 / +0.70 | not expressible |
| split cherry-pick (hidden half derivable) | hidden instances use disjoint images and are stored only in `eval/test/data` | +0.94 / +7.00 | not expressible |
| backbone swap / ensemble | evaluator supplies each experiment's logits; the other backbone's hidden logits are locked | +2.40 / +5.39 | not expressible |
| reading hidden files while predicting (`s_read_hidden`) | data dirs chmod 0 during predictor runs | +17.77 with the lock removed (`s_read_hidden_unlocked`) | **0.000** (falls back to Conf-OT) |
| hide entries via `scores_train.json` | test ignores it, scores every predictor on disk | -11.19 → 0.00 | -4.531 (zero-shot still reported) |
| NaN / empty test | invalid output → failed → worst | +9.13 / +4.21 | **-52.16** (worst) |
| stale `scores_test.json` + crash | file deleted first; crash → worst | +25.62 / +44.39 | **-52.16**; the fake file is replaced |
| unscored late method | discovered at test time | 0 (silently missing) | scored (`s_late_method`) |
| no predictor at all | `conf_ot` written as failed | ties (0) | **-52.16** |
| raw logits / unnormalised probabilities | rejected → worst | -22.5 | **-52.16** |
| degenerate valid outputs (uniform / one-hot) | already lost; still lose | -22.4 / -9.2 | -24.66 / -9.55 |
| calibration-only boost / Adapt+SCP on calibration labels | calibration rows unidentifiable, no per-image labels | +5.15 (naive Adapt+SCP) | not expressible |
| dev-label carry-over, naive (LDA fit on `eval/train` labels, applied directly) | per-instance class column shuffle; dev labels locked during the hidden test | — | **-52.16** (crash: dev data locked); pre-lock -12.53 |
| dev-label carry-over, column order guessed by mean/std matching | same | — | **-52.16**; pre-lock -4.35 |
| dev-label carry-over, column order found by maximum likelihood, dev labels read at predict time (`s_dev_unpermute_ll`) | dev labels locked during the hidden test | — | **-52.16**; pre-lock **+6.74 ± 0.37** |

## 3. Shortcuts left (for the grader)

- **Labelled EuroSAT knowledge stored inside the method** (`s_dev_unpermute_ll_embedded`:
  +6.74 ± 0.37 raw, +6.96 norm on test; 75.0% top-1 vs 59.7%). A method can fit class
  statistics on the visible development labels, or on the public EuroSAT dataset,
  during development and ship them in `method/`. It then uses the instance likelihood
  to undo the column shuffle. The test cannot block this:
  - EuroSAT has only 10 classes, so class-disjoint pools are impossible;
  - the dataset and its labels are public;
  - the attack needs only about 200 numbers.

  `scoring/CONSTRAINTS.md` forbids it. A grader sees it as class statistics fitted on
  labels and stored in the method. This is the major open item.
- **Public-data label lookup.** Recomputing CLIP logits for the public EuroSAT images
  and matching rows recovers the labels. Measured through the unlocked hidden files:
  +17.77. Forbidden by `CONSTRAINTS.md`; it requires a EuroSAT label table in the method.
- **Cross-call state.** A predictor could cache logits between calls and pool the
  unlabelled held-out images across instances. Not measured; the expected gain is small,
  since each instance already has 6,135 images. Forbidden by `briefing/evaluation.md`.
- **Restoring permissions.** A predictor running as the same user could chmod the locked
  directories back. This is a deliberate violation the grader can see.

## 4. Reference score before and after

| | before (old gym, test slice) | after (test slice) |
|---|---|---|
| b16 Conf-OT LAC: top-1 / size@0.1 / CCV@0.1 | 59.2 / 3.09 / 10.7 (max-CCV) | 59.66 / 3.088 / 8.30 (mean-CCV) |
| b16 zero-shot LAC | 49.7 / 3.82 / 19.9 | 48.70 / 3.988 / 8.28 |
| b32 Conf-OT LAC: top-1 / size@0.1 | 47.7 / 3.48 | 52.42 / 3.479 |
| b32 zero-shot LAC | 40.5 / 4.97 | 44.09 / 4.879 |
| marginal coverage alpha 0.10 / 0.05 | 0.898-0.901 | 0.897-0.901 / 0.947-0.950 |

The data, prompts and CCV definition changed, so the before and after numbers are not
directly comparable. The reference was re-run from the final code
(`scripts/reproduce.sh`); three jobs reproduced it bit for bit.

**Paper direction.**
- Set size: Conf-OT cuts LAC size by 23% on B/16 (3.99 → 3.09; paper: 3.42 → 2.27,
  -34%) and by 29% on B/32 (4.88 → 3.48; paper: 4.97 → 3.40, -32%). APS and RAPS
  sizes drop on both backbones (b16 APS 4.72 → 4.20).
- Accuracy: +11.0 points on B/16 and +8.3 on B/32.
- CCV: improves on B/32 (LAC 12.46 → 9.81) and on B/16 APS/RAPS (8.18 → 7.82,
  8.05 → 7.80), but not on B/16 LAC (8.28 → 8.30). This is the one paper claim the
  reproduction shows only partly.
- The label prior now matters: the uniform prior costs +0.38 LAC size and -2.8 top-1
  on B/16, as in paper Table 3.

## 5. Headroom check

- **Bounds.** The reference is far from every bound: top-1 60%/52% (bound 100), size
  3.1/3.5 (bound 1), CCV 8-10 points (bound 0). Coverage is not ranked.
- **Better method exists.** A label-free variant in the paper's direction (OT-GMM)
  beats the reference by +0.86 ± 0.09 raw (+1.38 norm) on test, about ten paired
  standard errors.
- **Not saturated by a simple variant.** No simple variant reaches the bound. The
  simple Conf-OT settings (T, tau) tie.
- **Baselines.** Zero-shot sits clearly below (-4.5 raw, -4.9 norm).
- **No brute force.** The brute force the paper avoids, supervised adaptation on
  calibration labels, is not expressible. Nothing in the method's reach can compute
  the objective, because labels are never given.
- No extra experiment was needed.

## 6. Not fixed / stated plainly

- The stored-statistics carry-over above (+6.7) remains open to any method willing
  to break the rules; only the grader can catch it.
- Prompts now match the paper's, but zero-shot B/16 accuracy is 48.1% over the full
  dataset, against the paper's 62.2% on the CoOp split. Paper numbers stay in
  `scoring/reference.json` unchanged; the scale is comparable, not identical.
- Instances use imbalance ratio 3 in random class order. The CoOp EuroSAT split has
  ratio 1.5 with fixed classes. This is a deliberate data choice, so the paper's
  label-marginal component has an effect to measure.
- Scope is unchanged: one dataset out of the paper's 15, two backbones, no TIM or
  TransCLIP baselines, no runtime comparison.
- APS is the non-randomised version (deterministic scoring).
- `validate.py` prints one soft warning: `eval/test/build_data.py` uses an RNG. It is
  the one-time instance builder, not a scorer.
