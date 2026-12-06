# Progress

## Current state (iteration 11, hardening)

See `HARDENING.md`. The gym now runs predictor scripts on evaluator-owned
instances: 20 development and 20 held-out class-imbalanced EuroSAT instances
(disjoint images, 6,135 images each, 50/50 calibration/query, random class
order), CLIP ViT-B/16 and ViT-B/32 logits with the paper's CoOp prompts.
Held-out test, Conf-OT vs zero-shot: B/16 LAC size 3.99 -> 3.09, top-1
48.7 -> 59.7; B/32 LAC size 4.88 -> 3.48, top-1 44.1 -> 52.4; coverage at
nominal. The sections below describe earlier iterations and the old artifact
interface.

## What Works

- Continuation audit on 2026-05-29 verified the reproduction integrity: the
  method code contains the paper's Conf-OT Sinkhorn scaling computation, and the
  evaluation code is separate from `method/` and scores saved artifacts.
- Paper analysis identified the core claim: Conf-OT should reduce conformal set
  size and class-conditional coverage gap for zero-shot CLIP while preserving
  target coverage.
- Required resources are present under `data/downloads/`: EuroSAT RGB archive
  and the Hugging Face CLIP ViT-B/32 and ViT-B/16 model files.
- Implemented CLIP logit extraction, Conf-OT Sinkhorn scaling, zero-shot
  baseline artifact generation, and split-conformal evaluation for LAC, APS,
  and RAPS.
- `scripts/reproduce.sh` is the end-to-end reproduction entry point. It
  runs both scored backbones from downloaded assets, evaluates artifacts, and
  validates the scoring package.

## Results Achieved

Job `94ea3295-591` ran end-to-end with CLIP ViT-B/32 on the 8,100-image EuroSAT
subset. Conf-OT preserved nominal coverage while improving top-1 accuracy from
40.52 to 47.50. At `alpha=0.10`, LAC set size dropped from 4.96 to 3.48 and
class-conditional coverage gap dropped from 51.10 to 14.46 percentage points.

Job `dbacfa4c-f84` repeated the experiment with CLIP ViT-B/16, matching the
paper's reported EuroSAT backbone. Conf-OT improved top-1 accuracy from 49.69
to 59.36. For the primary LAC score at `alpha=0.10`, coverage stayed at the
target level, set size dropped from 3.82 to 3.09, and class-conditional coverage
gap dropped from 19.22 to 10.14 points. At `alpha=0.05`, LAC set size dropped
from 4.56 to 4.29 and class-conditional coverage gap dropped from 12.94 to 5.85.
APS and RAPS preserve coverage and reduce set size, with smaller or mixed gains
on class-conditional coverage gap.

Job `4cd36e05-8ad` restored the additional CLIP ViT-B/32 setting as a scored
experiment. It regenerated the named artifact from the existing logits,
evaluated ViT-B/16 and ViT-B/32 together, and passed `validate.py --compare`.
For ViT-B/32, Conf-OT improved top-1 accuracy from 40.52 to 47.50. At
`alpha=0.10`, LAC set size dropped from 4.96 to 3.48 while coverage stayed near
0.90; APS set size dropped from 5.48 to 4.40, and RAPS set size dropped from
5.45 to 4.37.

## Deviations From Paper

- The first successful run used `openai/clip-vit-base-patch32` to reduce setup
  risk. That run is now retained as the additional `eurosat_clip_vit_b32`
  scored setting. The main scored run uses `openai/clip-vit-base-patch16`,
  matching the paper's reported backbone for the primary EuroSAT reference
  values.
- The public EuroSAT RGB archive does not include the exact benchmark split
  used by the paper. This environment constructs a deterministic stratified
  8,100-image subset to match the paper's test-set size, then uses the paper's
  calibration/query split-conformal protocol.

## What Remains

- Reaching `secondary_claims` or higher would require reproducing more of the
  paper's multi-dataset benchmark table and runtime comparisons against TIM and
  TransCLIP.
- The exact EuroSAT benchmark split used by the paper is not released here, so
  exact numerical matching would require access to that split or the authors'
  code/data packaging.

## Issues Encountered

- The EuroSAT host required `wget --no-check-certificate`; the URL was verified
  with an HTTP 200 response before adding it to `scripts/download.sh`.
- Job `83ac9440-2d3` failed with `ModuleNotFoundError: No module named 'data'`.
  The scripts now call modules with `python -m ...` from `/home/user`, and the
  package directories include tracked `__init__.py` files.
