# Progress

## What Works

- Paper analysis identified the core claim: Conf-OT should reduce conformal set
  size and class-conditional coverage gap for zero-shot CLIP while preserving
  target coverage.
- Required resources are present under `data/downloads/`: EuroSAT RGB archive
  and the Hugging Face CLIP ViT-B/32 and ViT-B/16 model files.
- Implemented CLIP logit extraction, Conf-OT Sinkhorn scaling, zero-shot
  baseline artifact generation, and split-conformal evaluation for LAC, APS,
  and RAPS.

## Results Achieved

Job `94ea3295-591` ran end-to-end with CLIP ViT-B/32 on the 8,100-image EuroSAT
subset. Conf-OT preserved nominal coverage while improving top-1 accuracy from
40.52 to 47.50. At `alpha=0.10`, LAC set size dropped from 4.96 to 3.48 and
class-conditional coverage gap dropped from 51.10 to 14.46 percentage points.
APS and RAPS show the same pattern.

## Deviations From Paper

- The first successful run used `openai/clip-vit-base-patch32` to reduce setup
  risk. The next submitted run uses `openai/clip-vit-base-patch16`, matching
  the paper's reported backbone for the EuroSAT reference values.
- The public EuroSAT RGB archive does not include the exact benchmark split
  used by the paper. This environment constructs a deterministic stratified
  8,100-image subset to match the paper's test-set size, then uses the paper's
  calibration/query split-conformal protocol.

## What Remains

- Run the submitted ViT-B/16 job for a closer numerical reproduction.
- Inspect whether the ViT-B/16 run strengthens the already observed core claim.

## Issues Encountered

- The EuroSAT host required `wget --no-check-certificate`; the URL was verified
  with an HTTP 200 response before adding it to `scripts/download.sh`.
- Job `83ac9440-2d3` failed with `ModuleNotFoundError: No module named 'data'`.
  The scripts now call modules with `python -m ...` from `/home/user`, and the
  package directories include tracked `__init__.py` files.
