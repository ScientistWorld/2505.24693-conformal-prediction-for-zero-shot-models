# Progress

## What Works

- Paper analysis identified the core claim: Conf-OT should reduce conformal set
  size and class-conditional coverage gap for zero-shot CLIP while preserving
  target coverage.
- Required resources are present under `data/downloads/`: EuroSAT RGB archive
  and the Hugging Face `openai/clip-vit-base-patch32` model files.
- Implemented CLIP logit extraction, Conf-OT Sinkhorn scaling, zero-shot
  baseline artifact generation, and split-conformal evaluation for LAC, APS,
  and RAPS.

## Results Achieved

No compute-node results yet. The next job will run CLIP inference on the
EuroSAT subset, produce Conf-OT outputs, and write `scoring/scores.json`.

## Deviations From Paper

- The paper reports EuroSAT results for CLIP ViT-B/16. This reproduction uses
  `openai/clip-vit-base-patch32` to reduce model size and setup risk while
  preserving the paper's algorithm and evaluation procedure.
- The public EuroSAT RGB archive does not include the exact benchmark split
  used by the paper. This environment constructs a deterministic stratified
  8,100-image subset to match the paper's test-set size, then uses the paper's
  calibration/query split-conformal protocol.

## What Remains

- Run the submitted GPU job.
- Compare Conf-OT against the zero-shot baseline in `scoring/scores.json`.
- Update `MILESTONES.md` after the job result justifies a higher milestone.

## Issues Encountered

- The EuroSAT host required `wget --no-check-certificate`; the URL was verified
  with an HTTP 200 response before adding it to `scripts/download.sh`.
