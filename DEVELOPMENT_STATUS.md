# Development Status

## Completed

- [x] Phase 1 workspace inspection
- [x] Complete directory structure
- [x] Dependency plan
- [x] Environment example
- [x] Docker Compose plan
- [x] Shared Pydantic evidence schemas
- [x] Dataset registry
- [x] Model registry
- [x] Development roadmap
- [x] README

## Phase 1 actual environment

- Python: 3.10.0
- Torch: detected
- Dedicated GPU: not visible
- Free disk: approximately 58.77 GB
- Dataset downloads: not performed
- Training: not performed
- Packages: not installed or upgraded
- Syntax check: passed
- Schema smoke tests: 3 passed
- Entry point: executed successfully; no inference enabled

## Commands executed

- `python -m compileall -q main.py src schemas tests`
- `python -m pytest tests/test_phase1.py -q`
- `python main.py`

## Phase 2 — Stage 2.1: dataset research and selection

- [x] Research component, damage, segmentation and severity dataset candidates
- [x] Separate component annotations from damage annotations
- [x] Record primary-source links, access instructions, known licence limitations and unverified fields
- [x] Propose component/damage model architecture and paired association annotation needs
- [x] Define cloud training and evaluation plans with explicitly provisional targets
- [x] Stop before dataset downloads, package installation, training or inference implementation

## Stage 2.1 blockers

- CarDD access requires submitting the official licensing form; intended-use permission is not yet confirmed.
- VehiDE primary release licence, annotation schema, archive size and group/split metadata need inspection.
- DSMLR and Grec dataset deposit licences need confirmation before use.
- Component and damage sources are not co-annotated; association needs a reviewed paired set.
- Visible severity lacks a verified object-level rubric/label source; CarDD/VehiDE supplementary fields need audit or expert annotation.
- No dedicated local NVIDIA GPU; model training is planned for an approved Colab/Kaggle GPU environment.

## Actual Phase 2.1 actions and results

- Research and documentation only; no dataset or model downloads.
- No package installations, training runs, model evaluations or inference were performed.
- Local environment remains Python 3.10, CPU-first; approximately 58.77 GB free was observed before this stage.
- Performance thresholds in `docs/PHASE_2_EVALUATION_PLAN.md` are proposed targets only; none are achieved results.

## Current next action

Stage 2.2 Carparts-Seg acquisition and preparation are complete. Stage 2.3 is approved; run EXP-01 manually in Colab GPU and provide the actual artifacts/results. CarDD remains blocked on the official license form and PIC Lab permission.

## Phase 2 — Stage 2.2: dataset acquisition and preparation

- [x] Verify the official Carparts-Seg page, publisher-stated CC BY 4.0 licence, YAML and release URL.
- [x] Implement official-source archive download, ZIP integrity checks, safe extraction and SHA-256 metadata recording.
- [x] Verify CarDD's official access gate and licensing form; no mirror or bypass used.
- [x] Add annotation validation, dataset inspection/charts/overlays, duplicate analysis, COCO polygon conversion and split-preserving preparation scripts.
- [x] Add component and damage dataset configs; create the requested dataset directories and notebooks.
- [x] Prepare an unexecuted Colab GPU training notebook with the approved initial settings.
- [x] Download the official Carparts-Seg archive, record its SHA-256/size, and pass the ZIP CRC integrity check.
- [x] Calculate local image, annotation, class, split and dimension statistics; produce charts and annotation overlays.
- [x] Validate raw and processed annotations; preserve the publisher's splits; derive optional companion bounding-box labels.
- [x] Run exact and perceptual duplicate checks; no cross-split candidates found at threshold 8 (vehicle/accident grouping still unverified).
- [ ] Submit CarDD's licensing form and receive approval before any data access.
- Stage 2.3 training was subsequently approved; no training was performed as part of Stage 2.2.

## Phase 2 — Stage 2.3: component segmentation baseline

- [x] Review processed YAML, split layout, class IDs, reserved class 18 and annotation integrity.
- [x] Visually review representative same-split perceptual-hash candidates; preserve all source images and annotations.
- [x] Prepare EXP-01 Colab GPU notebook with train-only fitting, validation-based selection, persistent Drive artifacts, metrics export and guarded final-test evaluation.
- [x] Add trained-checkpoint-only local component inference module and CLI for boxes, masks, class names, confidence, JSON and annotated images.
- [ ] Run EXP-01 manually in Google Colab GPU and provide actual run artifacts/results before model selection or any larger-model experiment.

### Stage 2.3 training status

- EXP-01 initial configuration: `yolov8n-seg.pt`, pretrained, 50 epochs, 640 image size, batch 8, patience 15, optimizer auto, seed 42, GPU device 0, AMP requested, checkpoint saving and validation enabled. Workers are configurable.
- Three representative pHash-0 pairs were visually reviewed: same source views with small resampling/rotation/crop changes; all remain unchanged within train. Full manifest and limitations are documented in `datasets/accident_images/carparts_seg/metadata/phash_candidate_review.md`.
- No local model training or actual checkpoint inference was run (inference tests use a fake predictor). No metrics or trained checkpoint exist yet.
- Validation is the only selection split. The test cell is disabled by default and must be run only once after final model selection.
- Model training, transfer instructions, local inference examples and artifact contents are documented in the Colab notebook and [Stage 2.3 runbook](docs/PHASE_2_STAGE_2_3.md).

### Stage 2.2 controls and blockers

- The local archive and inspected counts must be reported only after the actual official archive has been downloaded and checked. Publisher summary numbers are not local inspection results.
- Carparts-Seg actual results: 3,833 images, 3,833 annotation files, 32,658 instances, all 640×640; train/val/test = 3,156/401/276 images. Raw and processed validators passed with zero missing/orphan/empty labels, corrupt images, invalid rows, or polygon errors. Exact duplicates: 0; pHash candidates: 661 within splits, 0 cross-split.
- Candidate pHash pairs need human review; none are automatically removed or called definite duplicates. No identity data establishes vehicle/accident disjointness.
- CarDD remains empty pending official access approval. The project's use case and any commercial implications must be described accurately in the submitted form.
- No local CPU training, augmentation-before-split, test-set tuning, frontend work, or other evidence-module implementation.
- Preprocessing retains source data under `raw` and writes separate copies under `processed`; test data remains an independent evaluation split.
- `docs/PHASE_2_DATASET_ACQUISITION.md` documents commands, source URLs, terms, split handling and Colab instructions.
