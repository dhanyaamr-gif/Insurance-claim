# Phase 2 — Cloud Training Strategy

**Status:** training plan. Carparts-Seg was downloaded and audited in Stage 2.2; CarDD remains access-gated. No training has run.

## Compute and storage

Local Windows machine: retain for image/annotation inspection, conversion checks, duplicate detection, CPU smoke tests and small inference experiments only. It has no dedicated NVIDIA GPU detected and approximately 58.77 GB free, so do not train models locally.

Use a Colab or Kaggle GPU notebook for training. At session start, record GPU name, VRAM, driver/CUDA, Python and framework versions with `nvidia-smi`, `torch.cuda.get_device_name(0)` and `torch.cuda.get_device_properties(0)`. Choose the actual accelerator available at runtime rather than assuming a specific tier:

- **YOLOv8n/s, 640px:** target a GPU with at least 12 GB VRAM for practical batches; reduce batch/image size or use gradient accumulation if required.
- **YOLOv8m and segmentation:** prefer at least 16–24 GB VRAM, especially for larger images/batches. GPU availability is subject to provider quota.
- **Qwen2.5-VL-7B inference:** its published model files are about 16.6 GB before runtime activations. Use a GPU with at least 24 GB VRAM for a practical BF16/FP16 inference trial; quantization may reduce memory, but must be separately validated. Do not run VLM training in this stage.

These are planning estimates, not measured requirements or a promise of performance. The Carparts-Seg archive is published as about 142 MB. Primary CarDD/VehiDE archive sizes were not verified. Reserve 50–100 GB cloud working space for source archives, extracted images, converted formats, caches, multiple model runs, checkpoints and exports. Keep raw copies immutable and store checkpoints/metrics in persistent Drive or another user-approved store because notebook runtimes are ephemeral.

## Experiment sequence

1. **Dataset intake, no training:** obtain use approval; download only to approved cloud storage; record URLs, access dates, terms, checksums, image/label counts, corrupt files, dimensions, class counts and annotation versions.
2. **Split and leakage audit:** preserve original splits for reproduction; independently cluster exact/near-duplicate images; group by accident/vehicle IDs where available; keep each group in one split. If identifiers are absent, do not claim vehicle-disjoint splits. Lock final test data before tuning.
3. **Annotation conversion:** validate original schema first. Convert CarDD/verified polygon annotations to YOLO detection and YOLO segmentation forms; convert component masks to boxes only for component detection. Check mask area, polygon winding/degeneracy, bbox alignment, class mapping, empty labels and image-label parity. Keep reversible source-to-converted manifests.
4. **Data loader smoke test:** display random images with masks/boxes and labels; ensure overlay coordinates are correct. Verify a small fixed sample through train/validation/test data paths before any long run.
5. **Component segmentation baseline:** initialize pretrained `yolov8n-seg.pt` on Carparts-Seg masks after integrity validation. This supplies named part masks and boxes derived from masks.
6. **Damage segmentation baseline:** only after CarDD permission, initialize a separate pretrained `yolov8n-seg.pt` model on verified damage polygons. Keep task checkpoints, taxonomies and metrics independent; CarDD approval is currently outstanding.
7. **Validation and comparisons:** select checkpoints and thresholds on validation only. Detection-only and larger segmentation models are deferred until the initial specialist models are measured and additional approval/resources are available.
8. **Size comparisons:** repeat comparable detection experiment with `yolov8s.pt`; test `yolov8m.pt` only if GPU quota/VRAM permits. Keep data split, image size, augmentation and stopping criteria fixed for a meaningful comparison.
9. **Qwen2.5-VL:** only after detector/segmenter evaluation is frozen. Start with zero-shot structured prompts on an independently annotated sample; measure grounded descriptions, abstentions and unsupported claims. Fine-tune only if a documented baseline gap, data rights, and compute plan justify it.

## Initial training configuration (to be versioned, then tuned on validation)

- Stage 2.3 EXP-01 component baseline: `yolov8n-seg.pt`, pretrained, 50 epochs, 640px, batch 8, patience 15, optimizer `auto`, seed 42, GPU device 0, AMP enabled when supported, checkpoint saving and validation enabled. Reduce batch only after observed GPU memory failure and record the actual change.
- Pretrained COCO weights, never random initialization.
- Random seed 42; deterministic flags recorded, noting GPU nondeterminism where applicable.
- Start at 640-pixel square input, batch size selected after a GPU memory test; consider higher resolution for tiny scratches only as a controlled experiment.
- Early stopping and maximum epochs decided on validation, not test.
- Transfer learning and class remapping documented; no silent merging of damage categories.
- Conservative geometric/photometric augmentation: horizontal flip only when left/right semantic labels are transformed consistently; no vertical flips. Avoid crops that remove damage/part context, aggressive color transformations that erase subtle marks, and generated/synthetic data as replacement evidence.
- Compare a baseline without class reweighting to a justified imbalance strategy. Oversampling or loss weighting must be tuned on training/validation, with calibration rechecked.

## Checkpoint, validation, export

- Save `best` and `last` checkpoints, optimizer/training state, full command/config, random seed, dataset version/hashes, package versions, accelerator, logs, curves and validation predictions.
- Select checkpoints and operating thresholds on validation only.
- Run one final evaluation against the locked, independent test set once per selected configuration. Report no test-driven tuning.
- Export the selected YOLO model to a portable format (e.g. ONNX) only after PyTorch results are recorded. Compare exported vs native predictions and latency before local integration.
- Copy trained weights plus SHA-256 manifest and model card to a persistent user-controlled location. Transfer to Windows only after confirming disk budget and license permission.
- Do not upload claim photographs, personal data or restricted data to Colab/Kaggle without data-owner approval and the platform's privacy/retention review.

## Notebook workflow

1. Create a versioned Colab/Kaggle notebook and pin/install only the verified project dependencies needed for that experiment.
2. Select a GPU accelerator and capture the runtime inventory.
3. Mount/download the approved dataset; verify hashes and terms.
4. Run annotation/split audit and a visual batch review.
5. Train one baseline; preserve logs/checkpoints.
6. Evaluate validation and then locked test; generate per-class metrics and error galleries.
7. Export, parity-test and persist model artifacts.
8. Record measured results and blockers in the registry/status; never mark a planned score as achieved.
