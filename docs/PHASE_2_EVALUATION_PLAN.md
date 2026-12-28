# Phase 2 — Evaluation Plan

**Status:** planned thresholds only; no model has been evaluated and no scores are claimed.

## Data split and leakage prevention

- Group related photographs by accident/claim and vehicle ID wherever the dataset supplies identifiers; a group must occur in only one split.
- Within each split, use SHA-256 for exact duplicates and perceptual hashing plus visual review for near-duplicates. Keep near-duplicate clusters together across train/validation/test.
- If identities are not provided, approximate duplicates only; document the remaining leakage risk and do not describe the result as vehicle-disjoint.
- Use the source dataset's split for a reproducibility run, but create a project-controlled, group-aware split where permitted. Never use validation/test samples for augmentation statistics, threshold tuning or hyperparameter search.
- Lock the final test set and evaluate it only after model and operating thresholds are selected.
- Keep any additional authorized claim-photo set as an external domain-shift test, with permissions and grouping documented.

## Metrics

| Capability | Required evaluation |
|---|---|
| Damage and component detection | Per-class precision, recall, F1 at a declared IoU/confidence operating point; mAP@50 and mAP@50:95; AP per class; confusion matrix; false positives/negatives and small-object breakdown. |
| Damage/component instance segmentation | Mask mAP@50 and mask mAP@50:95; class-wise mask AP; mask precision/recall; mean IoU and boundary-sensitive error review. Report box and mask metrics separately. |
| Damage-to-component association | Exact component accuracy, macro-F1, precision/recall, ambiguous/abstain rate, and accuracy conditional on a correct damage detection. Also report end-to-end association accuracy so detector misses are not hidden. Evaluate on paired, expert-annotated images. |
| Severity | Confusion matrix, per-class precision/recall/F1, macro-F1, weighted kappa, calibration and abstention/coverage. Compare annotator agreement; do not score unverified spreadsheet fields as ground truth. |
| Qwen2.5-VL descriptions | Blind human review against source images and annotation references; factual correctness, unsupported-claim rate, omission rate, limitation/abstention accuracy and structured-output validity. Evaluate per damage type and image quality. |
| Duplicate detection | Exact-duplicate recall/precision from SHA-256; near-duplicate pair precision/recall at a validation-selected threshold, including transformed/recompressed pairs. This is image reuse detection, not fraud proof. |
| Metadata/integrity | SHA-256 reproducibility; EXIF extraction correctness on test fixtures; missing/corrupt metadata rate; ensure orientation normalization does not change original hash. |
| Runtime | End-to-end and per-stage latency (preprocess, each CV model, association, VLM, serialization), median and p95 on named CPU/GPU, batch size, image dimensions, precision mode and warm/cold state. Also record peak VRAM/RAM and throughput. |

For every metric, state the IoU threshold, confidence threshold, matching rule, averaging method and excluded/uncertain annotations. Report per-class support and confidence intervals (e.g. bootstrap by accident/vehicle group), not only a single aggregate.

## Proposed initial targets (not achieved results)

These are provisional **go/no-go targets** for an initial held-out test experiment, not claims, guarantees or external industry standards. Revisit them after dataset review and label quality checks.

| Capability | Initial target |
|---|---|
| Component detector | mAP@50 >= 0.70 and macro-F1 >= 0.70; inspect every class with fewer than 50 test instances separately. |
| Damage detector | mAP@50 >= 0.60, mAP@50:95 >= 0.30, and overall precision and recall >= 0.70 at the selected operating point. Require per-class recall >= 0.50 for supported classes or clearly mark that class as unsupported. |
| Damage masks | Mask mAP@50 >= 0.50 and mean IoU >= 0.50 on the locked set, with per-class reporting and a separate small/fine-damage breakdown. |
| Damage-to-component association | Macro-F1 >= 0.75 on clear, paired cases; report ambiguous/abstain coverage. Do not force predictions to meet this target. |
| Severity | Macro-F1 >= 0.70 and weighted kappa >= 0.60 against adjudicated labels, with annotator agreement reported. Only evaluate after rubric and labels are validated. |
| Qwen visual description | >= 90% factual agreement on a human-reviewed sample, unsupported visual-claim rate <= 2%, and valid structured output >= 99%. Sample size and confidence intervals must be reported; fail closed if unsupported claims exceed gate. |
| GPU latency | YOLO component + damage stages <= 250 ms/image at 640px, batch 1, on a named GPU after warm-up; report VLM latency separately and do not imply it meets the detector budget. |

If the test set is too small or class support is sparse for a stable estimate, report the uncertainty and defer the gate rather than loosening it post hoc. Targets do not authorize deployment or automatic claims decisions.

## Model comparisons and error analysis

- Compare YOLOv8n and YOLOv8s on identical group splits/configuration; add YOLOv8m only where GPU resources permit.
- Compare a damage detector against a damage segmenter using both boxes and masks, and compare the component segmentation model against derived component boxes.
- Report AP and recall separately for tiny scratches/cracks, occluded regions, glare/low light, distance, viewpoint and damaged-but-unlabeled content.
- Generate human-review error galleries with source references: false positives on reflections/dirt, missed tiny damage, wrong class, poor mask boundaries, wrong component association and uncertain severity.
- Evaluate VLM descriptions with blinded reviewers and annotated counterexamples; do not let the VLM adjudicate its own correctness.
- Record PR curves, confusion matrices, calibration, per-group bootstrap intervals, latency/resource results and model/data hashes.
