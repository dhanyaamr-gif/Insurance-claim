# Phase 2 — Photograph Analysis Architecture Proposal

**Status:** proposed only. No inference code or model training was started.

## Recommended pipeline

```text
Photograph bytes
  -> validate image / retain immutable original / SHA-256
  -> read EXIF safely and normalize orientation for analysis
  -> exact and near-duplicate checks (SHA-256, perceptual hash; optional embedding)
  -> component model: component boxes + masks + confidence
  -> damage model: damage boxes + masks + type + confidence
  -> conservative spatial damage-to-component association
  -> optional Qwen2.5-VL contextual description from image and grounded detections
  -> schema validation, evidence limitations, provenance and model versions
  -> structured JSON for later cross-evidence verification
```

Integrity hashing and metadata extraction belong at ingestion, before image transformations or VLM use. Preserve original bytes and record hashes for derived/resized images separately. Metadata may contain location, device or time information; access and retention should be minimized.

## Separate versus combined models

### Initial recommendation: separate specialist models

Use two independent YOLOv8n-seg models initially: one trained on component masks (Carparts-Seg), and one trained on damage regions/types (CarDD only after official PIC Lab approval and annotation audit). Do not use VehiDE initially; it remains a later improvement/external-validation candidate. The datasets use different class vocabularies and do not provide same-image joint labels. A single model trained by merely concatenating their annotations would confuse unlabeled objects with background and create false negatives.

Separate models also allow independent class taxonomies, confidence thresholds, datasets, evaluation and updates. The initial component and damage models are both YOLOv8n-seg. Component boxes are derived from masks when a box interface is needed. A detection-only model is not part of this initial architecture.

### When a combined model may be beneficial

A shared-backbone/multi-head model may reduce compute and align detections, but only after creating a genuinely co-annotated dataset that labels both damage and vehicle parts on the same images. Compare it to the independent-model pipeline for:

- damage/component recall and localization;
- association accuracy and abstention;
- latency and GPU memory;
- robustness when one task is occluded or out of distribution.

Do not choose a combined model solely because it requires one inference call.

## Damage-to-component association

For each damage mask, compare its overlap with visible component masks. Rank candidate parts by intersection-over-damage area and intersection-over-union, with geometry/view constraints where available. Return the best component only above a threshold calibrated on a paired, manually reviewed set. If masks overlap several parts, the component is cropped/occluded, or no part clears the threshold, return `unknown`/`ambiguous` rather than guessing.

Boxes may support a fallback association, but must be marked lower-confidence. This relation is a geometric hypothesis, not a causal or mechanical conclusion. Association performance needs its own ground-truth set.

## Visible severity

Do not use a VLM description as a severity label by itself. A future severity classifier should be trained only on a documented expert rubric and object-level labels. Keep severity distinct from damage type, affected-area fraction, repairability, structural integrity and payout. Include a no-assessment/uncertain state and source image references.

## Qwen2.5-VL role

Use Qwen2.5-VL after deterministic CV inference for a constrained second-look description: visible region, uncertainty, occlusion and whether the model's description is supported by the photograph. Pass original image plus detector crops/overlays as context, but do not treat overlays as independent evidence. The VLM must not invent component identity, infer internal/mechanical damage, certify severity, verify authenticity or decide eligibility. Validate its response against a strict schema and retain model ID, prompt version and image references.

Qwen output is assistive narrative; detector results and validated source provenance remain explicit. Use a human-reviewed sample to assess groundedness before enabling it in the pipeline.

## Structured output contract

Extend the existing `schemas/image_analysis.py` schema only when implementing this module. The validated JSON should carry:

- image/evidence ID and original SHA-256;
- dimensions, safe EXIF fields and metadata limitations;
- component class, bbox/mask reference, confidence and model version;
- damage type, bbox/mask reference, confidence and model version;
- associated component, association method/score and ambiguity;
- optional visible-severity label, rubric version, annotator/model provenance, and uncertainty;
- duplicate indicators (exact hash and near-duplicate score/source if permitted);
- VLM description, prompt/model version and explicit evidence limitations;
- source references and status/abstention fields.

Do not write a pipeline that changes the existing shared schema until Stage 2.1 is approved and implementation begins.
