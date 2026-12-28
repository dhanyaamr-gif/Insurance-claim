# Phase 2.1 — Accident Photograph Dataset Research

**Status:** research complete; no dataset has been downloaded.  
**Scope:** component detection, damage detection, damage segmentation, damage-to-component association and visible severity. No video, invoice, policy or frontend work is included.

## Executive recommendation

Use different data for the two visual vocabularies:

1. **Components:** start with Ultralytics Carparts-Seg (3,833 images, component masks, CC BY 4.0 as stated by publisher). Derive boxes from masks for a detector baseline, but evaluate the mask-capable model as well.
2. **Damage:** request CarDD access through its official licensing form. Its 4,000 images, over 9,000 damage instances, six damage types, boxes and polygon masks make it the most directly documented candidate. Its source-photo rights are restricted; secure permission for the planned use before downloading or training.
3. **Scale/transfer check:** consider VehiDE only after confirming the primary Kaggle dataset's licence, annotation schema and identity/split details. The paper reports 13,945 high-resolution images and over 32,000 instances, but its release conditions and archive details need verification.
4. **Severity and association:** neither component and damage semantics nor severity should be inferred by combining labels that were never co-annotated. Build a small, expert-reviewed paired dataset for association and a separate rubric-driven severity set. This is annotation, not a synthetic substitute.

## Comparison

| Candidate | Official source / access | Licence | Size / annotations | Labels and format | Boxes | Masks | Components | Damage types | Severity | Quality, imbalance and limitations | Fit |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **CarDD** | [Official page](https://cardd-ustc.github.io/); fill and submit its [licensing form](https://cardd-ustc.github.io/docs/CarDD_license.pdf) to request the download link. The page also links a Google Drive item, but explicitly instructs applicants to complete licensing first. | Not an unrestricted open licence. Official access is subject to the licensing form and original Flickr/Shutterstock terms; reported as non-commercial research/education. Obtain written authorization for the intended use. | 4,000 high-resolution images, >9,000 annotated instances (paper reports 9,163). Original archive size is not stated on the official page. | Six labels: dent, scratch, crack, glass shatter, lamp broken, tire flat. COCO-style instances: category, bbox and polygon contour; paper also describes binary saliency maps. | Yes | Yes, instance contours | **No** | Yes | Paper mentions damage magnitude and a supplementary per-image spreadsheet with severity information. Its scale, annotator rubric and alignment to individual instances need direct audit; not validated severity labels yet. | High-resolution images; many small scratches/cracks and imbalance are reported. Not vehicle/accident grouped in the published description. Image source rights and exact split grouping need checking. | **Best first damage detection + segmentation candidate, pending permission and audit.** |
| **Ultralytics Carparts-Seg** | [Official docs](https://docs.ultralytics.com/datasets/segment/carparts-seg/), [YAML](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/carparts-seg.yaml), [official archive, 142 MB](https://github.com/ultralytics/assets/releases/download/v0.0.0/carparts-seg.zip). | CC BY 4.0 stated by publisher. | 3,833 images; 3,156 train / 401 validation / 276 test. Instance count not published. | 22 actual component categories; the YAML includes a reserved `object` compatibility class in addition. YOLO segmentation labels. | Derivable from masks | Yes | **Yes** | **No** | **No** | Exterior vehicle photos, views and part granularity are useful. Class frequency is not specified in reviewed docs. Updated publisher splits group source photographs, not necessarily every image of the same vehicle or accident. | **Best first component dataset.** |
| **DSMLR Car-Parts-Segmentation** | [Maintainer repository](https://github.com/dsmlr/Car-Parts-Segmentation); paper: [Evaluation of deep learning algorithms for semantic segmentation of car parts](https://link.springer.com/article/10.1007/s40747-021-00397-8). | Repository does not clearly specify a dataset reuse licence; request/verify permission before use. | 500 images; mask/box instance counts and archive size not reported. | 18 classes in COCO annotations: front/back bumper and glass, front/back left/right door, front/back left/right light, hood, left/right mirror, tailgate, trunk and wheel. | Yes | Yes | **Yes** | **No** | **No** | Sedans, pickups and SUVs with multiple views; images described as anonymized. Small dataset and class distribution not disclosed. | Additional component baseline/taxonomy comparison only, subject to licence. |
| **VehiDE** | [IEEE paper](https://ieeexplore.ieee.org/document/10299490); [paper-linked Kaggle dataset](https://www.kaggle.com/datasets/hendrichscullen/vehide-dataset-automatic-vehicle-damage-detection). Use the paper's dataset link; Kaggle account/access may be required. | Primary dataset licence not conclusively verified from the original dataset page in this research. A later derivative's licence statement is not proof of the original terms. Hold pending primary-page review. | 13,945 high-resolution images, >32,000 instances per paper. Original archive size not verified. | 8 categories: dent, scratch, broken glass, lost parts, punctured, torn, broken lights and non-damage. Paper reports classification, detection, segmentation and SOD. Must inspect released annotation format; do not assume a derivative's schema is original. | Supported by paper task | Supported by paper task; confirm released masks | **No** | Yes | Supplementary image metadata reportedly includes damage severity, but label definition and per-instance status are not verified. | High-resolution images reported. Published partition described as train/validation; no independent test. Class balance, vehicle grouping and archive size need manifest audit. | Promising larger damage set after licence/schema verification; not first download until blockers cleared. |
| **Grec et al., Vehicle Damage Detection: Dataset & Benchmark** | [Author repository](https://github.com/marcellogrec/vehicle-damage-detection), linked [Harvard Dataverse DOI](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/MV5EME). | Verify the actual Dataverse deposit licence before reuse; do not infer it from public repository visibility. | 2,290 images; repository reports 4,861 bounding boxes across classes. | Scratched, dented, broken; Supervisely bbox annotations. Images may include multiple damages. | Yes | No | **No** | Yes, broad 3-class | **No** | RGB logistics/transport operation imagery, common resolution reported as 1280×719. One expert annotator reported. Domain shift and no masks/component association. | Secondary detection benchmark and generalization check after licence review. |
| **Roboflow “Vehicle Damage Severity”** | [Dataset page](https://universe.roboflow.com/car-damage-severity/vehicle-damage-severity), with versioned download. | Page states CC BY 4.0; verify selected version and underlying-image rights/attribution. | 517 images; no object-instance count. | 12 image-level tags such as dent and damaged bumper/door/headlight; multi-label classification. | No | No | Some body-location tags, not localized part annotations | Coarse tags | **No verified ordinal severity classes**, despite its name | Small image-level dataset; no objective severity levels or localization. | **Reject for severity ground truth**; optionally audit for exploratory image-tag classification. |

### Direct answers by task

- **Component detection:** Carparts-Seg, with boxes derived from component masks. Do not mix component and damage labels without paired annotations.
- **Damage detection:** CarDD first; VehiDE as a conditional, larger comparison; Grec et al. as a bbox-only, different-domain benchmark.
- **Damage segmentation:** CarDD first; VehiDE only after checking original released contours/masks and terms.
- **Damage-to-component association:** none of the reviewed datasets proves this relation. CarDD marks damage regions but not named parts; Carparts-Seg marks parts but not damage. Annotate overlap/part attribution on a separate paired evaluation subset.
- **Visible severity:** no reviewed dataset is ready as reliable object-level severity ground truth. CarDD/VehiDE spreadsheet fields are leads to audit, not permission to assume a standardized scale. Roboflow's listed labels are damage/body tags, not severity levels.

## Severity annotation plan

If existing supplementary labels do not pass a documented audit:

1. Define an **exterior-visible-only** ordinal rubric with automotive body repair reviewers. Example: `minor` = localized cosmetic mark; `moderate` = clearly visible panel deformation/cracking or larger affected area; `severe_visible` = extensive visible exterior breakage/deformation. This is a proposed annotation rubric, not a model result or a mechanical safety classification.
2. Label each damage instance, not only the whole image. Record damage type, affected component when unambiguous, view quality/occlusion, and an `uncertain` option.
3. Have at least two trained annotators label the same calibration and evaluation subset independently; adjudicate disagreements and report weighted Cohen's kappa or Krippendorff's alpha.
4. Keep damage type, affected area, and severity as separate fields. Do not use repair cost, hidden mechanical condition, or an LLM's unverified impression as severity ground truth.
5. Do not assign severity when the photograph lacks scale, visibility or context. Keep that case `INSUFFICIENT_EVIDENCE`.

## Download/selection gate

Before any download, confirm per dataset:

- written use terms (especially CarDD, VehiDE, Grec et al. and DSMLR);
- checksum, archive size, image count, annotation count and exact schema;
- exact source-image grouping and duplicate/near-duplicate rate;
- class counts and image resolution distribution;
- whether the published splits are source-, vehicle- or accident-disjoint.

**No large dataset was downloaded for this stage.** Carparts-Seg's published archive is about 142 MB. CarDD and VehiDE primary archive sizes were not verified, so budget them as unknown rather than repeating third-party size claims. For a cloud experiment, reserve **50–100 GB** working storage for raw data, converted annotations, cache, checkpoints and exports; this is a planning allowance, not a measured dataset size. Keep local storage untouched until access is approved.
