# Dataset Registry

Dataset facts below are sourced from the original dataset page, paper, or repository where possible. "Not reported" means no primary-source value was verified; it does not mean zero. Datasets have not been downloaded, and availability does not imply permission for the intended use.

## Accident photograph candidates

| Dataset | Images / instances | Labels and annotations | Terms and access | Main limitations | Project use |
|---|---:|---|---|---|---|
| CarDD | 4,000 images; >9,000 damage instances (paper reports 9,163) | 6 damage types; COCO-style polygon masks and boxes; damage classification, detection, instance segmentation and salient-object maps | Official [CarDD page](https://cardd-ustc.github.io/) requires submission of its licensing form before access. Rights are subject to Flickr/Shutterstock source terms; do not treat as unrestricted or commercially cleared. | No component labels. The paper mentions image-level supplementary severity/magnitude information, but its label rubric and per-instance applicability need inspection before it is treated as severity ground truth. Small damage instances and class imbalance. | Primary candidate for damage detection/segmentation, conditional on licensing and annotation audit. |
| Ultralytics Carparts-Seg | Publisher: 3,833 images; **local: 3,833 images, 32,658 polygon instances** | 22 component classes with masks; bounding boxes derived from polygons for optional companion labels. Local class/image/instance counts and validation details are below. The YAML includes reserved compatibility class `object` (ID 18), with zero local instances. | [Official docs](https://docs.ultralytics.com/datasets/segment/carparts-seg/), [dataset YAML](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/carparts-seg.yaml), [official archive](https://github.com/ultralytics/assets/releases/download/v0.0.0/carparts-seg.zip). `raw/extracted/LICENSE.txt` states CC BY 4.0; archive is retained and SHA-256 recorded. | Component-only labels; no damage type or severity. Publisher groups source photographs, not verified vehicle/accident identities. | Primary component segmentation source; prepared without augmentation. |
| DSMLR Car-Parts-Segmentation | 500 images; instance count not reported | 18 component classes; COCO annotations with instance masks and boxes. Classes: front/back bumpers and glass, front/back left/right doors, left/right lights, hood, mirrors, tailgate, trunk and wheel. | [Maintainer repository](https://github.com/dsmlr/Car-Parts-Segmentation) and linked [paper](https://link.springer.com/article/10.1007/s40747-021-00397-8). Repository does not clearly state a dataset reuse licence; obtain/verify terms before use. | Small; no damage or severity labels; class distribution and archive size not reported. Image anonymization is described by the maintainer. | Secondary component benchmark or taxonomy cross-check, subject to licence verification. |
| VehiDE | 13,945 high-resolution images; >32,000 instances, as reported by paper | 8 categories: dent, scratch, broken glass, lost parts, punctured, torn, broken lights, non-damage. Paper reports classification, detection, segmentation and salient-object tasks. | [IEEE paper](https://ieeexplore.ieee.org/document/10299490); [author-linked Kaggle dataset](https://www.kaggle.com/datasets/hendrichscullen/vehide-dataset-automatic-vehicle-damage-detection). The primary Kaggle licence and terms were not independently verified in this research; hold pending inspection. | Primary release schema, exact class distribution, archive size, identity grouping and licence need verification. The published split is train/validation; a locked independent test must be created. Does not provide component labels. | Promising larger damage/segmentation candidate if licensing and annotations pass audit. |
| Vehicle Damage Detection: Dataset & Benchmark (Grec et al.) | 2,290 images; repository reports 4,861 boxes in the class table (image counts overlap because images may contain multiple labels) | Scratched, dented, broken; bounding boxes only, annotated in Supervisely. Repository reports 1,623/549/384 images associated with these classes and 3,467/870/524 boxes respectively; confirm counts against the actual manifest. | [Author repository](https://github.com/marcellogrec/vehicle-damage-detection); linked [Harvard Dataverse record](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/MV5EME). Verify the deposited data licence before use. | No masks, vehicle components or ordinal severity. One expert annotator is reported. Real-world logistics context may differ from claims photographs. | Secondary damage-detection benchmark, not a segmentation or severity source. |
| Roboflow Vehicle Damage Severity (Car Damage Severity workspace) | 517 images; no instance count applicable | Multi-label image classification; 12 tags are damage/body-location labels (e.g. dent, damaged bumper/door/headlight), not ordered severity grades. | [Dataset page](https://universe.roboflow.com/car-damage-severity/vehicle-damage-severity); page states CC BY 4.0 and offers versions for download. Verify exact version, attribution and source-image rights. | Despite its title, reviewed labels are not a validated minor/moderate/severe scale. Small and potentially duplicated web collection; image-level labels do not localize damage. | Not suitable as severity ground truth. Candidate only for exploratory multi-label classification after label audit. |

### Stage 2.2 selections and acquisition state

| Dataset | Role / model | Access state | Locally calculated results |
|---|---|---|---|
| Ultralytics Carparts-Seg | Primary component masks; separate YOLOv8n-seg model | Official source and CC BY 4.0 verified; archive acquisition is performed through `scripts/download_carparts.py`. See `docs/PHASE_2_DATASET_ACQUISITION.md`. | Do not copy publisher counts here as local measurements. Populate from `scripts/inspect_dataset.py` after successful extraction. |
| CarDD | Primary damage masks; separate YOLOv8n-seg model | Blocked pending submitting the official license form and receiving PIC Lab approval. Official direct page only; no mirror or data access before permission. | None; archive not acquired. |

VehiDE and other alternatives remain deferred for model improvement and external validation. The selected datasets are not co-annotated, so damage-to-component association requires a separate expert-reviewed paired set.

### Carparts-Seg local audit (calculated from downloaded archive)

The official ZIP CRC check passed. It is 142,118,627 bytes with SHA-256 `071f2fc627ee0ec755a175fce1db1192346e1eb9596de992c99c58783b5968b2`. The actual extracted directory contains the publisher YAML, CC BY 4.0 notice, images and YOLO segmentation labels. Calculated split counts are train 3,156 images / 26,876 instances, validation 401 / 3,421, and test 276 / 2,361. Total: 3,833 images, 3,833 annotation files, 32,658 instances; all images are 640×640.

Raw and processed validation each passed: no missing or orphan labels, empty labels, corrupt images, out-of-range class IDs/coordinates, malformed or degenerate polygons. Exact SHA-256 duplicates: 0. Perceptual hash (64-bit DCT, Hamming threshold ≤8) produced 661 candidate pairs within splits and 0 across splits; candidates are not confirmed duplicates and are retained for manual review. This does not establish vehicle- or accident-level independence because identity/group metadata is unavailable.

| Class | Images containing class | Instances |
|---|---:|---:|
| back_bumper | 1,075 | 1,075 |
| back_door | 388 | 388 |
| back_glass | 1,076 | 1,091 |
| back_left_door | 899 | 899 |
| back_left_light | 897 | 897 |
| back_light | 693 | 886 |
| back_right_door | 954 | 954 |
| back_right_light | 837 | 837 |
| front_bumper | 2,391 | 2,391 |
| front_door | 397 | 397 |
| front_glass | 2,182 | 2,182 |
| front_left_door | 912 | 912 |
| front_left_light | 1,743 | 1,743 |
| front_light | 624 | 861 |
| front_right_door | 924 | 924 |
| front_right_light | 1,741 | 1,741 |
| hood | 2,220 | 2,220 |
| left_mirror | 2,223 | 2,230 |
| object (reserved; not a component) | 0 | 0 |
| right_mirror | 2,307 | 2,314 |
| tailgate | 583 | 583 |
| trunk | 321 | 321 |
| wheel | 3,105 | 6,812 |

## Task-level selection

| Task | Recommended initial data | What it does not establish |
|---|---|---|
| Vehicle component detection | Carparts-Seg (derive boxes from masks); optionally compare the 500-image DSMLR dataset after licensing review | Damage presence, damage type, or severity |
| Damage detection | CarDD; compare VehiDE if its terms and labels are verified; use Grec et al. as a separate domain benchmark | Vehicle component identity |
| Damage segmentation | CarDD as the first candidate; VehiDE only after confirming the primary release's mask format and licence | Component masks or damage severity |
| Damage-to-component association | No reviewed candidate labels both damage instance and named component on the same image. Build a separately expert-annotated paired evaluation set. | Do not infer association from CarDD damage labels alone |
| Visible severity | No reviewed candidate has verified, object-level, rubric-defined severity labels ready for training. Audit CarDD supplementary severity metadata; otherwise collect expert annotations. | Mechanical/structural integrity, repairability, or payout severity |

## Other evidence-source datasets (later phases)

| Area | Candidate | Status and limitations |
|---|---|---|
| Repair invoices | ICDAR2019 SROIE, [official competition page](https://rrc.cvc.uab.es/?ch=13&com=downloads) | 987 receipt images; company/date/address/total fields with OCR annotations. Reported CC BY 4.0. Receipt layout is not a repair invoice and does not provide repair line-item ground truth. |
| Police reports | DSTI [800](https://huggingface.co/datasets/DSTI/traffic-accidents-reports-800) / [5k](https://huggingface.co/datasets/DSTI/traffic-accidents-reports-5k) text collections | Synthetic-style text reports; verify each dataset card's current licence. Useful for schema tests only, not real report accuracy or authenticity verification. |
| Insurance policies | [Insurance Policy Docs Dataset](https://huggingface.co/datasets/bdr-ai-org/insurance-policy-docs-dataset) | Dataset-card licence and synthetic/real provenance require verification. Use for pipeline experiments only until manually checked against authorized policies. |
| Connected claims / fraud | No representative public labelled claim-evidence dataset identified | Requires authorized, de-identified, representative claim-level records and adjudicated labels. Never present synthetic-only metrics as real-world fraud performance. |
| Repair costs | [Open Repair Alliance](https://openrepair.org/open-data/downloads/) | Mixed-product community repair data, primarily not automotive pricing; not suitable as a vehicle repair price target. Verify current data terms before reuse. A verified automotive price source must be acquired. |

## Dataset controls

- Preserve original dataset splits for reproduction, but do not assume they prevent vehicle/accident leakage.
- Before creating project splits, group by accident/vehicle identifiers where present; where absent, detect exact and near duplicates and keep clusters together.
- Hold a final test partition outside all model selection and threshold tuning.
- Record data-source URL, access date, licence evidence, dataset version, hashes, annotation schema, exclusions and transformation history.
- Do not redistribute restricted images, claim documents or derived personal data.
- Keep synthetic, public-web, and authorized real-world evaluation results separate.

## Sources and research notes

- CarDD: Wang, Li and Wu, “CarDD: A New Dataset for Vision-Based Car Damage Detection,” IEEE T-ITS 24(7), 2023, [DOI](https://doi.org/10.1109/TITS.2023.3258480), [paper preprint](https://arxiv.org/abs/2211.00945), [official dataset page](https://cardd-ustc.github.io/).
- Carparts-Seg counts, split, license, classes and archive size are from the [publisher's docs and YAML](https://docs.ultralytics.com/datasets/segment/carparts-seg/).
- Stage 2.2 source verification, download commands, access blockers and processing workflow: [dataset acquisition guide](docs/PHASE_2_DATASET_ACQUISITION.md).
- DSMLR image and annotation details are from its [maintainer repository](https://github.com/dsmlr/Car-Parts-Segmentation).
- VehiDE scale and tasks are from the [IEEE paper](https://ieeexplore.ieee.org/document/10299490); dataset download is linked from the paper to Kaggle.
- Grec et al. dataset characteristics are from the [author repository](https://github.com/marcellogrec/vehicle-damage-detection), which links the Harvard Dataverse deposition.
