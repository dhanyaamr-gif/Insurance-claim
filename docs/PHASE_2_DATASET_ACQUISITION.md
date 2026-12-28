# Stage 2.2 — Dataset acquisition and preparation

## Selected model/data split

- Component segmentation: YOLOv8n-seg on Ultralytics Carparts-Seg.
- Damage segmentation: a separate YOLOv8n-seg model on CarDD, conditional on official permission and annotation audit.
- VehiDE and other sources are deferred. No training or frontend work is part of this stage.

## Carparts-Seg source, terms and acquisition

- Official documentation: https://docs.ultralytics.com/datasets/segment/carparts-seg/
- Official dataset YAML: https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/carparts-seg.yaml
- Official archive: https://github.com/ultralytics/assets/releases/download/v0.0.0/carparts-seg.zip
- Publisher-stated licence: CC BY 4.0. Attribute Gianmarco Russo and Ultralytics; retain the licence/source attribution with derived work.
- Publisher reports about 142 MB, 3,833 images, and source-photo-grouped train/val/test partitions of 3,156/401/276. Class IDs 0–22 are preserved; ID 18 (`object`) is reserved compatibility metadata, not a component.

From the project root, run:

```powershell
python scripts\download_carparts.py
```

The script downloads only from the publisher's official release, streams to a temporary file, validates the ZIP CRC and safe member paths, extracts under `datasets\accident_images\carparts_seg\raw\extracted`, refuses to overwrite an existing archive/extraction, and writes byte size and SHA-256 to `metadata\acquisition.json`. To verify without extracting, add `--no-extract`. Use `--force-download` only when intentionally replacing an existing archive; an existing extraction is never overwritten. The archive is preserved as the raw original. The archive's `LICENSE.txt` confirms CC BY 4.0, credits Gianmarco Russo's original dataset, and notes Ultralytics' mask and split revisions.

The extracted archive has `images/{train,val,test}` and `labels/{train,val,test}` directly under `raw\extracted`, along with the publisher YAML and license notice. Inspect the actual layout before preparing:

```powershell
Get-ChildItem datasets\accident_images\carparts_seg\raw\extracted\images
```

Then set `SOURCE` to the extracted folder containing `images\` and `labels\` and run the validation, inspection, duplicate scan, and preparation commands shown below. These reports, not the publisher's summary counts, are the source for locally calculated statistics.

## CarDD access gate

The official page links a Google Drive dataset but explicitly says to complete and submit the licensing form first. The form says prior PIC Lab consent is required for research use; commercial use requires authorization, and redistribution is restricted. The official form lists Xinkuang Wang at `wangxk0624@mail.ustc.edu.cn` as the submission contact. Complete and send the form yourself with accurate intended-use details, then wait for approval and the official download link. This project will not bypass the gate, access the Drive item directly, or use mirrors. No CarDD data has been downloaded. Store the approval/terms record in the private metadata directory before using any received archive.

The CarDD processed folder convention is also YOLO `images/{train,val,test}` and `labels/{train,val,test}`. Do not invent its split or class map: inspect the approved release's COCO categories, annotations, and published splits. Convert each original COCO split separately with `scripts\convert_coco_to_yolo.py`; conversion refuses RLE and disconnected multipolygons rather than silently changing masks. Preserve the received original archive and annotations under `cardd\raw`.

## Processing workflow

From the project root (PowerShell):

```powershell
$source = "datasets\accident_images\carparts_seg\raw\extracted"
python scripts\validate_annotations.py --root $source --config configs\carparts_dataset.yaml --report datasets\accident_images\carparts_seg\metadata\raw_validation.json
python scripts\inspect_dataset.py --root $source --config configs\carparts_dataset.yaml --output datasets\accident_images\carparts_seg\metadata\exploration
python scripts\detect_duplicates.py --root $source --output datasets\accident_images\carparts_seg\metadata\duplicates.json
python scripts\prepare_datasets.py --source $source --output datasets\accident_images\carparts_seg\processed --config configs\carparts_dataset.yaml --report datasets\accident_images\carparts_seg\metadata\preparation.json --derive-bboxes
python scripts\validate_annotations.py --root datasets\accident_images\carparts_seg\processed --config datasets\accident_images\carparts_seg\processed\data.yaml --report datasets\accident_images\carparts_seg\metadata\processed_validation.json
```

Preparation preserves the official splits and does not augment or modify the raw copy. `--derive-bboxes` writes optional companion box labels to `labels_bbox/{train,val,test}`; the main `labels/` remain YOLO segmentation polygons. SHA-256 detects exact copies; a 64-bit DCT perceptual hash flags candidate near duplicates at Hamming distance ≤8. For the downloaded set, there were 0 exact duplicate groups, 661 perceptual candidate pairs within splits, and 0 cross-split candidate pairs. Candidates are not confirmed duplicates; review them manually. No vehicle identity/accident grouping metadata was available, so this check cannot establish identity-level leakage absence.

The inspection tool writes JSON totals and per-class image/instance counts, image dimensions, class charts, and deterministic annotation-overlay examples. Validation reports missing/empty/orphan labels, corrupt images, class-ID/range errors, malformed/degenerate polygons, non-finite/out-of-range coordinates, and split counts. Missing labels are errors; empty label files remain permitted for negative images.

## Carparts Colab training notebook

Open `notebooks/04_component_segmentation_training.ipynb` in Google Colab, choose a GPU runtime, mount Drive, and point `DATA_YAML` at the prepared dataset `data.yaml`. Run cells 1–5 to check GPU, install packages, load and validate data, and inspect annotations. Training cells use `yolov8n-seg.pt`, 50 epochs, 640 image size, batch 8 (manually lower it if GPU memory is insufficient), patience 15, seed 42, and `optimizer="auto"`. Evaluation uses validation for metrics and the independent `test` split only after training. Training cells have not been executed.

## Workspace layout

`datasets/accident_images/` is kept as requested. Carparts-Seg raw and processed data, its metadata, CarDD raw/processed paths, and an evaluation metadata location are separate. The archive and extracted original belong only under `raw`; only validated copies/conversions belong under `processed`. Empty folder markers are tracked, not downloaded image data. CarDD stays structurally prepared but empty until approval.
