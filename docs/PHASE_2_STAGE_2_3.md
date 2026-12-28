# Stage 2.3 — EXP-01 component segmentation runbook

## Status

EXP-01 is prepared but has **not** been trained. There is no trained checkpoint or measured model result in this workspace. Run only the Colab notebook on a GPU; do not use the test split until the final checkpoint is selected and frozen.

## Transfer the processed data to Google Drive (Windows)

From the project root in PowerShell, create a ZIP of the processed directory. This packages only processed images, YOLO polygon labels and `data.yaml`; the local raw source remains untouched.

```powershell
python -c "from shutil import make_archive; make_archive(r'datasets\accident_images\carparts_seg\carparts_processed', 'zip', root_dir=r'datasets\accident_images\carparts_seg\processed')"
```

Upload the resulting `datasets\accident_images\carparts_seg\carparts_processed.zip` in a browser to Google Drive at:

```text
My Drive/Insurance-Claims-Investigator/datasets/accident_images/carparts_seg/carparts_processed.zip
```

Create these Drive folders if absent. Do not edit the source project’s `processed` tree, class IDs, labels, or split membership. The ZIP is extracted to Colab `/content/carparts_processed`; its YAML is rebased there while preserving names and splits.

## Run the Colab notebook

1. Open `notebooks/04_component_segmentation_training.ipynb` in Colab (upload/open from Drive or use Colab's File > Upload notebook).
2. Select **Runtime > Change runtime type > GPU**, save, then **Runtime > Run all**. The first cell fails closed if CUDA is unavailable.
3. Approve Google Drive mounting and confirm the archive path printed by the notebook. If the ZIP is elsewhere, update `ARCHIVE_PATH` in cell 4 only.
4. Let the integrity scan finish. It verifies all images and polygon labels, confirms IDs/names and reserved ID 18, and checks published split counts. It does not derive new splits.
5. Inspect the class chart, annotation overlays, and three manually reviewed pHash candidate pairs. No candidate images are removed.
6. EXP-01 uses `yolov8n-seg.pt`, pretrained initialization, 50 epochs, 640 image size, batch 8, patience 15, optimizer `auto`, seed 42, GPU 0, AMP requested, checkpoint saves, and configurable workers. If batch 8 causes a real GPU out-of-memory failure, preserve the incomplete attempt, restart the runtime, set `BATCH_SIZE=4` and `ATTEMPT_SUFFIX='_batch4'` (or equivalent), and rerun. The notebook records both changes and does not overwrite the failed attempt. No other automatic config change is made.
7. Checkpoint, `results.csv`, `args.yaml`, validation plots, metrics, and report are written directly to:

```text
My Drive/Insurance-Claims-Investigator/experiments/component_segmentation/EXP-01_yolov8n_seg/
```

Drive-backed writes persist across Colab disconnects. Do not rerun training into an existing non-empty experiment folder.
8. Validation metrics and validation-only sample predictions are generated after training. The final test evaluation cell remains disabled. Do not enable it until the final model-selection decision is recorded; evaluate test once only.
9. Download or sync `weights/best.pt` to the project’s local `experiments/component_segmentation/EXP-01_yolov8n_seg/weights/best.pt` after the run. Do not rename the pretrained `yolov8n-seg.pt` file as a trained checkpoint.
10. Send the actual `metrics.json`, `experiment_report.md`, `args.yaml`, `results.csv`, and relevant validation plots before choosing any larger model or next training run.

## EXP-01 artifact layout

The notebook populates this structure after training. The tracked `.gitkeep` files only prepare directories; they are not model artifacts or training results.

```text
experiments/
└── component_segmentation/
    └── EXP-01_yolov8n_seg/
        ├── weights/best.pt, last.pt
        ├── results.csv
        ├── args.yaml
        ├── metrics.json
        ├── confusion_matrix.png
        ├── training_curves.png
        ├── predictions/
        └── experiment_report.md
```

`metrics.json` records box and mask precision, recall, F1, mAP@50, mAP@50:95, per-class results, final-epoch losses, validation inference latency, GPU memory, actual configuration, and training duration. No generic accuracy percentage is reported. Any weak-class explanation is identified as a hypothesis pending error review.

## Local inference (after transferring trained best.pt)

From the project root, install project requirements in the selected Python environment, then run one or multiple image files:

```powershell
python scripts\predict_components.py --source "C:\path\to\vehicle.jpg" --checkpoint experiments\component_segmentation\EXP-01_yolov8n_seg\weights\best.pt
python scripts\predict_components.py --source "C:\path\to\front.jpg" "C:\path\to\rear.jpg" --checkpoint experiments\component_segmentation\EXP-01_yolov8n_seg\weights\best.pt
python scripts\predict_components.py --source "C:\path\to\photos" --recursive --checkpoint experiments\component_segmentation\EXP-01_yolov8n_seg\weights\best.pt
```

The CLI refuses to run when the checkpoint is absent or its taxonomy differs from `configs/carparts_dataset.yaml`. JSON detections include class ID/name, reserved-class status, confidence, pixel XYXY boxes and pixel-coordinate mask polygons. Annotated copies and a JSON report are saved under `outputs/component_segmentation/` by default. Reserved class ID 18 remains named `object` and is marked non-component; class IDs are not remapped.
