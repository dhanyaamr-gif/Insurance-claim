import json
from pathlib import Path

import yaml
from PIL import Image

from scripts.convert_coco_to_yolo import convert
from scripts.prepare_datasets import prepare
from scripts.validate_annotations import validate


def _write_yolo_dataset(root: Path, config: Path) -> None:
    config.write_text(yaml.safe_dump({"names": {0: "part"}}), encoding="utf-8")
    for index, split in enumerate(("train", "val", "test")):
        image_dir = root / "images" / split
        label_dir = root / "labels" / split
        image_dir.mkdir(parents=True)
        label_dir.mkdir(parents=True)
        Image.new("RGB", (20, 20), (index * 80, 10, 10)).save(image_dir / f"{split}.jpg")
        (label_dir / f"{split}.txt").write_text("0 0.1 0.1 0.8 0.1 0.8 0.8 0.1 0.8\n", encoding="utf-8")


def test_validate_accepts_normalized_polygons_and_reports_counts(tmp_path: Path) -> None:
    root = tmp_path / "source"
    config = tmp_path / "data.yaml"
    _write_yolo_dataset(root, config)

    report = validate(root, config)

    assert report["status"] == "passed"
    assert report["splits"]["train"]["annotations"] == 1
    assert report["splits"]["train"]["class_images"] == {"part": 1}


def test_validate_rejects_out_of_range_and_degenerate_polygons(tmp_path: Path) -> None:
    root = tmp_path / "source"
    config = tmp_path / "data.yaml"
    _write_yolo_dataset(root, config)
    labels = root / "labels" / "train" / "train.txt"
    labels.write_text(
        "0 0 0 0.5 0.5 1.2 0.1\n0 0.1 0.1 0.2 0.2 0.3 0.3\n",
        encoding="utf-8",
    )

    report = validate(root, config)

    assert report["status"] == "failed"
    assert report["splits"]["train"]["invalid_annotation_rows"] == 2


def test_validate_treats_missing_labels_as_errors_but_allows_empty_negative_labels(tmp_path: Path) -> None:
    root = tmp_path / "source"
    config = tmp_path / "data.yaml"
    _write_yolo_dataset(root, config)
    label = root / "labels" / "train" / "train.txt"
    label.unlink()

    missing_report = validate(root, config)
    assert missing_report["status"] == "failed"
    assert missing_report["splits"]["train"]["label_files_missing"] == 1

    label.write_text("", encoding="utf-8")
    empty_report = validate(root, config)
    assert empty_report["status"] == "passed"
    assert empty_report["splits"]["train"]["empty_label_files"] == 1


def test_coco_polygon_conversion_normalizes_coordinates(tmp_path: Path) -> None:
    images = tmp_path / "coco_images"
    images.mkdir()
    Image.new("RGB", (20, 10), "white").save(images / "sample.jpg")
    annotation_file = tmp_path / "instances.json"
    annotation_file.write_text(
        json.dumps(
            {
                "images": [{"id": 3, "file_name": "sample.jpg", "width": 20, "height": 10}],
                "categories": [{"id": 8, "name": "dent"}],
                "annotations": [
                    {"id": 9, "image_id": 3, "category_id": 8, "segmentation": [[2, 1, 18, 1, 18, 9, 2, 9]]}
                ],
            }
        ),
        encoding="utf-8",
    )

    report = convert(annotation_file, images, tmp_path / "converted", "train", "test")

    assert report["images"] == 1
    assert (tmp_path / "converted" / "images" / "train" / "sample.jpg").is_file()
    assert (tmp_path / "converted" / "labels" / "train" / "sample.txt").read_text(encoding="utf-8").startswith(
        "0 0.10000000 0.10000000"
    )


def test_coco_converter_rejects_rle_and_disconnected_polygons(tmp_path: Path) -> None:
    images = tmp_path / "coco_images"
    images.mkdir()
    Image.new("RGB", (20, 10), "white").save(images / "sample.jpg")
    annotation_file = tmp_path / "instances.json"
    annotation_file.write_text(
        json.dumps(
            {
                "images": [{"id": 3, "file_name": "sample.jpg", "width": 20, "height": 10}],
                "categories": [{"id": 8, "name": "dent"}],
                "annotations": [
                    {"id": 9, "image_id": 3, "category_id": 8, "segmentation": {"counts": "encoded", "size": [10, 20]}}
                ],
            }
        ),
        encoding="utf-8",
    )

    try:
        convert(annotation_file, images, tmp_path / "converted", "train", "test")
    except ValueError as exc:
        assert "polygon masks only" in str(exc)
    else:
        raise AssertionError("RLE input must not be silently converted.")


def test_preparation_preserves_splits_and_derives_box_labels(tmp_path: Path) -> None:
    source = tmp_path / "source"
    output = tmp_path / "processed"
    config = tmp_path / "data.yaml"
    _write_yolo_dataset(source, config)

    report = prepare(source, output, config, derive_bboxes=True)

    assert report["image_counts_by_split"] == {"train": 1, "val": 1, "test": 1}
    assert report["augmentations_applied"] is False
    assert (output / "labels_bbox" / "train" / "train.txt").read_text(encoding="utf-8").startswith("0 0.45000000")
    assert (source / "images" / "train" / "train.jpg").is_file()
