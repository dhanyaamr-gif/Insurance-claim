"""Validate, copy and normalize an already split YOLO segmentation dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
from datetime import datetime, timezone
from pathlib import Path

import yaml

if __package__:
    from .dataset_utils import (
        image_files,
        label_path_for,
        load_names,
        parse_yolo_segmentation,
    )
    from .validate_annotations import validate
else:
    from dataset_utils import (
        image_files,
        label_path_for,
        load_names,
        parse_yolo_segmentation,
    )
    from validate_annotations import validate

SEED = 42


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare(source: Path, output: Path, config_path: Path, derive_bboxes: bool = False) -> dict:
    random.seed(SEED)
    names = load_names(config_path)
    source_report = validate(source, config_path)
    if source_report["status"] != "passed":
        raise ValueError(f"Source validation failed with {source_report['errors']} error(s); see validation report first.")
    existing_files = [path for path in output.rglob("*") if path.is_file() and path.name != ".gitkeep"] if output.exists() else []
    if existing_files:
        raise FileExistsError(f"Refusing to overwrite non-empty processed dataset: {output}")

    hash_splits: dict[str, str] = {}
    split_files = {}
    for split in ("train", "val", "test"):
        src_images = source / "images" / split
        files = image_files(src_images)
        if not files:
            raise ValueError(f"Split {split!r} contains no images.")
        split_files[split] = files
        for image_path in files:
            digest = file_hash(image_path)
            prior_split = hash_splits.get(digest)
            if prior_split is not None and prior_split != split:
                raise ValueError(f"Exact duplicate crosses {prior_split!r} and {split!r}: {image_path}")
            hash_splits[digest] = split

    output.mkdir(parents=True, exist_ok=True)
    copied = {}
    for split in ("train", "val", "test"):
        src_images, src_labels = source / "images" / split, source / "labels" / split
        dst_images, dst_labels = output / "images" / split, output / "labels" / split
        dst_images.mkdir(parents=True, exist_ok=True)
        dst_labels.mkdir(parents=True, exist_ok=True)
        files = split_files[split]
        for image_path in files:
            relative = image_path.relative_to(src_images)
            shutil.copy2(image_path, dst_images / relative)
            label = label_path_for(image_path, src_images, src_labels)
            if label.is_file():
                target_label = (dst_labels / relative).with_suffix(".txt")
                target_label.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(label, target_label)
                if derive_bboxes:
                    rows, errors = parse_yolo_segmentation(label, len(names))
                    if errors:
                        raise ValueError(f"Cannot derive bounding boxes from invalid segmentation {label}: {errors}")
                    bbox_dir = output / "labels_bbox" / split
                    bbox_path = (bbox_dir / relative).with_suffix(".txt")
                    bbox_path.parent.mkdir(parents=True, exist_ok=True)
                    bbox_rows = []
                    for row in rows:
                        x1, y1, x2, y2 = row["bbox"]
                        bbox_rows.append(
                            f"{row['class_id']} {(x1 + x2) / 2:.8f} {(y1 + y2) / 2:.8f} "
                            f"{x2 - x1:.8f} {y2 - y1:.8f}"
                        )
                    bbox_path.write_text("\n".join(bbox_rows) + ("\n" if bbox_rows else ""), encoding="utf-8")
        copied[split] = len(files)
    data_yaml = {
        "path": str(output.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": names,
    }
    (output / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")
    acquisition_file = source.resolve().parent.parent / "metadata" / "acquisition.json"
    acquisition = json.loads(acquisition_file.read_text(encoding="utf-8")) if acquisition_file.is_file() else {}
    report = {
        "dataset_root": str(output),
        "source_root": str(source),
        "prepared_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "augmentations_applied": False,
        "split_policy": "Preserved upstream train/val/test partitions; no re-splitting performed.",
        "image_counts_by_split": copied,
        "exact_cross_split_duplicates": 0,
        "bbox_labels_derived": derive_bboxes,
        "source_archive_sha256": acquisition.get("archive_sha256"),
    }
    (output / "preparation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Source YOLO dataset root with images/ and labels/")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--derive-bboxes", action="store_true", help="Write companion box labels to labels_bbox/.")
    args = parser.parse_args()
    report = prepare(args.source, args.output, args.config, args.derive_bboxes)
    serialized = json.dumps(report, indent=2)
    print(serialized)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(serialized + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
