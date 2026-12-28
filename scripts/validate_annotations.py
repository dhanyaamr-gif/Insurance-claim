"""Validate YOLO instance-segmentation images, label files, classes and polygons."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from PIL import Image, UnidentifiedImageError

if __package__:
    from .dataset_utils import (
        image_files,
        label_path_for,
        load_names,
        parse_yolo_segmentation,
    )
else:
    from dataset_utils import (
        image_files,
        label_path_for,
        load_names,
        parse_yolo_segmentation,
    )


def validate(root: Path, config: Path) -> dict:
    names = load_names(config)
    issues: list[dict[str, str]] = []
    split_results = {}
    for split in ("train", "val", "test"):
        images_dir = root / "images" / split
        labels_dir = root / "labels" / split
        if not images_dir.is_dir() or not labels_dir.is_dir():
            issues.append(
                {
                    "type": "missing_split_directory",
                    "path": str(root / split),
                    "detail": "Each split requires images/<split> and labels/<split> directories.",
                }
            )
        images = image_files(images_dir)
        class_instances: Counter[int] = Counter()
        class_images: Counter[int] = Counter()
        missing_labels = 0
        empty_labels = 0
        corrupt_images = 0
        invalid_labels = 0
        for image_path in images:
            try:
                with Image.open(image_path) as image:
                    image.verify()
            except (OSError, UnidentifiedImageError, ValueError) as exc:
                corrupt_images += 1
                issues.append({"type": "corrupt_image", "path": str(image_path), "detail": str(exc)})
                continue
            label_path = label_path_for(image_path, images_dir, labels_dir)
            if not label_path.is_file():
                missing_labels += 1
                issues.append({"type": "missing_annotation", "path": str(label_path), "detail": "No matching label file"})
                continue
            rows, errors = parse_yolo_segmentation(label_path, len(names))
            if errors:
                invalid_labels += len(errors)
                issues.extend({"type": "invalid_annotation", "path": str(label_path), "detail": error} for error in errors)
            elif not rows:
                empty_labels += 1
            classes_in_image = set()
            for row in rows:
                class_instances[row["class_id"]] += 1
                classes_in_image.add(row["class_id"])
            for class_id in classes_in_image:
                class_images[class_id] += 1
        image_stems = {path.relative_to(images_dir).with_suffix("").as_posix().casefold() for path in images}
        orphan_labels = [
            label
            for label in labels_dir.rglob("*.txt")
            if label.relative_to(labels_dir).with_suffix("").as_posix().casefold() not in image_stems
        ] if labels_dir.exists() else []
        if orphan_labels:
            issues.extend({"type": "orphan_annotation", "path": str(path), "detail": "No image with matching stem"} for path in orphan_labels)
        split_results[split] = {
            "images": len(images),
            "annotations": sum(class_instances.values()),
            "label_files_missing": missing_labels,
            "empty_label_files": empty_labels,
            "corrupt_images": corrupt_images,
            "invalid_annotation_rows": invalid_labels,
            "orphan_label_files": len(orphan_labels),
            "class_instances": {names[class_id]: count for class_id, count in sorted(class_instances.items())},
            "class_images": {names[class_id]: count for class_id, count in sorted(class_images.items())},
        }
    total_errors = sum(
        result["corrupt_images"] + result["invalid_annotation_rows"] + result["orphan_label_files"]
        for result in split_results.values()
    )
    total_errors += sum(issue["type"] == "missing_split_directory" for issue in issues)
    total_errors += sum(result["label_files_missing"] for result in split_results.values())
    return {
        "dataset_root": str(root),
        "config": str(config),
        "class_names": names,
        "splits": split_results,
        "errors": total_errors,
        "issues": issues,
        "status": "passed" if total_errors == 0 else "failed",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="YOLO dataset root with images/ and labels/ folders")
    parser.add_argument("--config", type=Path, required=True, help="YAML containing the class names")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    report = validate(args.root, args.config)
    rendered = json.dumps(report, indent=2)
    print(rendered)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(rendered + "\n", encoding="utf-8")
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
