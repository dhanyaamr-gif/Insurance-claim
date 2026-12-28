"""Inspect a YOLO segmentation dataset and produce statistics, charts and overlays."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw, UnidentifiedImageError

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

SEED = 42


def inspect(root: Path, config: Path, output: Path, sample_count: int = 12) -> dict:
    random.seed(SEED)
    names = load_names(config)
    report = {"dataset_root": str(root), "seed": SEED, "classes": names, "splits": {}, "issues": []}
    dimensions: Counter[str] = Counter()
    class_images: Counter[int] = Counter()
    class_instances: Counter[int] = Counter()
    annotated_samples = []
    total_images = total_labels = 0
    for split in ("train", "val", "test"):
        images_dir, labels_dir = root / "images" / split, root / "labels" / split
        images = image_files(images_dir)
        split_instances: Counter[int] = Counter()
        split_images: Counter[int] = Counter()
        split_dims: Counter[str] = Counter()
        missing = corrupt = invalid = label_files = 0
        for image_path in images:
            try:
                with Image.open(image_path) as opened:
                    opened.verify()
                with Image.open(image_path) as opened:
                    width, height = opened.size
            except (OSError, UnidentifiedImageError, ValueError) as exc:
                corrupt += 1
                report["issues"].append({"type": "corrupt_image", "path": str(image_path), "detail": str(exc)})
                continue
            dim = f"{width}x{height}"
            dimensions[dim] += 1
            split_dims[dim] += 1
            label_path = label_path_for(image_path, images_dir, labels_dir)
            if not label_path.is_file():
                missing += 1
                continue
            label_files += 1
            rows, errors = parse_yolo_segmentation(label_path, len(names))
            for error in errors:
                invalid += 1
                report["issues"].append({"type": "invalid_annotation", "path": str(label_path), "detail": error})
            if rows:
                annotated_samples.append((image_path, rows))
            classes_in_image = set()
            for row in rows:
                class_instances[row["class_id"]] += 1
                split_instances[row["class_id"]] += 1
                classes_in_image.add(row["class_id"])
            for class_id in classes_in_image:
                class_images[class_id] += 1
                split_images[class_id] += 1
        total_images += len(images)
        total_labels += label_files
        report["splits"][split] = {
            "images": len(images),
            "annotation_files": label_files,
            "instances": sum(split_instances.values()),
            "missing_annotation_files": missing,
            "corrupt_images": corrupt,
            "invalid_annotation_rows": invalid,
            "dimensions": dict(split_dims),
            "class_images": {names[key]: split_images[key] for key in sorted(names)},
            "class_instances": {names[key]: split_instances[key] for key in sorted(names)},
        }
    report["totals"] = {
        "images": total_images,
        "annotation_files": total_labels,
        "instances": sum(class_instances.values()),
        "dimensions": dict(dimensions),
        "class_images": {names[key]: class_images[key] for key in sorted(names)},
        "class_instances": {names[key]: class_instances[key] for key in sorted(names)},
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "inspection.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    draw_bar_chart(output / "class_image_distribution.png", "Images containing each class", names, class_images)
    draw_bar_chart(output / "class_instance_distribution.png", "Instance count by class", names, class_instances)
    draw_counter_chart(output / "image_dimensions.png", "Image dimensions", dimensions)
    selected = random.sample(annotated_samples, min(sample_count, len(annotated_samples)))
    for index, (image_path, rows) in enumerate(selected, start=1):
        save_overlay(image_path, rows, names, output / f"annotation_sample_{index:02d}.jpg")
    return report


def draw_bar_chart(path: Path, title: str, names: dict[int, str], values: Counter[int]) -> None:
    width, row_height, margin = 1100, 26, 260
    rows = [(names[class_id], values[class_id]) for class_id in sorted(names)]
    height = 100 + row_height * len(rows)
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    draw.text((20, 15), title, fill="black")
    max_value = max((value for _, value in rows), default=1) or 1
    chart_width = width - margin - 40
    for index, (name, value) in enumerate(rows):
        y = 55 + index * row_height
        draw.text((20, y), name, fill="black")
        x_end = margin + int(chart_width * value / max_value)
        draw.rectangle((margin, y + 2, x_end, y + 19), fill="#2c7fb8")
        draw.text((x_end + 5, y), str(value), fill="black")
    image.save(path)


def draw_counter_chart(path: Path, title: str, values: Counter[str]) -> None:
    width, row_height = 900, 28
    rows = values.most_common()
    image = Image.new("RGB", (width, 80 + row_height * max(1, len(rows))), "white")
    draw = ImageDraw.Draw(image)
    draw.text((20, 15), title, fill="black")
    maximum = max((count for _, count in rows), default=1) or 1
    for index, (name, count) in enumerate(rows):
        y = 50 + index * row_height
        draw.text((20, y), name, fill="black")
        x_end = 200 + int(560 * count / maximum)
        draw.rectangle((200, y + 2, x_end, y + 20), fill="#41ab5d")
        draw.text((x_end + 6, y), str(count), fill="black")
    image.save(path)


def save_overlay(image_path: Path, rows: list[dict], names: dict[int, str], destination: Path) -> None:
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image, "RGBA")
    colors = [(230, 25, 75), (60, 180, 75), (0, 130, 200), (245, 130, 48), (145, 30, 180)]
    for index, row in enumerate(rows):
        points = [(round(x * image.width), round(y * image.height)) for x, y in row["points"]]
        color = colors[row["class_id"] % len(colors)]
        draw.polygon(points, fill=(*color, 65), outline=(*color, 230), width=3)
        x1, y1, _, _ = row["bbox"]
        draw.text((round(x1 * image.width), round(y1 * image.height)), names[row["class_id"]], fill=(*color, 255))
    image.save(destination, quality=90)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=12)
    args = parser.parse_args()
    report = inspect(args.root, args.config, args.output, args.samples)
    print(json.dumps(report["totals"], indent=2))
    print(f"Charts and overlays: {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
