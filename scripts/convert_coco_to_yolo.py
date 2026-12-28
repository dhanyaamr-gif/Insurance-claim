"""Convert one COCO polygon-annotation split to YOLO instance-segmentation labels."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path, PurePosixPath

import yaml

IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


def convert(annotation_file: Path, images_root: Path, output_root: Path, split: str, dataset_name: str) -> dict:
    if split not in {"train", "val", "test"}:
        raise ValueError("split must be train, val, or test")
    data = json.loads(annotation_file.read_text(encoding="utf-8"))
    categories = sorted(data.get("categories", []), key=lambda category: int(category["id"]))
    if not categories:
        raise ValueError("COCO annotations contain no categories.")
    category_map = {int(category["id"]): index for index, category in enumerate(categories)}
    images = {int(image["id"]): image for image in data.get("images", [])}
    annotations_by_image: dict[int, list[dict]] = {image_id: [] for image_id in images}
    for annotation in data.get("annotations", []):
        image_id = int(annotation["image_id"])
        if image_id not in images:
            raise ValueError(f"Annotation references unknown image id {image_id}.")
        if int(annotation["category_id"]) not in category_map:
            raise ValueError(f"Annotation references unknown category id {annotation['category_id']}.")
        annotations_by_image[image_id].append(annotation)

    image_destination = output_root / "images" / split
    label_destination = output_root / "labels" / split
    for image_id, metadata in images.items():
        file_name = PurePosixPath(str(metadata["file_name"]).replace("\\", "/"))
        if file_name.is_absolute() or ".." in file_name.parts:
            raise ValueError(f"Unsafe COCO file_name: {metadata['file_name']}")
        source = images_root.joinpath(*file_name.parts)
        if source.suffix.lower() not in IMAGE_SUFFIXES or not source.is_file():
            raise FileNotFoundError(f"COCO image is missing or unsupported: {source}")
        if int(metadata["width"]) <= 0 or int(metadata["height"]) <= 0:
            raise ValueError(f"Invalid image dimensions for {metadata['file_name']}")
        target_image = image_destination.joinpath(*file_name.parts)
        target_label = (label_destination.joinpath(*file_name.parts)).with_suffix(".txt")
        if target_image.exists() or target_label.exists():
            raise FileExistsError(f"Refusing to overwrite conversion output for {file_name.name}")
        rows = []
        width, height = float(metadata["width"]), float(metadata["height"])
        for annotation in annotations_by_image[image_id]:
            segmentation = annotation.get("segmentation")
            if not isinstance(segmentation, list) or not segmentation:
                raise ValueError(
                    f"Image {file_name}: annotation {annotation.get('id')} has RLE or missing segmentation; "
                    "this converter accepts polygon masks only."
                )
            if len(segmentation) != 1:
                raise ValueError(
                    f"Image {file_name}: annotation {annotation.get('id')} has {len(segmentation)} polygon parts. "
                    "YOLO's single-polygon label format cannot preserve disconnected polygons without changing "
                    "instance semantics."
                )
            polygon = segmentation[0]
            if not isinstance(polygon, list) or len(polygon) < 6 or len(polygon) % 2:
                raise ValueError(f"Image {file_name}: annotation {annotation.get('id')} has an invalid polygon.")
            points = []
            for x_raw, y_raw in zip(polygon[::2], polygon[1::2]):
                x, y = float(x_raw) / width, float(y_raw) / height
                if not 0 <= x <= 1 or not 0 <= y <= 1:
                    raise ValueError(f"Image {file_name}: annotation {annotation.get('id')} has out-of-bounds coordinates.")
                points.extend((x, y))
            point_pairs = list(zip(points[::2], points[1::2]))
            area_twice = sum(
                point_pairs[index][0] * point_pairs[(index + 1) % len(point_pairs)][1]
                - point_pairs[(index + 1) % len(point_pairs)][0] * point_pairs[index][1]
                for index in range(len(point_pairs))
            )
            if len(set(point_pairs)) < 3 or abs(area_twice) <= 1e-12:
                raise ValueError(f"Image {file_name}: annotation {annotation.get('id')} has a degenerate polygon.")
            class_id = category_map[int(annotation["category_id"])]
            rows.append(str(class_id) + " " + " ".join(f"{coordinate:.8f}" for coordinate in points))
        image_destination.mkdir(parents=True, exist_ok=True)
        label_destination.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target_image)
        target_label.write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")

    config = {
        "path": str(output_root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {index: str(category["name"]) for index, category in enumerate(categories)},
    }
    (output_root / "data.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return {
        "images": len(images),
        "annotations": len(data.get("annotations", [])),
        "classes": config["names"],
        "split": split,
        "dataset": dataset_name,
        "output_root": str(output_root),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True, help="COCO instances JSON for one split")
    parser.add_argument("--images", type=Path, required=True, help="Root containing COCO image paths")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val", "test"), required=True)
    parser.add_argument("--name", default="Converted COCO dataset")
    args = parser.parse_args()
    print(json.dumps(convert(args.annotations, args.images, args.output, args.split, args.name), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
