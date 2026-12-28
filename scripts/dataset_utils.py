"""Shared helpers for dataset inspection and preparation scripts."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import yaml

IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


def load_names(config_path: Path | None, fallback: dict[int, str] | None = None) -> dict[int, str]:
    if config_path is None:
        if fallback:
            return fallback
        raise ValueError("A dataset YAML containing class names is required.")
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    names = data.get("names") if isinstance(data, dict) else None
    if isinstance(names, list):
        return {index: str(name) for index, name in enumerate(names)}
    if isinstance(names, dict):
        return {int(index): str(name) for index, name in names.items()}
    raise ValueError(f"No valid 'names' mapping found in {config_path}.")


def image_files(directory: Path) -> list[Path]:
    if not directory.exists():
        return []
    return sorted(
        (path for path in directory.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES),
        key=lambda path: path.as_posix().casefold(),
    )


def label_path_for(image_path: Path, images_dir: Path, labels_dir: Path) -> Path:
    return labels_dir / image_path.relative_to(images_dir).with_suffix(".txt")


def parse_yolo_segmentation(
    label_path: Path,
    class_count: int,
) -> tuple[list[dict[str, Any]], list[str]]:
    instances: list[dict[str, Any]] = []
    errors: list[str] = []
    try:
        lines = label_path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as exc:
        return instances, [f"cannot read label file: {exc}"]
    for line_number, raw_line in enumerate(lines, start=1):
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        location = f"{label_path.name}:{line_number}"
        try:
            class_value = float(parts[0])
            if not math.isfinite(class_value) or not class_value.is_integer():
                raise ValueError("class ID must be an integer")
            class_id = int(class_value)
            coords = [float(value) for value in parts[1:]]
            if class_id < 0 or class_id >= class_count:
                raise ValueError(f"class ID {class_id} outside [0, {class_count - 1}]")
            if len(coords) < 6 or len(coords) % 2:
                raise ValueError("segmentation polygon needs at least 3 x/y pairs")
            if not all(math.isfinite(value) for value in coords):
                raise ValueError("coordinates must be finite")
            if any(value < 0 or value > 1 for value in coords):
                raise ValueError("coordinates must be normalized to [0, 1]")
            points = list(zip(coords[::2], coords[1::2]))
            if len(set(points)) < 3:
                raise ValueError("polygon must contain at least 3 distinct points")
            area_twice = sum(
                points[index][0] * points[(index + 1) % len(points)][1]
                - points[(index + 1) % len(points)][0] * points[index][1]
                for index in range(len(points))
            )
            if abs(area_twice) <= 1e-12:
                raise ValueError("polygon area must be non-zero")
            instances.append(
                {
                    "class_id": class_id,
                    "points": points,
                    "bbox": (
                        min(point[0] for point in points),
                        min(point[1] for point in points),
                        max(point[0] for point in points),
                        max(point[1] for point in points),
                    ),
                }
            )
        except (ValueError, IndexError) as exc:
            errors.append(f"{location}: {exc}")
    return instances, errors
