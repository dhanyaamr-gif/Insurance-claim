"""Inference adapter for the trained vehicle-component segmentation model."""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml
from ultralytics import YOLO


class ComponentSegmentationPredictor:
    """Run component segmentation using an explicitly supplied trained checkpoint."""

    def __init__(
        self,
        config_path: Path,
        checkpoint_path: Path,
        confidence: float | None = None,
        image_size: int | None = None,
        device: str | int | None = None,
    ) -> None:
        self.config_path = config_path.resolve()
        if not self.config_path.is_file():
            raise FileNotFoundError(f"Component segmentation config does not exist: {self.config_path}")
        self.config = yaml.safe_load(self.config_path.read_text(encoding="utf-8"))
        if not isinstance(self.config, dict):
            raise TypeError(f"Invalid component segmentation config: {self.config_path}")
        self.checkpoint_path = checkpoint_path.resolve()
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Trained component checkpoint not found: {self.checkpoint_path}. "
                "Train EXP-01 in Google Colab and transfer best.pt first; pretrained weights are not a substitute."
            )
        self.names = self._load_names(self.config)
        self.reserved_class_ids = {int(class_id) for class_id in self.config.get("reserved_class_ids", [])}
        self.confidence = float(confidence if confidence is not None else self.config.get("confidence", 0.25))
        self.image_size = int(image_size if image_size is not None else self.config.get("image_size", 640))
        self.device = device if device is not None else self.config.get("device", "auto")
        if not 0 <= self.confidence <= 1:
            raise ValueError("confidence must be between 0 and 1.")
        if self.image_size <= 0:
            raise ValueError("image_size must be positive.")
        self.model = YOLO(str(self.checkpoint_path))
        self._validate_model_class_ids()

    @staticmethod
    def _load_names(config: dict[str, Any]) -> dict[int, str]:
        dataset_config_value = config.get("dataset_config", "configs/carparts_dataset.yaml")
        dataset_config = Path(dataset_config_value)
        if not dataset_config.is_absolute():
            dataset_config = (Path.cwd() / dataset_config).resolve()
        if not dataset_config.is_file():
            raise FileNotFoundError(f"Dataset class configuration not found: {dataset_config}")
        data = yaml.safe_load(dataset_config.read_text(encoding="utf-8"))
        raw_names = data.get("names") if isinstance(data, dict) else None
        if isinstance(raw_names, list):
            return {index: str(name) for index, name in enumerate(raw_names)}
        if isinstance(raw_names, dict):
            return {int(class_id): str(name) for class_id, name in raw_names.items()}
        raise ValueError(f"Dataset config must contain a names mapping: {dataset_config}")

    def _validate_model_class_ids(self) -> None:
        model_names = self.model.names
        model_map = (
            {int(class_id): str(name) for class_id, name in model_names.items()}
            if isinstance(model_names, dict)
            else {index: str(name) for index, name in enumerate(model_names)}
        )
        if model_map != self.names:
            raise ValueError(
                "Checkpoint class IDs/names do not match the configured Carparts-Seg taxonomy. "
                f"Checkpoint={model_map}; config={self.names}"
            )

    @staticmethod
    def _output_stem(image_path: Path) -> str:
        digest = hashlib.sha256(str(image_path.resolve()).encode("utf-8")).hexdigest()[:10]
        return f"{image_path.stem}-{digest}"

    def predict(
        self,
        image_paths: Sequence[Path],
        output_dir: Path,
        save_images: bool = True,
    ) -> list[dict[str, Any]]:
        """Predict on one or more files, returning boxes and mask polygons in pixel coordinates."""
        if not image_paths:
            raise ValueError("Provide at least one image path.")
        paths = [Path(path).resolve() for path in image_paths]
        missing = [path for path in paths if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"Input image does not exist: {missing[0]}")

        output_dir = output_dir.resolve()
        if save_images:
            output_dir.mkdir(parents=True, exist_ok=True)
        start = time.perf_counter()
        results = self.model.predict(
            source=[str(path) for path in paths],
            conf=self.confidence,
            imgsz=self.image_size,
            device=self.device,
            verbose=False,
            save=False,
        )
        elapsed_ms = (time.perf_counter() - start) * 1000
        if len(results) != len(paths):
            raise RuntimeError(f"Model returned {len(results)} results for {len(paths)} input images.")

        records: list[dict[str, Any]] = []
        per_image_ms = elapsed_ms / len(paths)
        for path, result in zip(paths, results):
            detections = []
            boxes = result.boxes
            box_count = 0 if boxes is None else len(boxes)
            polygons = [] if result.masks is None else result.masks.xy
            if box_count and len(polygons) != box_count:
                raise RuntimeError(
                    f"Segmentation model returned {len(polygons)} mask polygons for {box_count} boxes ({path})."
                )
            for index in range(box_count):
                class_id = int(boxes.cls[index].item())
                if class_id not in self.names:
                    raise ValueError(f"Checkpoint returned unconfigured class ID {class_id} for {path}.")
                x1, y1, x2, y2 = (float(value) for value in boxes.xyxy[index].tolist())
                mask_polygon = (
                    [[float(x), float(y)] for x, y in polygons[index].tolist()]
                    if polygons
                    else None
                )
                detections.append(
                    {
                        "class_id": class_id,
                        "class_name": self.names[class_id],
                        "is_component": class_id not in self.reserved_class_ids,
                        "reserved_class": class_id in self.reserved_class_ids,
                        "confidence": float(boxes.conf[index].item()),
                        "bbox_xyxy_pixels": [x1, y1, x2, y2],
                        "mask_polygon_xy_pixels": mask_polygon,
                    }
                )
            annotated_path = output_dir / f"{self._output_stem(path)}.jpg" if save_images else None
            if annotated_path is not None:
                result.save(filename=str(annotated_path))
            height, width = (int(value) for value in result.orig_shape)
            records.append(
                {
                    "image": str(path),
                    "image_width": width,
                    "image_height": height,
                    "checkpoint": str(self.checkpoint_path),
                    "inference_latency_ms": round(per_image_ms, 3),
                    "latency_note": "Batch elapsed time divided by image count; not an isolated single-image latency.",
                    "annotated_image": str(annotated_path) if annotated_path is not None else None,
                    "detections": detections,
                }
            )
        return records

    @staticmethod
    def write_json(records: list[dict[str, Any]], output_path: Path) -> None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
