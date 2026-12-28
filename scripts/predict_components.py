"""Run component segmentation with the trained EXP-01 checkpoint."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.image_analysis.component_segmentation import ComponentSegmentationPredictor

IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


def collect_images(sources: list[Path], recursive: bool) -> list[Path]:
    images: list[Path] = []
    for source in sources:
        if source.is_file():
            if source.suffix.lower() not in IMAGE_SUFFIXES:
                raise ValueError(f"Unsupported image extension: {source}")
            images.append(source)
        elif source.is_dir():
            iterator = source.rglob("*") if recursive else source.iterdir()
            images.extend(path for path in iterator if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)
        else:
            raise FileNotFoundError(f"Input path does not exist: {source}")
    unique = sorted({image.resolve() for image in images}, key=lambda path: str(path).casefold())
    if not unique:
        raise ValueError("No supported images found in the supplied paths.")
    return unique


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, nargs="+", required=True, help="Image file(s) and/or folder(s)")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Trained weights, e.g. experiments/component_segmentation/EXP-01_yolov8n_seg/weights/best.pt",
    )
    parser.add_argument("--config", type=Path, default=Path("configs/component_segmentation.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/component_segmentation/predictions"))
    parser.add_argument("--json", type=Path, default=Path("outputs/component_segmentation/predictions.json"))
    parser.add_argument("--confidence", type=float)
    parser.add_argument("--image-size", type=int)
    parser.add_argument("--device", help="Ultralytics device (e.g. cpu, 0); default comes from config.")
    parser.add_argument("--recursive", action="store_true", help="Recursively scan source directories.")
    parser.add_argument("--no-save-images", action="store_true", help="Return JSON without annotated image files.")
    args = parser.parse_args()

    image_paths = collect_images(args.source, args.recursive)
    predictor = ComponentSegmentationPredictor(
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        confidence=args.confidence,
        image_size=args.image_size,
        device=args.device,
    )
    records = predictor.predict(image_paths, args.output_dir, save_images=not args.no_save_images)
    predictor.write_json(records, args.json)
    print(f"Processed {len(records)} images.")
    print(f"Structured predictions: {args.json.resolve()}")
    if not args.no_save_images:
        print(f"Annotated images: {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
