from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from src.image_analysis import component_segmentation
from src.image_analysis.component_segmentation import ComponentSegmentationPredictor


def test_predictor_requires_trained_checkpoint(tmp_path: Path) -> None:
    config = tmp_path / "component.yaml"
    config.write_text(yaml.safe_dump({"dataset_config": "configs/carparts_dataset.yaml"}), encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="Train EXP-01"):
        ComponentSegmentationPredictor(config, tmp_path / "missing-best.pt")


def test_predictor_rejects_checkpoint_with_mismatched_classes(tmp_path: Path, monkeypatch) -> None:
    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"test checkpoint placeholder")
    dataset_config = tmp_path / "dataset.yaml"
    dataset_config.write_text(yaml.safe_dump({"names": {0: "back_bumper"}}), encoding="utf-8")
    config = tmp_path / "component.yaml"
    config.write_text(yaml.safe_dump({"dataset_config": str(dataset_config)}), encoding="utf-8")

    class WrongTaxonomyYOLO:
        def __init__(self, _checkpoint: str) -> None:
            self.names = {0: "person"}

    monkeypatch.setattr(component_segmentation, "YOLO", WrongTaxonomyYOLO)
    with pytest.raises(ValueError, match="class IDs/names do not match"):
        ComponentSegmentationPredictor(config, checkpoint)


def test_prediction_exports_box_mask_class_and_reserved_metadata(tmp_path: Path, monkeypatch) -> None:
    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"test checkpoint placeholder")
    dataset_config = tmp_path / "dataset.yaml"
    dataset_config.write_text(
        yaml.safe_dump({"names": {0: "back_bumper", 18: "object"}}),
        encoding="utf-8",
    )
    config = tmp_path / "component.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "dataset_config": str(dataset_config),
                "reserved_class_ids": [18],
                "confidence": 0.25,
                "image_size": 640,
            }
        ),
        encoding="utf-8",
    )
    image = tmp_path / "input.jpg"
    image.write_bytes(b"placeholder image")

    class FakeYOLO:
        def __init__(self, _checkpoint: str) -> None:
            self.names = {0: "back_bumper", 18: "object"}

        def predict(self, **_kwargs):
            class FakeBoxes:
                def __init__(self):
                    self.cls = [SimpleNamespace(item=lambda: 18)]
                    self.conf = [SimpleNamespace(item=lambda: 0.8)]
                    self.xyxy = [SimpleNamespace(tolist=lambda: [1, 2, 11, 12])]

                def __len__(self):
                    return 1

            boxes = FakeBoxes()
            masks = SimpleNamespace(xy=[SimpleNamespace(tolist=lambda: [[1, 2], [11, 2], [11, 12]])])
            result = SimpleNamespace(boxes=boxes, masks=masks, orig_shape=(20, 30))
            result.save = lambda filename: Path(filename).write_bytes(b"annotated")
            return [result]

    monkeypatch.setattr(component_segmentation, "YOLO", FakeYOLO)
    predictor = ComponentSegmentationPredictor(config, checkpoint)
    output = predictor.predict([image], tmp_path / "predictions")

    detection = output[0]["detections"][0]
    assert detection["class_id"] == 18
    assert detection["class_name"] == "object"
    assert detection["reserved_class"] is True
    assert detection["is_component"] is False
    assert detection["bbox_xyxy_pixels"] == [1.0, 2.0, 11.0, 12.0]
    assert detection["mask_polygon_xy_pixels"] == [[1.0, 2.0], [11.0, 2.0], [11.0, 12.0]]
    assert Path(output[0]["annotated_image"]).is_file()
