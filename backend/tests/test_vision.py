from pathlib import Path

import pytest

from app.ai.vision import service
from app.core.config import settings


class FakeResult:
    names = {0: "car", 1: "person"}
    boxes = None
    masks = None


class FakeModel:
    names = FakeResult.names

    def predict(self, **kwargs):
        return [FakeResult()]


def test_coco_checkpoint_is_vehicle_only_not_a_damage_detector(tmp_path, monkeypatch):
    image = tmp_path / "photo.jpg"
    image.write_bytes(b"image")
    weights = tmp_path / "yolo11n-seg.pt"
    weights.write_bytes(b"weights")
    monkeypatch.setattr(settings, "yolo_model_path", weights)
    monkeypatch.setattr(service, "_load_model", lambda _: FakeModel())

    result = service.analyze_image(image)
    assert result["vehicle_detection_available"] is True
    assert result["damage_model_available"] is False
    assert result["model_classes"] == ["car", "person"]
    with pytest.raises(service.ModelUnavailable, match="ne reconnaît pas les classes de dommages"):
        service.detect_damages(image)


def test_invalid_local_image_returns_explicit_unavailable(tmp_path, monkeypatch):
    weights = tmp_path / "model.pt"
    weights.write_bytes(b"weights")

    class BrokenModel:
        def predict(self, **kwargs):
            raise ValueError("invalid image")

    monkeypatch.setattr(settings, "yolo_model_path", weights)
    monkeypatch.setattr(service, "_load_model", lambda _: BrokenModel())
    with pytest.raises(service.ModelUnavailable, match="Inférence YOLO impossible"):
        service.analyze_image(Path("missing.jpg"))


def test_experimental_detector_returns_damage_boxes_and_safety_metadata(tmp_path, monkeypatch):
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"weights")
    monkeypatch.setattr(settings, "experimental_damage_model_path", weights)

    class Scalar:
        def __init__(self, value):
            self.value = value

        def item(self):
            return self.value

    class Coordinates:
        def tolist(self):
            return [2.0, 3.0, 12.0, 15.0]

    class Box:
        cls = Scalar(2)
        conf = Scalar(0.61)
        xyxy = [Coordinates()]

    class DamageResult:
        names = {i: name for i, name in enumerate(sorted(service.DAMAGE_CLASSES))}
        boxes = [Box()]
        orig_shape = (24, 32)

    class DamageModel:
        task = "detect"

        def predict(self, **kwargs):
            assert kwargs["verbose"] is False
            return [DamageResult()]

    monkeypatch.setattr(service, "_load_model", lambda _: DamageModel())
    result = service.analyze_experimental_damage_image(tmp_path / "image.jpg")
    assert result["model_task"] == "detect"
    assert result["damage_model_available"] is True
    assert result["detection_count"] == 1
    assert result["image_size"] == {"width": 32, "height": 24}
    assert result["damage_detections"][0]["bbox_xyxy"] == [2.0, 3.0, 12.0, 15.0]
    assert "pas une probabilité" in result["warning"]
    assert "absence de dommage" in result["warning"]


def test_experimental_detector_rejects_segmentation_model(tmp_path, monkeypatch):
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"weights")
    monkeypatch.setattr(settings, "experimental_damage_model_path", weights)

    class SegmentationModel:
        task = "segment"

        def predict(self, **kwargs):
            raise AssertionError("inference must not run with segmentation weights")

    monkeypatch.setattr(service, "_load_model", lambda _: SegmentationModel())
    with pytest.raises(service.ModelUnavailable, match="YOLO Detection"):
        service.analyze_experimental_damage_image(tmp_path / "image.jpg")


def test_experimental_detector_reports_zero_without_claiming_no_damage(tmp_path, monkeypatch):
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"weights")
    monkeypatch.setattr(settings, "experimental_damage_model_path", weights)

    class EmptyResult:
        names = {i: name for i, name in enumerate(sorted(service.DAMAGE_CLASSES))}
        boxes = None
        orig_shape = (20, 20)

    class EmptyModel:
        task = "detect"

        def predict(self, **kwargs):
            return [EmptyResult()]

    monkeypatch.setattr(service, "_load_model", lambda _: EmptyModel())
    result = service.analyze_experimental_damage_image(tmp_path / "image.jpg")
    assert result["detection_count"] == 0
    assert result["damage_detections"] == []
    assert "absence de dommage" in result["warning"]
