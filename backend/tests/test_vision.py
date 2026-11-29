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
