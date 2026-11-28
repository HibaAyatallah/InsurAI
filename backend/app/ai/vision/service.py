from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

from app.core.config import settings


class ModelUnavailable(RuntimeError):
    pass


def detect_damages(image_path: Path) -> list[dict[str, Any]]:
    model_path = settings.yolo_model_path
    if model_path is None:
        raise ModelUnavailable("YOLO_MODEL_PATH n'est pas configuré; aucun modèle de dommage n'est fourni")
    model_path = model_path.resolve()
    if not model_path.is_file():
        raise ModelUnavailable(f"Poids YOLO introuvables: {model_path}")
    try:
        model = _load_model(str(model_path))
        result = model.predict(source=str(image_path), verbose=False)[0]
    except ImportError as exc:
        raise ModelUnavailable("Ultralytics n'est pas installé dans l'environnement") from exc
    except Exception as exc:
        raise ModelUnavailable(f"Inférence YOLO impossible: {type(exc).__name__}") from exc

    detections = []
    boxes = result.boxes
    if boxes is None:
        return detections
    names = result.names
    masks = result.masks.xy if result.masks is not None else None
    for index, box in enumerate(boxes):
        class_id = int(box.cls.item())
        item: dict[str, Any] = {
            "damage_type": str(names.get(class_id, class_id)),
            "confidence": float(box.conf.item()),
            "bbox_xyxy": [float(value) for value in box.xyxy[0].tolist()],
            "class_id": class_id,
        }
        if masks is not None and index < len(masks):
            item["polygon_xy"] = [[float(x), float(y)] for x, y in masks[index].tolist()]
        detections.append(item)
    return detections


@lru_cache(maxsize=2)
def _load_model(path: str):
    try:
        from ultralytics import YOLO
    except ImportError:
        raise
    return YOLO(path)
