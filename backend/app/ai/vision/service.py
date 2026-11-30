from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

from app.core.config import settings

VEHICLE_CLASSES = {"car", "truck", "bus", "motorcycle"}
DAMAGE_CLASSES = {"be_den", "mat_bo_phan", "mop_lom", "rach", "thung", "tray_son", "vo_kinh"}
DAMAGE_LABELS_FR = {
    "be_den": "Phare brisé",
    "mat_bo_phan": "Élément manquant",
    "mop_lom": "Enfoncement",
    "rach": "Rayure",
    "thung": "Perforation",
    "tray_son": "Peinture éraflée",
    "vo_kinh": "Vitre brisée",
}
EXPERIMENTAL_WARNING = (
    "Modèle expérimental : ne pas utiliser pour une décision d'indemnisation ni comme évaluation fiable. "
    "Le score est une confiance du modèle, pas une probabilité de dommage réel. "
    "L'absence de détection ne signifie pas l'absence de dommage."
)


class ModelUnavailable(RuntimeError):
    pass


def detect_damages(image_path: Path) -> list[dict[str, Any]]:
    result = analyze_image(image_path)
    if not result["damage_model_available"]:
        raise ModelUnavailable(
            "Le modèle configuré ne reconnaît pas les classes de dommages InsurAI. "
            f"Classes réelles du modèle : {', '.join(result['model_classes'])}. "
            "Un modèle spécialisé doit être entraîné avant toute détection de dommages."
        )
    return result["damage_detections"]


def analyze_image(image_path: Path) -> dict[str, Any]:
    return _analyze_with_model(image_path, settings.yolo_model_path)


def analyze_experimental_damage_image(image_path: Path) -> dict[str, Any]:
    """Run the InsurAI Detection checkpoint for the explicitly experimental UI flow."""
    model_path = settings.experimental_damage_model_path
    if model_path is None:
        raise ModelUnavailable("EXPERIMENTAL_DAMAGE_MODEL_PATH n'est pas configuré.")
    model_path = model_path.resolve()
    if not model_path.is_file():
        raise ModelUnavailable(f"Poids expérimentaux introuvables: {model_path}")
    try:
        model = _load_model(str(model_path))
        if getattr(model, "task", None) != "detect":
            raise ModelUnavailable("Le modèle expérimental doit être un YOLO Detection, pas un modèle de segmentation.")
        result = model.predict(source=str(image_path), verbose=False)[0]
    except ModelUnavailable:
        raise
    except ImportError as exc:
        raise ModelUnavailable("Ultralytics n'est pas installé dans l'environnement") from exc
    except Exception as exc:
        raise ModelUnavailable(f"Inférence YOLO impossible: {type(exc).__name__}") from exc

    names = result.names
    model_classes = [str(names[key]) for key in sorted(names)] if isinstance(names, dict) else [str(value) for value in names]
    if set(model_classes) != DAMAGE_CLASSES:
        missing = sorted(DAMAGE_CLASSES - set(model_classes))
        extra = sorted(set(model_classes) - DAMAGE_CLASSES)
        raise ModelUnavailable(
            "Le checkpoint ne correspond pas aux 7 classes InsurAI. "
            f"Classes manquantes : {missing or 'aucune'}; classes inattendues : {extra or 'aucune'}."
        )

    detections: list[dict[str, Any]] = []
    for box in result.boxes or []:
        class_id = int(box.cls.item())
        class_name = str(names.get(class_id, class_id)) if isinstance(names, dict) else str(names[class_id])
        detections.append({
            "class_id": class_id,
            "class_name": class_name,
            "damage_type": class_name,
            "label_fr": DAMAGE_LABELS_FR.get(class_name, class_name),
            "confidence": float(box.conf.item()),
            "bbox_xyxy": [float(value) for value in box.xyxy[0].tolist()],
        })
    height, width = getattr(result, "orig_shape", (None, None))
    return {
        "model_name": model_path.name,
        "model_task": "detect",
        "model_classes": model_classes,
        "vehicle_detection_available": False,
        "damage_model_available": True,
        "vehicle_detections": [],
        "damage_detections": detections,
        "detection_count": len(detections),
        "image_size": {"width": width, "height": height} if width and height else None,
        "warning": EXPERIMENTAL_WARNING,
        "note": EXPERIMENTAL_WARNING,
    }


def _analyze_with_model(image_path: Path, model_path: Path | None) -> dict[str, Any]:
    if model_path is None:
        raise ModelUnavailable("YOLO_MODEL_PATH n'est pas configuré; aucun modèle local n'est sélectionné.")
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

    names = result.names
    model_classes = [str(names[key]) for key in sorted(names)] if isinstance(names, dict) else [str(value) for value in names]
    damage_map = {name.casefold().strip(): name for name in model_classes} if set(model_classes) & DAMAGE_CLASSES else {}
    vehicle_map = {name.casefold().strip(): name for name in model_classes if name.casefold().strip() in VEHICLE_CLASSES}
    vehicles: list[dict[str, Any]] = []
    damages: list[dict[str, Any]] = []
    boxes = result.boxes
    masks = result.masks.xy if result.masks is not None else None
    for index, box in enumerate([] if boxes is None else boxes):
        class_id = int(box.cls.item())
        label = str(names.get(class_id, class_id)) if isinstance(names, dict) else str(names[class_id])
        item: dict[str, Any] = {
            "class_name": label,
            "confidence": float(box.conf.item()),
            "bbox_xyxy": [float(value) for value in box.xyxy[0].tolist()],
            "class_id": class_id,
        }
        if masks is not None and index < len(masks):
            item["polygon_xy"] = [[float(x), float(y)] for x, y in masks[index].tolist()]
        normalized = label.casefold().strip()
        if normalized in vehicle_map:
            vehicles.append(item)
        if normalized in damage_map:
            item["damage_type"] = damage_map[normalized]
            item["label_fr"] = DAMAGE_LABELS_FR.get(normalized, label)
            damages.append(item)
    return {
        "model_name": model_path.name,
        "model_task": getattr(model, "task", "unknown"),
        "model_classes": model_classes,
        "vehicle_detection_available": bool(vehicle_map),
        "damage_model_available": bool(damage_map),
        "vehicle_detections": vehicles,
        "damage_detections": damages,
        "note": "Les classes vehicle/COCO indiquent seulement une présence de véhicule; elles n'identifient pas les dommages."
        if not damage_map else "Les sorties de dommage proviennent des classes du modèle configuré et nécessitent une revue humaine.",
    }


@lru_cache(maxsize=2)
def _load_model(path: str):
    try:
        from ultralytics import YOLO
    except ImportError:
        raise
    return YOLO(path)
