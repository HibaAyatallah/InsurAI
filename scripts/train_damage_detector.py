"""Train and evaluate one YOLO11n detection baseline on the prepared InsurAI data."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data" / "processed" / "car_damage_yolo_detect_v1" / "data.yaml"
DEFAULT_WEIGHTS = ROOT / "storage" / "vision_models" / "yolo11n.pt"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS,
                        help="Poids YOLO11n Detection locaux; aucun téléchargement implicite n'est lancé.")
    args = parser.parse_args()

    data_path = args.data.resolve()
    weights_path = args.weights.resolve()
    if not data_path.is_file():
        parser.error(f"configuration dataset introuvable : {data_path}")
    if not weights_path.is_file():
        parser.error(f"poids de détection introuvables : {weights_path}; préparer les poids localement avant l'entraînement.")

    import torch
    from ultralytics import YOLO
    from ultralytics.data.utils import check_det_dataset

    data_doc = data_path.read_text(encoding="utf-8")
    names_line = next((line for line in data_doc.splitlines() if line.startswith("names:")), None)
    if names_line is None:
        parser.error("data.yaml ne contient pas de liste names.")
    try:
        class_names = json.loads(names_line.partition(":")[2].strip())
    except json.JSONDecodeError as exc:
        parser.error(f"liste names illisible dans data.yaml : {exc}")
    if len(class_names) != 7:
        parser.error(f"7 classes attendues; {len(class_names)} trouvées.")

    run_project = ROOT / "runs" / "damage_detection"
    config_dir = run_project / "_configs"
    config_dir.mkdir(parents=True, exist_ok=True)
    training_data_path = config_dir / "car_damage_yolo_detect_v1.yaml"
    training_data_path.write_text(
        f"path: {data_path.parent.as_posix()}\n"
        "train: images/train\n"
        "val: images/validation\n"
        f"names: {json.dumps(class_names, ensure_ascii=False)}\n",
        encoding="utf-8",
    )
    checked_dataset = check_det_dataset(str(training_data_path), autodownload=False, split="val")
    if len(checked_dataset["names"]) != len(class_names):
        parser.error("le mapping de classes du YAML d'entraînement ne correspond pas au dataset validé.")
    print(f"dataset_train={checked_dataset['train']} dataset_validation={checked_dataset['val']} mapping={checked_dataset['names']}")

    model = YOLO(str(weights_path))
    if model.task != "detect":
        parser.error(f"tâche de poids incompatible : {model.task}; un modèle Detection est requis.")

    use_cuda = torch.cuda.is_available()
    device: int | str = 0 if use_cuda else "cpu"
    # Minimal VRAM footprint for the RTX 2050 baseline run.
    batch = 1
    imgsz = 416
    config: dict[str, Any] = {
        "task": "detect", "model": str(weights_path), "data": str(training_data_path),
        "epochs": 3, "patience": 3, "imgsz": imgsz, "batch": batch,
        "device": device, "workers": 0, "seed": 42, "deterministic": True,
        "pretrained": True, "amp": use_cuda, "cache": False, "val": True,
        "close_mosaic": 1,
        "save": True, "plots": True, "project": str(run_project),
        "name": "baseline_yolo11n_detection_416_b1_3ep", "exist_ok": False,
        "verbose": False,
    }
    print(f"task={model.task} classes={class_names}")
    print(f"device={torch.cuda.get_device_name(0) if use_cuda else 'CPU'} batch={batch} config={json.dumps(config, default=str)}")

    started = time.perf_counter()
    model.train(**{key: value for key, value in config.items() if key not in {"task", "model"}})
    training_seconds = time.perf_counter() - started
    run_dir = Path(model.trainer.save_dir).resolve()
    best_path, last_path = run_dir / "weights" / "best.pt", run_dir / "weights" / "last.pt"
    if not best_path.is_file():
        raise RuntimeError(f"entraînement sans meilleur checkpoint : {best_path}")

    best_model = YOLO(str(best_path))
    validation = best_model.val(
        data=str(training_data_path), split="val", imgsz=imgsz, batch=batch,
        device=device, workers=0, plots=True,
        project=str(run_dir / "evaluation"), name="best_weights", exist_ok=False,
    )
    box = validation.box
    per_class = {}
    for index, class_id in enumerate(box.ap_class_index):
        precision, recall, ap50, ap5095 = box.class_result(index)
        per_class[str(class_names[int(class_id)])] = {
            "precision": float(precision), "recall": float(recall),
            "map50": float(ap50), "map50_95": float(ap5095),
        }
    report = {
        "model": "YOLO11n Detection", "task": "detect", "ultralytics_version": __import__("ultralytics").__version__,
        "torch_version": torch.__version__, "cuda_available": use_cuda,
        "device": torch.cuda.get_device_name(0) if use_cuda else "CPU",
        "weights_initial": str(weights_path), "weights_initial_sha256": sha256(weights_path),
        "dataset": str(data_path), "classes": class_names, "training_config": config,
        "training_seconds": training_seconds,
        "best_weights": str(best_path), "best_weights_bytes": best_path.stat().st_size,
        "last_weights": str(last_path) if last_path.is_file() else None,
        "last_weights_bytes": last_path.stat().st_size if last_path.is_file() else None,
        "validation": {
            "precision": float(box.mp), "recall": float(box.mr),
            "map50": float(box.map50), "map50_95": float(box.map),
            "per_class": per_class,
        },
    }
    report_path = run_dir / "baseline_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps(report["validation"], ensure_ascii=False, indent=2))
    print(f"training_seconds={training_seconds:.1f} run_dir={run_dir} report={report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
