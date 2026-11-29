"""Read-only validator for the custom Car Damage polygon annotations.

No annotation is corrected, clipped, deleted, or written by this script.
Exit status is 1 when any structural or geometric issue is found.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = PROJECT_ROOT / "data" / "raw" / "car_damage"
SPLITS = (
    ("train", "0Train_via_annos.json", Path("image") / "image"),
    ("validation", "0Val_via_annos.json", Path("validation") / "validation"),
)


def validate_yolo_detection(dataset_root: Path) -> int:
    """Validate a prepared Ultralytics YOLO detection dataset and its manifest."""
    config = dataset_root / "data.yaml"
    manifest = dataset_root / "manifest.csv"
    if not config.is_file() or not manifest.is_file():
        print("ERREUR: data.yaml ou manifest.csv absent.", file=sys.stderr)
        return 2
    try:
        names_line = next(line for line in config.read_text(encoding="utf-8").splitlines() if line.startswith("names:"))
        names = json.loads(names_line.partition(":")[2].strip())
    except (StopIteration, json.JSONDecodeError, OSError) as exc:
        print(f"ERREUR: liste de classes YAML invalide: {exc}", file=sys.stderr)
        return 2
    if not isinstance(names, list) or not names or len(set(names)) != len(names):
        print("ERREUR: les classes doivent être une liste non vide sans doublon.", file=sys.stderr)
        return 2
    try:
        with manifest.open("r", encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
    except OSError as exc:
        print(f"ERREUR: manifeste illisible: {exc}", file=sys.stderr)
        return 2
    manifest_images = {row.get("image", ""): row for row in rows}
    issues: list[str] = []
    class_counts: dict[str, Counter[int]] = {"train": Counter(), "validation": Counter()}
    seen_hashes: dict[str, str] = {}
    for split in ("train", "validation"):
        image_dir, label_dir = dataset_root / "images" / split, dataset_root / "labels" / split
        if not image_dir.is_dir() or not label_dir.is_dir():
            issues.append(f"dossiers images/labels absents pour {split}")
            continue
        images = sorted(path for path in image_dir.rglob("*") if path.is_file())
        labels = {path.relative_to(label_dir).with_suffix("").as_posix() for path in label_dir.rglob("*.txt")}
        image_stems = {path.relative_to(image_dir).with_suffix("").as_posix() for path in images}
        if labels != image_stems:
            issues.append(f"{split}: différence images/labels ({len(image_stems-labels)} labels manquants, {len(labels-image_stems)} labels sans image)")
        for image_path in images:
            rel_image = image_path.relative_to(dataset_root).as_posix()
            rel_label = (Path("labels") / split / image_path.relative_to(image_dir).with_suffix(".txt")).as_posix()
            row = manifest_images.get(rel_image)
            if row is None or row.get("label") != rel_label or row.get("split") != split:
                issues.append(f"entrée manifeste absente/incohérente: {rel_image}")
            try:
                with Image.open(image_path) as image:
                    image.verify()
            except Exception as exc:
                issues.append(f"image illisible {rel_image}: {type(exc).__name__}")
                continue
            digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
            if digest in seen_hashes and seen_hashes[digest] != split:
                issues.append(f"doublon inter-splits: {rel_image} et {seen_hashes[digest]}")
            seen_hashes[digest] = split
            label_path = dataset_root / rel_label
            try:
                lines = [line.split() for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            except OSError:
                issues.append(f"label absent: {rel_label}")
                continue
            if row and int(row.get("annotation_count", -1)) != len(lines):
                issues.append(f"nombre d'annotations manifeste incohérent: {rel_label}")
            for line_number, parts in enumerate(lines, start=1):
                try:
                    if len(parts) != 5:
                        raise ValueError("5 champs attendus")
                    class_id = int(parts[0])
                    values = [float(value) for value in parts[1:]]
                    if not 0 <= class_id < len(names) or not all(math.isfinite(value) for value in values):
                        raise ValueError("classe ou valeur non finie invalide")
                    xc, yc, width, height = values
                    if width <= 0 or height <= 0 or xc - width/2 < -1e-6 or yc - height/2 < -1e-6 or xc + width/2 > 1+1e-6 or yc + height/2 > 1+1e-6:
                        raise ValueError("boîte normalisée hors [0,1]")
                    class_counts[split][class_id] += 1
                except ValueError as exc:
                    issues.append(f"label invalide {rel_label}:{line_number}: {exc}")
    if set(manifest_images) != {row.get("image", "") for row in rows} or len(rows) != len(manifest_images):
        issues.append("chemins d'image dupliqués dans le manifeste")
    actual_images = {f"images/{split}/{p.relative_to(dataset_root / 'images' / split).as_posix()}"
                     for split in ("train", "validation")
                     for p in (dataset_root / "images" / split).rglob("*") if p.is_file()}
    if set(manifest_images) != actual_images:
        issues.append(f"manifeste/images différents ({len(set(manifest_images)-actual_images)} entrées excédentaires, {len(actual_images-set(manifest_images))} manquantes)")
    print(f"images={len(actual_images)} classes={len(names)} annotations={sum(sum(c.values()) for c in class_counts.values())}")
    print("classes:", json.dumps({names[i]: {split: class_counts[split][i] for split in class_counts}
                                   for i in range(len(names))}, ensure_ascii=False))
    print("splits:", json.dumps({split: sum(row.get("split") == split for row in rows) for split in ("train", "validation")}))
    if issues:
        print(f"ÉCHEC: {len(issues)} problème(s)")
        for issue in issues[:50]:
            print(" -", issue)
        return 1
    print("VALIDATION YOLO-DETECTION RÉUSSIE: classes, fichiers, boîtes, manifeste et séparation des doublons conformes.")
    return 0


def safe_filename(name: Any) -> bool:
    if not isinstance(name, str) or not name.strip():
        return False
    return (
        PurePosixPath(name).name == name
        and PureWindowsPath(name).name == name
        and name not in {".", ".."}
    )


def valid_number_list(value: Any) -> bool:
    return isinstance(value, list) and all(
        isinstance(point, (int, float))
        and not isinstance(point, bool)
        and math.isfinite(float(point))
        for point in value
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET,
                        help="Dossier car_damage (par défaut : data/raw/car_damage).")
    parser.add_argument("--details", action="store_true",
                        help="Afficher chaque problème de structure ou polygone hors limites.")
    parser.add_argument("--yolo-detect", action="store_true",
                        help="Valider un dataset YOLO détection préparé (data.yaml, images, labels et manifeste).")
    args = parser.parse_args()
    dataset_root = args.dataset_root.resolve()
    if args.yolo_detect:
        return validate_yolo_detection(dataset_root)
    if not dataset_root.is_dir():
        print(f"ERREUR: dossier absent: {dataset_root}", file=sys.stderr)
        return 2

    issue_count = 0
    class_counts: Counter[str] = Counter()
    totals: dict[str, dict[str, int]] = {}
    seen_names: dict[str, list[str]] = {}

    for split, json_name, relative_image_dir in SPLITS:
        json_path = dataset_root / json_name
        image_dir = dataset_root / relative_image_dir
        if not json_path.is_file():
            print(f"ERREUR: annotation JSON manquante: {json_path}", file=sys.stderr)
            return 2
        if not image_dir.is_dir():
            print(f"ERREUR: dossier image manquant: {image_dir}", file=sys.stderr)
            return 2

        try:
            annotations = json.loads(json_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"ERREUR: JSON illisible {json_path}: {exc}", file=sys.stderr)
            return 2
        if not isinstance(annotations, dict):
            print(f"ERREUR: la racine de {json_name} doit être un objet JSON indexé par nom d'image.", file=sys.stderr)
            return 2

        image_paths = [p for p in image_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}]
        names_in_dir = [p.name for p in image_paths]
        name_counts = Counter(names_in_dir)
        duplicate_basenames = {name for name, count in name_counts.items() if count > 1}
        for name in names_in_dir:
            seen_names.setdefault(name, []).append(str((relative_image_dir / name).as_posix()))

        split_totals = Counter()
        for image_key, record in annotations.items():
            issues: list[dict[str, Any]] = []
            if not safe_filename(image_key):
                issues.append({"issue": "unsafe_image_key", "key": str(image_key)})
            if image_key in duplicate_basenames:
                issues.append({"issue": "ambiguous_duplicate_basename", "key": str(image_key)})
            if not isinstance(record, dict):
                issues.append({"issue": "image_record_not_object", "key": str(image_key)})
                split_totals["invalid_records"] += 1
                issue_count += len(issues)
                if args.details:
                    for issue in issues:
                        print(json.dumps({"split": split, "json": json_name, **issue}, ensure_ascii=False))
                continue

            declared_name = record.get("name")
            if declared_name != image_key or not safe_filename(declared_name):
                issues.append({"issue": "name_key_mismatch_or_unsafe_name", "key": str(image_key), "name": declared_name})
            image_path = image_dir / image_key if safe_filename(image_key) else None
            if image_path is None or not image_path.is_file():
                issues.append({"issue": "image_file_missing", "key": str(image_key)})
                split_totals["missing_images"] += 1
                image_size = None
            else:
                try:
                    with Image.open(image_path) as image:
                        image_size = image.size
                        image.verify()
                except Exception as exc:
                    image_size = None
                    issues.append({"issue": "image_unreadable", "key": str(image_key), "error": type(exc).__name__})
                    split_totals["unreadable_images"] += 1

            regions = record.get("regions")
            if not isinstance(regions, list):
                issues.append({"issue": "regions_not_list", "key": str(image_key)})
                split_totals["invalid_regions_containers"] += 1
                issue_count += len(issues)
                if args.details:
                    for issue in issues:
                        print(json.dumps({"split": split, "json": json_name, **issue}, ensure_ascii=False))
                continue
            if not regions:
                issues.append({"issue": "image_has_no_regions", "key": str(image_key)})
                split_totals["empty_region_lists"] += 1

            for region_index, region in enumerate(regions):
                split_totals["regions"] += 1
                region_issues: list[dict[str, Any]] = []
                if not isinstance(region, dict):
                    region_issues.append({"issue": "region_not_object"})
                else:
                    label = region.get("class")
                    if not isinstance(label, str) or not label.strip():
                        region_issues.append({"issue": "missing_or_invalid_class", "class": label})
                    else:
                        class_counts[label] += 1
                    xs, ys = region.get("all_x"), region.get("all_y")
                    if not valid_number_list(xs) or not valid_number_list(ys):
                        region_issues.append({"issue": "coordinates_not_finite_numeric_lists"})
                    elif len(xs) != len(ys) or len(xs) < 3:
                        region_issues.append({"issue": "invalid_polygon_point_counts", "x_count": len(xs), "y_count": len(ys)})
                    elif image_size is not None:
                        width, height = image_size
                        outside = min(xs) < 0 or min(ys) < 0 or max(xs) > width or max(ys) > height
                        if outside:
                            # This reports the overshoot from the last valid pixel center.
                            edge_overrun = max(0.0, -min(xs), -min(ys), max(xs) - (width - 1), max(ys) - (height - 1))
                            entirely_outside = max(xs) < 0 or min(xs) > width or max(ys) < 0 or min(ys) > height
                            region_issues.append({
                                "issue": "polygon_outside_image_bounds",
                                "class": label,
                                "image_size_wh": [width, height],
                                "bbox_xyxy": [min(xs), min(ys), max(xs), max(ys)],
                                "edge_overrun_from_last_pixel_center_px": edge_overrun,
                                "over_10px": edge_overrun > 10,
                                "entire_bbox_outside": entirely_outside,
                            })
                            split_totals["out_of_bounds_regions"] += 1
                            if edge_overrun > 10:
                                split_totals["over_10px_from_last_pixel_center"] += 1
                            if entirely_outside:
                                split_totals["entire_bbox_outside"] += 1

                for region_issue in region_issues:
                    issues.append({"key": str(image_key), "region_index": region_index, **region_issue})
                    split_totals[region_issue["issue"]] += 1

            issue_count += len(issues)
            if args.details:
                for issue in issues:
                    print(json.dumps({"split": split, "json": json_name, **issue}, ensure_ascii=False))

        unannotated = sorted(set(names_in_dir) - set(annotations))
        if unannotated:
            split_totals["images_without_annotation"] = len(unannotated)
            issue_count += len(unannotated)
            if args.details:
                for name in unannotated:
                    print(json.dumps({"split": split, "issue": "image_without_annotation", "key": name}, ensure_ascii=False))
        totals[split] = dict(split_totals)
        print(f"{split}: images={len(image_paths)}, annotations={len(annotations)}, regions={split_totals['regions']}, "
              f"out_of_bounds={split_totals['out_of_bounds_regions']}, >10px={split_totals['over_10px_from_last_pixel_center']}")

    print("classes:", json.dumps(dict(sorted(class_counts.items())), ensure_ascii=False))
    print("totals:", json.dumps(totals, ensure_ascii=False, sort_keys=True))
    print(f"distinct image basenames across splits: {len(seen_names)}; duplicate basenames: {sum(len(paths) > 1 for paths in seen_names.values())}")
    print("Note: exact byte-identical image content is checked by scripts/detect_duplicates.py.")
    return 1 if issue_count else 0


if __name__ == "__main__":
    raise SystemExit(main())
