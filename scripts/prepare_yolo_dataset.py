"""Prepare YOLO segmentation or detection data, with dry-run as safe default.

The segment task preserves the original polygon conversion safeguards. The
detect task derives bounding boxes, clips only boxes retaining the configured
minimum area, merges matching boxes only across exact duplicate images, and
records corrections/exclusions. Neither task trains a model or writes to raw/.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = PROJECT_ROOT / "data" / "raw" / "car_damage"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "processed" / "car_damage_yolo"
SPLITS = (
    ("train", "0Train_via_annos.json", Path("image") / "image"),
    ("validation", "0Val_via_annos.json", Path("validation") / "validation"),
)
CORRECTION_LOG_FIELDS = {
    "image", "region_index", "field", "original_value", "reviewed_value", "rationale", "reviewer"
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def valid_polygon(region: Any) -> bool:
    if not isinstance(region, dict) or not isinstance(region.get("class"), str) or not region["class"].strip():
        return False
    xs, ys = region.get("all_x"), region.get("all_y")
    if not isinstance(xs, list) or not isinstance(ys, list) or len(xs) != len(ys) or len(xs) < 3:
        return False
    return all(
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        for value in xs + ys
    )


def polygon_signature(regions: list[dict[str, Any]]) -> tuple[Any, ...]:
    return tuple(
        (region["class"], tuple(region["all_x"]), tuple(region["all_y"]))
        for region in regions
    )


def load_split_manifest(path: Path | None, image_names: set[str], source_splits: dict[str, str]) -> dict[str, str]:
    if path is None:
        return dict(source_splits)
    assignments: dict[str, str] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not {"image", "split"}.issubset(reader.fieldnames):
            raise ValueError("Le manifeste doit contenir les colonnes image,split.")
        for row in reader:
            name, split = (row.get("image") or "").strip(), (row.get("split") or "").strip().lower()
            if not name or split not in {"train", "validation"}:
                raise ValueError(f"Ligne invalide dans le manifeste : {row!r}")
            if name in assignments:
                raise ValueError(f"Image répétée dans le manifeste : {name}")
            assignments[name] = split
    missing, extra = image_names - assignments.keys(), assignments.keys() - image_names
    if missing or extra:
        raise ValueError(f"Manifeste incomplet/incohérent : manquantes={len(missing)}, inconnues={len(extra)}")
    return assignments


def validate_correction_log(path: Path) -> None:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not CORRECTION_LOG_FIELDS.issubset(reader.fieldnames):
            raise ValueError(
                "Le journal doit inclure les colonnes : " + ",".join(sorted(CORRECTION_LOG_FIELDS))
            )
        seen: set[tuple[str, str, str]] = set()
        for line_number, row in enumerate(reader, start=2):
            if any(not (row.get(field) or "").strip() for field in CORRECTION_LOG_FIELDS):
                raise ValueError(f"Champ de journal vide ligne {line_number}.")
            try:
                int(row["region_index"])
            except ValueError as exc:
                raise ValueError(f"region_index invalide ligne {line_number}.") from exc
            key = (row["image"].strip(), row["region_index"].strip(), row["field"].strip())
            if key in seen:
                raise ValueError(f"Correction répétée dans le journal ligne {line_number}: {key}")
            seen.add(key)


def box_iou(left: list[float], right: list[float]) -> float:
    x1, y1 = max(left[0], right[0]), max(left[1], right[1])
    x2, y2 = min(left[2], right[2]), min(left[3], right[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    left_area = max(0.0, left[2] - left[0]) * max(0.0, left[3] - left[1])
    right_area = max(0.0, right[2] - right[0]) * max(0.0, right[3] - right[1])
    union = left_area + right_area - intersection
    return intersection / union if union > 0 else 0.0


def prepare_detection_dataset(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    """Prepare YOLO detection labels with audited clipping and exact-image grouping."""
    image_root = args.image_root.resolve()
    output_dir = args.output_dir.resolve()
    processed_root = (PROJECT_ROOT / "data" / "processed").resolve()
    if not image_root.is_dir():
        parser.error(f"dossier image absent : {image_root}")
    if not output_dir.is_relative_to(processed_root):
        parser.error(f"la sortie doit être sous {processed_root}")
    if output_dir.exists():
        parser.error(f"la sortie existe déjà; aucune écriture/écrasement autorisé : {output_dir}")
    if not 0 < args.minimum_bbox_retention <= 1:
        parser.error("--minimum-bbox-retention doit être dans ]0,1].")
    if not 0 < args.duplicate_iou <= 1:
        parser.error("--duplicate-iou doit être dans ]0,1].")

    split_inputs = (
        ("train", args.train_json.resolve(), Path("image") / "image"),
        ("validation", args.validation_json.resolve(), Path("validation") / "validation"),
    )
    records: dict[str, dict[str, Any]] = {}
    image_paths: dict[str, Path] = {}
    source_split: dict[str, str] = {}
    source_json: dict[str, str] = {}
    source_regions: dict[str, list[dict[str, Any]]] = {}
    classes: set[str] = set()
    for split, json_path, relative_dir in split_inputs:
        if not json_path.is_file():
            parser.error(f"annotations absentes : {json_path}")
        raw = json.loads(json_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            parser.error(f"la racine des annotations doit être un objet : {json_path}")
        for name, record in raw.items():
            if not isinstance(name, str) or Path(name).name != name or name in records:
                parser.error(f"nom d'image invalide ou répété : {name!r}")
            if not isinstance(record, dict) or record.get("name") != name or not isinstance(record.get("regions"), list):
                parser.error(f"annotation illisible : {name}")
            path = image_root / relative_dir / name
            if not path.is_file():
                parser.error(f"image manquante : {path}")
            for index, region in enumerate(record["regions"]):
                if not valid_polygon(region):
                    parser.error(f"polygone structurellement invalide : {name}, région {index}")
                classes.add(region["class"])
            key = f"{split}/{name}"
            records[key] = record
            image_paths[key] = path
            source_split[key] = split
            source_json[key] = str(json_path.relative_to(PROJECT_ROOT))
            source_regions[key] = record["regions"]

    if args.class_map is None:
        class_map = {name: i for i, name in enumerate(sorted(classes))}
    else:
        try:
            class_map_raw = json.loads(args.class_map.read_text(encoding="utf-8"))
            if not isinstance(class_map_raw, dict) or set(class_map_raw) != classes:
                raise ValueError("le class-map doit couvrir exactement les classes observées")
            ids = list(class_map_raw.values())
            if any(not isinstance(v, int) or isinstance(v, bool) for v in ids) or sorted(ids) != list(range(len(ids))):
                raise ValueError("les IDs doivent être entiers, uniques et contigus à partir de 0")
            class_map = class_map_raw
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            parser.error(f"class-map invalide : {exc}")
    names_by_id = [name for name, _ in sorted(class_map.items(), key=lambda item: item[1])]

    hashes: dict[str, list[str]] = defaultdict(list)
    for key, path in image_paths.items():
        hashes[sha256_file(path)].append(key)
    duplicate_groups = [sorted(group) for group in hashes.values() if len(group) > 1]
    image_rows: list[dict[str, Any]] = []
    correction_rows: list[dict[str, Any]] = []
    exclusion_rows: list[dict[str, Any]] = []
    merge_rows: list[dict[str, Any]] = []
    prepared_records: list[dict[str, Any]] = []
    grouped_keys = {key for group in duplicate_groups for key in group}
    units = [[key] for key in records if key not in grouped_keys] + duplicate_groups

    for unit in sorted(units, key=lambda group: min(group)):
        unit_splits = {source_split[key] for key in unit}
        split = "train" if "train" in unit_splits else "validation"
        canonical = sorted(unit, key=lambda key: (source_split[key] != split, key))[0]
        canonical_path = image_paths[canonical]
        with Image.open(canonical_path) as image:
            width, height = image.size
            image.verify()
        candidates: list[dict[str, Any]] = []
        for key in unit:
            for region_index, region in enumerate(source_regions[key]):
                xs = [float(value) for value in region["all_x"]]
                ys = [float(value) for value in region["all_y"]]
                original = [min(xs), min(ys), max(xs), max(ys)]
                clipped = [max(0.0, original[0]), max(0.0, original[1]),
                           min(float(width), original[2]), min(float(height), original[3])]
                original_area = max(0.0, original[2] - original[0]) * max(0.0, original[3] - original[1])
                clipped_area = max(0.0, clipped[2] - clipped[0]) * max(0.0, clipped[3] - clipped[1])
                retention = clipped_area / original_area if original_area else 0.0
                out_of_bounds = clipped != original
                if original_area <= 0 or clipped_area <= 0 or (out_of_bounds and retention < args.minimum_bbox_retention):
                    exclusion_rows.append({
                        "source_image": str(image_paths[key].relative_to(PROJECT_ROOT)),
                        "source_split": source_split[key], "region_index": region_index,
                        "class": region["class"], "original_bbox_xyxy": json.dumps(original),
                        "clipped_bbox_xyxy": json.dumps(clipped),
                        "bbox_area_retention": f"{retention:.8f}",
                        "reason": ("degenerate_bbox" if original_area <= 0 else
                                   "fully_outside_image" if clipped_area <= 0 else
                                   "clipping_retains_less_than_threshold"),
                        "threshold": f"{args.minimum_bbox_retention:.4f}",
                    })
                    continue
                if out_of_bounds:
                    correction_rows.append({
                        "source_image": str(image_paths[key].relative_to(PROJECT_ROOT)),
                        "source_split": source_split[key], "region_index": region_index,
                        "class": region["class"], "original_bbox_xyxy": json.dumps(original),
                        "corrected_bbox_xyxy": json.dumps(clipped),
                        "bbox_area_retention": f"{retention:.8f}",
                        "action": "clip_bbox_to_image_bounds",
                    })
                candidates.append({"class": region["class"], "bbox": clipped,
                                   "source_image": str(image_paths[key].relative_to(PROJECT_ROOT)),
                                   "source_split": source_split[key], "region_index": region_index})

        # Deduplicate only across byte-identical source copies; distinct boxes remain.
        retained: list[dict[str, Any]] = []
        if len(unit) > 1:
            for candidate in candidates:
                match = next((item for item in retained
                              if item["class"] == candidate["class"]
                              and item["source_image"] != candidate["source_image"]
                              and box_iou(item["bbox"], candidate["bbox"]) >= args.duplicate_iou), None)
                if match is None:
                    retained.append(candidate)
                    continue
                before = list(match["bbox"])
                match["bbox"] = [min(before[0], candidate["bbox"][0]), min(before[1], candidate["bbox"][1]),
                                 max(before[2], candidate["bbox"][2]), max(before[3], candidate["bbox"][3])]
                match["merged_sources"].append(candidate) if "merged_sources" in match else match.update({"merged_sources": [candidate]})
                merge_rows.append({
                    "kept_source_image": match["source_image"], "kept_region_index": match["region_index"],
                    "merged_source_image": candidate["source_image"], "merged_region_index": candidate["region_index"],
                    "class": candidate["class"], "bbox_iou": f"{box_iou(before, candidate['bbox']):.8f}",
                    "union_bbox_xyxy": json.dumps(match["bbox"]),
                    "rule": f"same_sha256_and_class_iou_ge_{args.duplicate_iou:.2f}",
                })
        else:
            retained = candidates

        target_image = output_dir / "images" / split / canonical_path.name
        target_label = output_dir / "labels" / split / f"{canonical_path.stem}.txt"
        target_image.parent.mkdir(parents=True, exist_ok=True)
        target_label.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(canonical_path, target_image)
        label_lines: list[str] = []
        out_regions: list[dict[str, Any]] = []
        for item in retained:
            x1, y1, x2, y2 = item["bbox"]
            xc, yc = (x1 + x2) / (2 * width), (y1 + y2) / (2 * height)
            bw, bh = (x2 - x1) / width, (y2 - y1) / height
            label_lines.append(f"{class_map[item['class']]} {xc:.8f} {yc:.8f} {bw:.8f} {bh:.8f}")
            out_regions.append({"class": item["class"], "bbox_xyxy": item["bbox"],
                                "sources": [{"image": item["source_image"], "split": item["source_split"],
                                             "region_index": item["region_index"]}] + item.get("merged_sources", [])})
        target_label.write_text("\n".join(label_lines) + ("\n" if label_lines else ""), encoding="utf-8")
        source_list = [str(image_paths[key].relative_to(PROJECT_ROOT)) for key in unit]
        source_splits_list = sorted({source_split[key] for key in unit})
        image_rows.append({"image": target_image.relative_to(output_dir).as_posix(), "label": target_label.relative_to(output_dir).as_posix(),
                           "split": split, "source_images": json.dumps(source_list, ensure_ascii=False),
                           "source_splits": json.dumps(source_splits_list), "source_jsons": json.dumps(sorted({source_json[key] for key in unit})),
                           "image_sha256": sha256_file(canonical_path), "annotation_count": len(out_regions),
                           "classes": json.dumps(sorted({item["class"] for item in retained}), ensure_ascii=False)})
        prepared_records.append({"image": target_image.relative_to(output_dir).as_posix(), "split": split,
                                 "width": width, "height": height, "regions": out_regions})

    if not prepared_records:
        parser.error("aucun enregistrement exploitable après le préflight")
    (output_dir / "data.yaml").write_text(
        f"path: .\ntrain: images/train\nval: images/validation\nnames: {json.dumps(names_by_id, ensure_ascii=False)}\n",
        encoding="utf-8",
    )
    with (output_dir / "manifest.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(image_rows[0]))
        writer.writeheader(); writer.writerows(image_rows)
    for filename, rows in (("corrections.csv", correction_rows), ("exclusions.csv", exclusion_rows), ("duplicate_merges.csv", merge_rows)):
        fields = list(rows[0]) if rows else ["source_image", "source_split", "region_index", "class", "reason"]
        with (output_dir / filename).open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader(); writer.writerows(rows)
    (output_dir / "annotations_corrected.json").write_text(json.dumps({
        "schema_version": 1, "task": "object_detection", "classes": names_by_id,
        "regions": prepared_records,
        "policy": "Images sources immuables; boîtes dérivées des polygones, clipping borné, exclusions et fusions tracés dans les CSV.",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = Counter(row["split"] for row in image_rows)
    (output_dir / "dataset_report.json").write_text(json.dumps({
        "task": "yolo_object_detection", "images": len(image_rows), "regions": sum(r["annotation_count"] for r in image_rows),
        "images_by_split": dict(summary), "classes": names_by_id,
        "corrected_regions": len(correction_rows), "excluded_regions": len(exclusion_rows),
        "duplicate_image_groups": len(duplicate_groups), "duplicate_box_merges": len(merge_rows),
        "clipping_minimum_bbox_retention": args.minimum_bbox_retention,
        "duplicate_matching_iou": args.duplicate_iou,
        "split_policy": "Affectation train prioritaire pour chaque groupe SHA-256; annotations fusionnées et copies redondantes omises.",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Dataset YOLO-détection préparé : {len(image_rows)} images, {sum(r['annotation_count'] for r in image_rows)} boîtes")
    print(f"splits={dict(summary)} corrections={len(correction_rows)} exclusions={len(exclusion_rows)} groupes_doublons={len(duplicate_groups)} fusions={len(merge_rows)}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-root", type=Path, default=RAW_ROOT,
                        help="Source image car_damage; les fichiers ne seront que lus/copiés.")
    parser.add_argument("--train-json", type=Path, default=RAW_ROOT / "0Train_via_annos.json")
    parser.add_argument("--validation-json", type=Path, default=RAW_ROOT / "0Val_via_annos.json")
    parser.add_argument("--class-map", type=Path,
                        help="JSON explicite {libellé_source: id_entier}; aucune classe n'est inventée.")
    parser.add_argument("--split-manifest", type=Path,
                        help="CSV revu manuellement avec image,split pour regrouper les hashes identiques dans un seul split.")
    parser.add_argument("--correction-log", type=Path,
                        help="Journal de corrections revues (obligatoire avec --apply).")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT,
                        help="Doit rester dans data/processed et ne pas exister au moment de l'écriture.")
    parser.add_argument("--apply", action="store_true",
                        help="Écrire les labels et copies d'images dans data/processed. Sans ce flag : simulation uniquement.")
    parser.add_argument("--task", choices=("segment", "detect"), default="segment",
                        help="Format YOLO à produire. detect prépare des boîtes et applique le nettoyage audité.")
    parser.add_argument("--minimum-bbox-retention", type=float, default=0.90,
                        help="En mode detect, seuil mesuré de rétention d'aire pour clipper une boîte hors image.")
    parser.add_argument("--duplicate-iou", type=float, default=0.50,
                        help="En mode detect, seuil IoU standard pour fusionner des boîtes du même dommage entre copies identiques.")
    args = parser.parse_args()

    if args.task == "detect":
        if not args.apply:
            print("MODE DRY-RUN : exécuter avec --apply pour préparer un dossier neuf sous data/processed.")
            return 0
        return prepare_detection_dataset(args, parser)

    image_root = args.image_root.resolve()
    output_dir = args.output_dir.resolve()
    processed_root = (PROJECT_ROOT / "data" / "processed").resolve()
    if not image_root.is_dir():
        parser.error(f"dossier image absent : {image_root}")
    if not output_dir.is_relative_to(processed_root):
        parser.error(f"la sortie doit être sous {processed_root}")
    if args.apply and output_dir.exists():
        parser.error(f"la sortie existe déjà; aucune écriture/écrasement autorisé : {output_dir}")
    if args.apply and (args.class_map is None or args.correction_log is None):
        parser.error("--apply exige --class-map et --correction-log après revue humaine.")
    if args.apply and not args.correction_log.is_file():
        parser.error(f"journal de corrections/revue absent : {args.correction_log}")
    if args.apply:
        try:
            validate_correction_log(args.correction_log)
        except (OSError, ValueError) as exc:
            parser.error(f"journal de revue invalide : {exc}")

    split_inputs = (
        ("train", args.train_json.resolve(), Path("image") / "image"),
        ("validation", args.validation_json.resolve(), Path("validation") / "validation"),
    )
    annotations_by_name: dict[str, dict[str, Any]] = {}
    all_annotations_by_name: dict[str, dict[str, Any]] = {}
    source_splits: dict[str, str] = {}
    all_source_splits: dict[str, str] = {}
    source_json_by_name: dict[str, str] = {}
    image_path_by_name: dict[str, Path] = {}
    all_image_path_by_name: dict[str, Path] = {}
    issues: list[str] = []
    classes: Counter[str] = Counter()

    for source_split, json_path, relative_image_dir in split_inputs:
        if not json_path.is_file():
            issues.append(f"Annotation JSON absent : {json_path}")
            continue
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            issues.append(f"JSON illisible {json_path}: {exc}")
            continue
        if not isinstance(data, dict):
            issues.append(f"La racine JSON doit être un objet : {json_path}")
            continue
        image_dir = image_root / relative_image_dir
        for name, record in data.items():
            if name in all_annotations_by_name:
                issues.append(f"Clé image dupliquée entre JSON : {name}")
                continue
            if not isinstance(name, str) or Path(name).name != name or name in {".", ".."}:
                issues.append(f"Clé image invalide : {name!r}")
                continue
            image_path = image_dir / name
            if not image_path.is_file():
                # Support for a manually curated processed JSON: resolve by exact basename,
                # but reject ambiguity rather than selecting a file silently.
                candidates = [p for p in image_root.rglob(name) if p.is_file()]
                if len(candidates) != 1:
                    issues.append(f"Image absente ou ambiguë pour {name} ({len(candidates)} correspondances)")
                    continue
                image_path = candidates[0]
            if not isinstance(record, dict) or record.get("name") != name:
                issues.append(f"Le champ name ne correspond pas à la clé {name}")
                continue
            regions = record.get("regions")
            if not isinstance(regions, list) or not regions:
                issues.append(f"Régions absentes/vides pour {name}")
                continue
            try:
                with Image.open(image_path) as image:
                    width, height = image.size
                    image.verify()
            except Exception as exc:
                issues.append(f"Image illisible {name}: {type(exc).__name__}")
                continue
            all_annotations_by_name[name] = record
            all_source_splits[name] = source_split
            all_image_path_by_name[name] = image_path
            record_valid = True
            for region_index, region in enumerate(regions):
                if not valid_polygon(region):
                    issues.append(f"Polygone invalide : {name} région {region_index}")
                    record_valid = False
                    continue
                classes[region["class"]] += 1
                xs, ys = region["all_x"], region["all_y"]
                if min(xs) < 0 or min(ys) < 0 or max(xs) > width or max(ys) > height:
                    issues.append(f"Coordonnées hors dimensions : {name} région {region_index} "
                                  f"bbox={[min(xs), min(ys), max(xs), max(ys)]} image={width}x{height}")
                    record_valid = False
            if record_valid:
                annotations_by_name[name] = record
                source_splits[name] = source_split
                source_json_by_name[name] = str(json_path)
                image_path_by_name[name] = image_path

    if not annotations_by_name:
        issues.append("Aucune image/annotation valide à préparer.")

    all_assignments = dict(all_source_splits)
    if args.split_manifest is not None and all_annotations_by_name:
        try:
            all_assignments = load_split_manifest(args.split_manifest, set(all_annotations_by_name), all_source_splits)
        except (OSError, ValueError) as exc:
            issues.append(f"Manifeste de split invalide : {exc}")

    duplicate_groups: dict[str, list[str]] = defaultdict(list)
    for name, path in all_image_path_by_name.items():
        duplicate_groups[sha256_file(path)].append(name)
    cross_split_groups = [
        names for names in duplicate_groups.values()
        if len(names) > 1 and len({all_assignments.get(name) for name in names}) > 1
    ]
    def duplicate_signature(name: str):
        record = all_annotations_by_name[name]
        regions = record.get("regions")
        if not isinstance(regions, list) or not all(valid_polygon(region) for region in regions):
            return None
        return polygon_signature(regions)
    duplicate_label_conflicts = [
        names for names in duplicate_groups.values()
        if len(names) > 1 and len({duplicate_signature(name) for name in names}) > 1
    ]
    for names in cross_split_groups:
        issues.append(f"Images au hash identique réparties entre splits : {names}; fournir un manifeste revu.")
    for names in duplicate_label_conflicts:
        issues.append(f"Annotations différentes pour des images identiques : {names}; revue manuelle requise.")

    class_map: dict[str, int] | None = None
    if args.class_map is not None:
        try:
            class_map_raw = json.loads(args.class_map.read_text(encoding="utf-8"))
            if not isinstance(class_map_raw, dict) or any(not isinstance(k, str) or not isinstance(v, int) or isinstance(v, bool) for k, v in class_map_raw.items()):
                raise ValueError("attendu : objet JSON de libellé source vers ID entier")
            class_map = class_map_raw
            observed = set(classes)
            if set(class_map) != observed:
                issues.append(f"Le class-map doit couvrir exactement les classes observées : manquantes={sorted(observed-set(class_map))}, inconnues={sorted(set(class_map)-observed)}")
            ids = sorted(class_map.values())
            if ids != list(range(len(ids))) or len(ids) != len(set(ids)):
                issues.append("Les IDs du class-map doivent être uniques et contigus à partir de 0.")
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            issues.append(f"Class-map illisible/invalide : {exc}")

    print(f"records_annotés_lisibles={len(all_annotations_by_name)} convertibles_sans_erreur={len(annotations_by_name)} "
          f"classes={len(classes)} régions={sum(classes.values())}")
    print("classes_observées:", json.dumps(dict(sorted(classes.items())), ensure_ascii=False))
    print(f"groupes_identiques={sum(len(names) > 1 for names in duplicate_groups.values())} "
          f"groupes_inter_split={len(cross_split_groups)} conflits_annotations_doublons={len(duplicate_label_conflicts)}")
    print("MODE:", "APPLY" if args.apply else "DRY-RUN", "| sortie:", output_dir)
    if not args.apply and class_map is None:
        print("Aucun class-map fourni : les libellés observés sont affichés sans correspondance inventée.")
    if issues:
        print(f"BLOQUÉ : {len(issues)} problème(s); aucun fichier écrit.")
        for issue in issues[:25]:
            print(" -", issue)
        if len(issues) > 25:
            print(f" - ... {len(issues) - 25} autres problèmes; exécuter scripts/validate_annotations.py --details")
        return 2

    if not args.apply:
        print("Préflight réussi. Réexécuter avec --apply, class-map explicite et journal de revue pour écrire.")
        return 0

    assert class_map is not None
    assignments = {name: all_assignments[name] for name in annotations_by_name}
    ordered_names = [name for name, _ in sorted(class_map.items(), key=lambda item: item[1])]
    manifest_rows: list[dict[str, Any]] = []
    output_dir.mkdir(parents=True, exist_ok=False)
    for name, record in annotations_by_name.items():
        split = assignments[name]
        source_path = image_path_by_name[name]
        target_image = output_dir / "images" / split / name
        target_label = output_dir / "labels" / split / f"{Path(name).stem}.txt"
        target_image.parent.mkdir(parents=True, exist_ok=True)
        target_label.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_path, target_image)
        with Image.open(source_path) as image:
            width, height = image.size
        lines = []
        for region in record["regions"]:
            class_id = class_map[region["class"]]
            coords = []
            for x, y in zip(region["all_x"], region["all_y"]):
                # No clipping or coordinate repair is performed.
                coords.extend((f"{x / width:.8f}", f"{y / height:.8f}"))
            lines.append(f"{class_id} " + " ".join(coords))
        target_label.write_text("\n".join(lines) + "\n", encoding="utf-8")
        manifest_rows.append({
            "image": name, "split": split, "source_image": str(source_path.relative_to(PROJECT_ROOT)),
            "source_json": source_json_by_name[name], "image_sha256": sha256_file(source_path),
            "region_count": len(record["regions"]),
        })
    (output_dir / "data.yaml").write_text(
        "path: .\ntrain: images/train\nval: images/validation\nnames: "
        + json.dumps(ordered_names, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    with (output_dir / "manifest.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(manifest_rows[0]))
        writer.writeheader()
        writer.writerows(manifest_rows)
    shutil.copy2(args.correction_log, output_dir / "correction_review_log.csv")
    print(f"Export YOLO-seg préparé dans {output_dir}; aucun entraînement lancé.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
