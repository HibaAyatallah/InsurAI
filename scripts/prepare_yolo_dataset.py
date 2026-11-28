"""Prepare a YOLO Segmentation directory, with dry-run as the safe default.

This converts custom polygon JSON into normalized YOLO-seg label rows. It never
trains a model, changes/clips coordinates, edits annotations, or writes to raw/.
An explicit class-to-ID JSON, a correction log, --apply, a clean destination,
and a reviewed split manifest (when needed) are required before any output.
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
    args = parser.parse_args()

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
