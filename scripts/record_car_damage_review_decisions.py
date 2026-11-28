"""Record approved review decisions and refresh comparison/manifests.

This script only reads data/raw and updates review artifacts in data/processed.
It does not edit or delete source files and does not produce a YOLO dataset.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "car_damage"
OUT = ROOT / "data" / "processed" / "car_damage_review"
TARGET_FILENAME = "06012020_095245image469079.jpg"
TARGET_REGION = 0


def dump(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def polygon_fingerprint(region: dict[str, Any]) -> str:
    value = {"class": region.get("class"), "all_x": region.get("all_x"), "all_y": region.get("all_y")}
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def region_details(regions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    details = []
    for index, region in enumerate(regions):
        xs, ys = region.get("all_x", []), region.get("all_y", [])
        details.append({"region_index": index, "class": region.get("class"),
                        "vertex_count": min(len(xs), len(ys)),
                        "bbox_xyxy": [min(xs), min(ys), max(xs), max(ys)] if xs and ys else None,
                        "polygon_fingerprint_sha256": polygon_fingerprint(region)})
    return details


def main() -> None:
    corrections_path = OUT / "annotation_corrections.json"
    split_path = OUT / "split_manifest.json"
    correction_doc = json.loads(corrections_path.read_text(encoding="utf-8"))
    split_doc = json.loads(split_path.read_text(encoding="utf-8"))
    train = json.loads((RAW / "0Train_via_annos.json").read_text(encoding="utf-8"))
    validation = json.loads((RAW / "0Val_via_annos.json").read_text(encoding="utf-8"))

    target = next((r for r in correction_doc["reviewed_regions"]
                   if r["filename"] == TARGET_FILENAME and r["region_index"] == TARGET_REGION and r["split"] == "train"), None)
    if target is None or target["class"] != "rach" or target["entire_bbox_outside"] is not True:
        raise ValueError("The accepted target region could not be verified against the review inventory.")
    accepted = {
        "decision_id": "approved-full-outside-region-001",
        "approved_on": date.today().isoformat(),
        "scope": {"split": "train", "image": "image/image/06012020_095245image469079.jpg", "region_index": 0, "class": "rach"},
        "status": "invalid_as_visible_mask",
        "action": "exclude_region_from_future_training",
        "source_image_action": "retain_original_image",
        "coordinates_action": "no_coordinates_invented_or_changed",
        "raw_annotation_action": "unchanged",
        "approval": "user-approved",
        "rationale": "La boîte du polygone est entièrement hors des dimensions de l'image; la région seule est exclue des futurs jeux d'entraînement préparés.",
    }
    log_path = OUT / "decision_log.json"
    log_doc = {"schema_version": 1, "dataset": "Car Damage", "decisions": [accepted],
               "policy": "Journal d'arbitrage; aucune modification des sources data/raw."}
    dump(log_path, log_doc)
    target.update({"classification": "invalid_as_visible_mask", "review_status": "approuvée par l'utilisatrice",
                   "decision_code": "invalid_as_visible_mask", "future_training_action": "exclude_region_from_future_training",
                   "decision_id": accepted["decision_id"], "approved_on": accepted["approved_on"],
                   "correction": None,
                   "rationale": accepted["rationale"]})
    correction_doc["approved_decisions"] = [accepted]
    correction_doc["corrections_applied"] = False
    correction_doc["training_exclusions_prepared"] = [{
        "decision_id": accepted["decision_id"], "image": accepted["scope"]["image"],
        "region_index": TARGET_REGION, "class": "rach", "action": accepted["action"],
        "source_retained": True, "source_annotation_unchanged": True,
    }]
    dump(corrections_path, correction_doc)

    # The standalone reviewer must also show the approved exclusion decision.
    review_data_path = OUT / "review_data.json"
    review_data = json.loads(review_data_path.read_text(encoding="utf-8"))
    for row in review_data["anomalies"]:
        if row["id"] == target["id"]:
            row.update({k: target[k] for k in ("classification", "review_status", "decision_code", "future_training_action", "decision_id", "rationale")})
    dump(review_data_path, review_data)

    # Detailed exact comparison for the five cross-split image pairs.
    raw_groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in split_doc["images"]:
        raw_groups[row["sha256"]].append(row)
    cross_comparisons = []
    for digest, members in raw_groups.items():
        if {m["current_split"] for m in members} != {"train", "validation"}:
            continue
        m_train = next(m for m in members if m["current_split"] == "train")
        m_val = next(m for m in members if m["current_split"] == "validation")
        train_rec = train[Path(m_train["path"]).name]
        val_rec = validation[Path(m_val["path"]).name]
        tr_regions, va_regions = train_rec["regions"], val_rec["regions"]
        tr_fps = Counter(polygon_fingerprint(r) for r in tr_regions)
        va_fps = Counter(polygon_fingerprint(r) for r in va_regions)
        exact_shared = sum((tr_fps & va_fps).values())
        tr_only, va_only = tr_fps - va_fps, va_fps - tr_fps
        tr_classes = Counter(r["class"] for r in tr_regions)
        va_classes = Counter(r["class"] for r in va_regions)
        class_delta = {c: {"train": tr_classes.get(c, 0), "validation": va_classes.get(c, 0),
                           "delta_validation_minus_train": va_classes.get(c, 0) - tr_classes.get(c, 0)}
                       for c in sorted(set(tr_classes) | set(va_classes))}
        comparison = {
            "sha256": digest,
            "train": {"path": m_train["path"], "region_count": len(tr_regions), "class_counts": dict(sorted(tr_classes.items())),
                      "regions": region_details(tr_regions)},
            "validation": {"path": m_val["path"], "region_count": len(va_regions), "class_counts": dict(sorted(va_classes.items())),
                           "regions": region_details(va_regions)},
            "class_count_comparison": class_delta,
            "exact_same_class_polygon_regions": exact_shared,
            "train_only_polygon_regions": sum(tr_only.values()),
            "validation_only_polygon_regions": sum(va_only.values()),
            "train_only_regions": [d for d in region_details(tr_regions) if d["polygon_fingerprint_sha256"] in tr_only],
            "validation_only_regions": [d for d in region_details(va_regions) if d["polygon_fingerprint_sha256"] in va_only],
            "polygons_differ": bool(tr_only or va_only),
            "arbitration_status": "pending_user_mask_arbitration",
            "proposed_reference": m_train["path"],
            "proposed_split": "train",
            "proposed_duplicate_copy_action": "exclude validation copy from prepared dataset after mask arbitration; retain source file",
        }
        cross_comparisons.append(comparison)
    cross_comparisons.sort(key=lambda row: row["sha256"])
    dump(OUT / "duplicate_annotation_comparison.json", {
        "schema_version": 1, "created_on": date.today().isoformat(),
        "method": "SHA-256 equality for source images; region equality requires identical source class and exact all_x/all_y lists.",
        "groups": cross_comparisons,
        "note": "Different vertex order or sampling is counted as a polygon difference; this comparison does not establish which annotation is correct.",
    })

    # Make a complete proposal for the 18 exact-image groups. Each group has one
    # deterministic reference. All mask conflicts remain explicitly blocked.
    all_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in split_doc["images"]:
        all_groups[row["sha256"]].append(row)
    duplicate_groups = []
    rows_by_path = {r["path"]: r for r in split_doc["images"]}
    for digest, members in sorted(all_groups.items()):
        if len(members) < 2:
            continue
        ordered = sorted(members, key=lambda x: (x["current_split"] != "train", x["path"]))
        reference = ordered[0]
        cross = len({m["current_split"] for m in members}) > 1
        # Annotation signatures come from the duplicate checker inventory.
        old_group = next((g for g in split_doc.get("cross_split_duplicate_groups", []) if g["sha256"] == digest), None)
        old_members = old_group["members"] if old_group else []
        if old_members:
            signatures = {m["path"]: m["annotation_signature_sha256"] for m in old_members}
            class_counts = {m["path"]: m["class_counts"] for m in old_members}
            region_counts = {m["path"]: m["region_count"] for m in old_members}
        else:
            signatures, class_counts, region_counts = {}, {}, {}
        member_rows = []
        for member in ordered:
            canonical = member["path"] == reference["path"]
            member["duplicate_group"] = digest
            member["selected_reference"] = reference["path"]
            member["proposed_split"] = reference["current_split"] if canonical else None
            member["proposed_action"] = "keep_reference_pending_annotation_arbitration" if canonical else "exclude_exact_duplicate_from_prepared_dataset_after_arbitration"
            member["review_required"] = True
            member["status"] = "pending_annotation_arbitration"
            member_rows.append({"path": member["path"], "current_split": member["current_split"],
                                "reference": canonical, "class_counts": class_counts.get(member["path"]),
                                "region_count": region_counts.get(member["path"]),
                                "annotation_signature_sha256": signatures.get(member["path"]),
                                "proposed_action": member["proposed_action"]})
        duplicate_groups.append({"sha256": digest, "cross_split": cross, "members": member_rows,
                                 "reference_path": reference["path"], "reference_split": reference["current_split"],
                                 "annotation_arbitration_required": True,
                                 "status": "proposal; unresolved until mask arbitration"})
    split_doc["status"] = "proposition non appliquée; 18 groupes attendent l'arbitrage des annotations"
    split_doc["policy"] = ("Chaque groupe d'images byte-identiques a une référence déterministe (train prioritaire, sinon chemin trié). "
                            "Les copies redondantes sont proposées à l'exclusion du dataset préparé, sans supprimer les originaux. "
                            "Aucune proposition de groupe ne peut être appliquée avant arbitrage des masques différents.")
    split_doc["duplicate_groups"] = duplicate_groups
    split_doc["summary"] = {"source_images": len(split_doc["images"]), "exact_duplicate_groups": len(duplicate_groups),
                            "redundant_copies_proposed_for_exclusion": sum(len(g["members"]) - 1 for g in duplicate_groups),
                            "cross_split_groups": sum(g["cross_split"] for g in duplicate_groups),
                            "groups_pending_annotation_arbitration": len(duplicate_groups),
                            "dataset_changes_applied": False}
    dump(split_path, split_doc)

    # Keep the HTML file-based and self-contained while syncing its embedded data.
    html_path = OUT / "index.html"
    html = html_path.read_text(encoding="utf-8")
    start = html.index("const data=")
    end = html.index(";{const A=", start)
    html = html[:start] + "const data=" + json.dumps(review_data, ensure_ascii=False).replace("</", "<\\/") + html[end:]
    html_path.write_text(html, encoding="utf-8")

    report_path = OUT / "review_report.md"
    report = report_path.read_text(encoding="utf-8")
    # Remove a previous generated decision appendix so reruns stay idempotent.
    appendix_marker = "\n## Comparaison détaillée des 5 groupes train / validation"
    if appendix_marker in report:
        report = report.split(appendix_marker, 1)[0]
    report = report.replace(
        "Décision provisoire: invalide comme masque visible; vérifier l'image source et le processus d'annotation.",
        "Décision validée: `invalid_as_visible_mask`; exclure cette région uniquement des futurs jeux d'entraînement. L'image et l'annotation originales restent intactes.")
    report = report.replace(
        "Tous les groupes ont une empreinte de polygones différente entre copies; les différences de comptes par classe/région sont particulièrement visibles pour certains. La décision proposée est de conserver l'image train et d'affecter sa copie validation au split train, après arbitrage manuel des masques. Aucune copie n'est déplacée/supprimée.",
        "Les 5 groupes sont byte-identiques comme images, mais ne partagent aucun polygone exact avec même classe entre les annotations train/validation. Les copies de validation sont proposées à l'exclusion du dataset préparé après arbitrage; elles restent dans data/raw. Les détails région par région sont consignés dans `duplicate_annotation_comparison.json`.")
    report = report.replace(
        "`split_manifest.json` couvre chaque image et garde chaque groupe exact dans un split. La proposition déplace logiquement les cinq copies validation vers train (sans opération fichier). Les groupes de doublons exacts internes à un split restent dans leur split. Cette option réduit la validation de cinq copies et ne constitue pas une stratégie définitive d'évaluation; la taille des groupes et la provenance métier doivent être revues avant toute publication.",
        "`split_manifest.json` couvre les 13 945 images et les 18 groupes d'images byte-identiques. Il propose une référence unique par groupe, train prioritaire, et l'exclusion des copies redondantes du dataset préparé. Les 18 groupes attendent encore l'arbitrage de leurs annotations; aucune affectation ni exclusion n'est appliquée aux fichiers source.")
    report = report.replace(
        "`split_manifest.json` couvre les images et garde chaque groupe exact dans un split. La proposition déplace logiquement les cinq copies validation vers train (sans opération fichier). Les groupes de doublons exacts internes à un split restent dans leur split. Cette option réduit la validation de cinq copies et ne constitue pas une stratégie définitive d'évaluation; la taille des groupes et la provenance métier doivent être revues avant toute publication.",
        "`split_manifest.json` couvre les 13 945 images et les 18 groupes d'images byte-identiques. Il propose une référence unique par groupe, train prioritaire, et l'exclusion des copies redondantes du dataset préparé. Les 18 groupes attendent encore l'arbitrage de leurs annotations; aucune affectation ni exclusion n'est appliquée aux fichiers source.")
    report = report.replace("Garder train, arbitrer les masques, regrouper en train", "Référence train; exclure copie validation après arbitrage")
    accepted_section = (
        "## Décisions validées par l'utilisatrice\n\n"
        f"- **{accepted['scope']['image']}**, région 0, classe `rach`: `invalid_as_visible_mask`; exclure cette région seulement des futurs jeux d'entraînement. "
        "L'image originale est conservée, les coordonnées ne sont ni inventées ni modifiées et l'annotation source reste intacte. Décision inscrite dans `decision_log.json` et `annotation_corrections.json`.\n"
        "- Les images redondantes seront représentées par une seule référence par groupe dans le dataset préparé, chaque groupe dans un seul split. "
        "Cette règle est consignée dans le manifeste, mais les 18 groupes exacts restent bloqués jusqu'à l'arbitrage des annotations divergentes. Aucune copie source n'est supprimée.\n\n"
        "## Comparaison détaillée des 5 groupes train / validation\n\n"
        "L'égalité des images est vérifiée par SHA-256. Une région n'est considérée identique que si sa classe et ses tableaux `all_x`/`all_y` sont identiques élément par élément. Les empreintes polygonales et décomptes détaillés sont dans `duplicate_annotation_comparison.json`; les visuels côte à côte et masques superposés sont accessibles dans `index.html`.\n\n"
        "| Groupe | Régions train / validation | Classes train / validation | Régions polygonales exactement partagées | Polygones spécifiques train / validation | Décision en attente |\n"
        "|---|---:|---|---:|---:|---|\n"
    )
    for i, group in enumerate(cross_comparisons, 1):
        t, v = group["train"], group["validation"]
        classes = f"{t['class_counts']} / {v['class_counts']}"
        report += (f"| {i} (`{group['sha256'][:12]}`) | {t['region_count']} / {v['region_count']} | `{classes}` | "
                   f"{group['exact_same_class_polygon_regions']} | {group['train_only_polygon_regions']} / {group['validation_only_polygon_regions']} | "
                   f"Référence train proposée; choisir/réconcilier les masques |\n")
    report += ("\n## Anomalies restantes et blocages\n\n"
               "- La région approuvée est consignée comme exclusion future; elle n'a pas été retirée de l'annotation brute ni matériellement retirée d'un dataset préparé.\n"
               "- Les autres régions hors limites restent en attente, préclassées incertaines (sauf le statut approuvé ci-dessus). Aucune coordonnée n'est proposée.\n"
               "- Les 5 groupes inter-splits ont des différences de polygones; la référence train est proposée, mais l'arbitrage des masques reste nécessaire.\n"
               "- Les 13 autres groupes de doublons exacts sont aussi recensés dans le manifeste. Une seule référence y est proposée; les conflits de masques restent à examiner avant exclusion d'une copie du dataset final.\n"
               "- La génération du dataset préparé et la conversion YOLO restent suspendues jusqu'à validation finale.\n")
    report_path.write_text(report, encoding="utf-8")
    print(f"decision recorded: {accepted['decision_id']}")
    print(f"cross_split_groups={len(cross_comparisons)} all_duplicate_groups={len(duplicate_groups)} pending={len(duplicate_groups)}")
    for i, group in enumerate(cross_comparisons, 1):
        print(f"group {i}: train={group['train']['region_count']} validation={group['validation']['region_count']} shared={group['exact_same_class_polygon_regions']} train_only={group['train_only_polygon_regions']} validation_only={group['validation_only_polygon_regions']}")


if __name__ == "__main__":
    main()
