from __future__ import annotations

import json
import re
from typing import Any

from app.ai.nlp.service import analyze_description
from app.ai.rag.service import RAGUnavailable, search_contracts
from app.models import Claim, Document

REQUIRED_DOCUMENT_TYPES = {"accident_report": "Constat / déclaration d'accident", "policy": "Contrat ou attestation d'assurance"}


def _vision_excerpt(result: dict[str, Any], detections: list[dict[str, Any]]) -> str:
    warning = result.get("warning") or result.get("note") or "Résultat expérimental du modèle visuel."
    if not result.get("damage_model_available"):
        return f"Analyse visuelle sans classes de dommages InsurAI. {warning}"
    if not detections:
        return f"0 détection du modèle expérimental. L'absence de détection ne signifie pas l'absence de dommage. {warning}"
    labels = []
    for item in detections:
        original_name = item.get("class_name") or item.get("damage_type") or "classe inconnue"
        name = item.get("label_fr") or item.get("damage_type") or original_name
        class_id = item.get("class_id")
        class_suffix = f" [{original_name}, classe {class_id}]" if class_id is not None else f" [{original_name}]"
        confidence = float(item.get("confidence") or 0)
        labels.append(f"{name}{class_suffix} (confiance du modèle {confidence:.0%})")
    return (
        f"{len(detections)} détection(s) expérimentale(s) : {', '.join(labels)}. "
        "Ce score n'est pas une probabilité de dommage réel. " + warning
    )


def analyze_claim(claim: Claim, documents: list[Document], image_analyses: list[Any] | None = None) -> dict[str, Any]:
    """Orchestrate transparent validation and retrieval rules, not an LLM."""
    doc_types = {document.document_type for document in documents}
    missing = [{"type": kind, "label": label} for kind, label in REQUIRED_DOCUMENT_TYPES.items() if kind not in doc_types]
    extracted = [document for document in documents if document.extracted_text and document.extracted_text.strip()]
    analysis_text = "\n\n".join([claim.description, *(document.extracted_text or "" for document in extracted)])
    description_check = analyze_description(analysis_text, claim.accident_date)
    extracted_evidence: list[dict[str, Any]] = []
    for document in extracted:
        text = document.extracted_text or ""
        page_parts = re.findall(r"\[Page (\d+)\]\s*(.*?)(?=\n\s*\[Page \d+\]|\Z)", text, flags=re.DOTALL)
        if page_parts:
            extracted_evidence.extend({"kind": "ocr_or_pdf_extraction", "source": document.filename,
                                       "page": int(page), "excerpt": excerpt.strip()[:700]}
                                      for page, excerpt in page_parts if excerpt.strip())
        else:
            extracted_evidence.append({"kind": "ocr_or_pdf_extraction", "source": document.filename,
                                       "page": None, "excerpt": text.strip()[:700]})
    vision_evidence = []
    for analysis in image_analyses or []:
        result = analysis.results or {}
        image_document = next((item for item in documents if item.id == analysis.document_id), None)
        detections = result.get("damage_detections", [])
        vision_evidence.append({"kind": "vision_model", "source": image_document.filename if image_document else f"Document {analysis.document_id}",
                                "page": None, "excerpt": _vision_excerpt(result, detections),
                                "analysis_type": analysis.analysis_type, "model_name": analysis.model_name,
                                "vehicle_detections": result.get("vehicle_detections", []),
                                "damage_detections": detections,
                                "detection_count": result.get("detection_count", len(detections)),
                                "damage_model_available": result.get("damage_model_available", False)})
    vehicle = claim.vehicles[0] if claim.vehicles else None
    retrieval_query = "garantie exclusions sinistre accident automobile " + " ".join(description_check["event_mentions"])
    try:
        retrieval = search_contracts(retrieval_query, top_k=4)
    except RAGUnavailable as exc:
        retrieval = {"status": "unavailable", "results": [], "message": str(exc)}

    findings: list[dict[str, Any]] = []
    for item in missing:
        findings.append({"type": "missing_document", **item})
    for item in description_check["inconsistencies"]:
        findings.append({"type": "description_inconsistency", **item})
    if retrieval["status"] == "not_found":
        findings.append({"type": "policy_evidence_not_found", "message": retrieval["message"]})
    elif retrieval["status"] in {"unavailable", "no_documents"}:
        findings.append({"type": "policy_retrieval_unavailable", "message": retrieval["message"]})

    next_steps = []
    if missing:
        labels = [item["label"] for item in missing]
        next_steps.append("Demander uniquement les pièces manquantes : " + ", ".join(labels) + ".")
    if description_check["inconsistencies"]:
        next_steps.append("Vérifier avec le déclarant la chronologie et la date du sinistre.")
    if retrieval["results"]:
        next_steps.append("Comparer manuellement les extraits cités aux conditions du contrat du client. Un extrait ne prouve pas que la clause s'applique à ce dossier.")
    else:
        next_steps.append("Consulter le contrat du client avant toute conclusion de garantie.")
    if any(item.get("damage_model_available") for item in vision_evidence):
        next_steps.append("Revoir les détections expérimentales sur les images. Elles n'évaluent ni le coût de réparation, ni la responsabilité.")
    next_steps.append("Faire valider les dommages et la responsabilité par le gestionnaire; cette analyse ne prend aucune décision d'indemnisation.")
    next_steps = list(dict.fromkeys(next_steps))

    summary_parts = [f"Dossier {claim.reference} — {claim.title}."]
    if claim.insured_name:
        summary_parts.append(f"Assuré : {claim.insured_name}.")
    if vehicle:
        vehicle_text = " ".join(value for value in (vehicle.make, vehicle.model, vehicle.registration) if value)
        if vehicle_text:
            summary_parts.append(f"Véhicule : {vehicle_text}.")
    summary_parts.append(f"Déclaration : {claim.description[:700]}")
    if claim.estimated_amount is not None:
        summary_parts.append(f"Montant estimé saisi dans le dossier : {claim.estimated_amount:.2f} (devise non renseignée).")
    if extracted:
        summary_parts.append(f"Texte réellement extrait de {len(extracted)} pièce(s) jointes pris en compte pour les contrôles de cohérence.")
    if vision_evidence:
        experimental = [item for item in vision_evidence if item.get("damage_model_available")]
        if experimental:
            detection_count = sum(len(item.get("damage_detections") or []) for item in experimental)
            summary_parts.append(
                f"Observations expérimentales : {len(experimental)} analyse(s) du modèle baseline, "
                f"{detection_count} détection(s) enregistrée(s). Ces scores sont des confiances du modèle, "
                "pas une expertise ni une probabilité de dommage réel. L'absence de détection ne signifie pas l'absence de dommage."
            )
        else:
            summary_parts.append(
                f"Observations d'image : {len(vision_evidence)} résultat(s) enregistré(s). "
                "La présence d'un véhicule n'est pas interprétée comme un dommage."
            )
    if retrieval["results"]:
        summary_parts.append(f"Informations documentaires citées : {len(retrieval['results'])} extrait(s), à vérifier sur le contrat du dossier.")
    elif retrieval["status"] in {"unavailable", "no_documents"}:
        summary_parts.append("Informations documentaires citées : recherche indisponible.")
    else:
        summary_parts.append("Informations documentaires citées : aucun extrait retenu.")
    summary_parts.append(f"Informations manquantes : {len(missing)} document(s) de la liste minimale.")
    summary_parts.append(
        "Limites : synthèse d'aide à la revue à partir des informations déjà enregistrées. "
        "Aucune décision d'indemnisation, de responsabilité ou de rejet. "
        "Cette synthèse ne relance pas l'OCR, le détecteur ni le modèle de génération."
    )
    structured = {"mode": "rules_and_hybrid_retrieval",
                  "claim_fields": {"reference": claim.reference, "estimated_amount": claim.estimated_amount,
                                   "accident_date": claim.accident_date.isoformat() if claim.accident_date else None},
                  "description_analysis": description_check,
                  "missing_documents": missing, "policy_retrieval": retrieval,
                  "extracted_document_evidence": extracted_evidence,
                  "vision_model_results": vision_evidence,
                  "findings": findings, "next_steps": next_steps,
                  "decision": "human_review_required", "confidence": None}
    summary = " ".join(summary_parts)
    recommendation_text = "\n".join(f"- {step}" for step in next_steps)
    return {"summary": summary, "recommendations": recommendation_text, "structured": structured,
            "evidence": [*({"kind": "contract_retrieval", **item} for item in retrieval["results"]),
                         *extracted_evidence, *vision_evidence],
            "stored_findings": json.dumps(findings, ensure_ascii=False)}
