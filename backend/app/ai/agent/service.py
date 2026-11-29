from __future__ import annotations

import json
import re
from typing import Any

from app.ai.nlp.service import analyze_description
from app.ai.rag.service import RAGUnavailable, search_contracts
from app.models import Claim, Document

REQUIRED_DOCUMENT_TYPES = {"accident_report": "Constat / déclaration d'accident", "policy": "Contrat ou attestation d'assurance"}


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
        vision_evidence.append({"kind": "vision_model", "source": image_document.filename if image_document else f"Document {analysis.document_id}",
                                "page": None, "excerpt": result.get("note", "Résultat du modèle visuel"),
                                "analysis_type": analysis.analysis_type, "model_name": analysis.model_name,
                                "vehicle_detections": result.get("vehicle_detections", []),
                                "damage_detections": result.get("damage_detections", []),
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
        next_steps.append("Demander les documents contractuels et le constat manquants.")
    if description_check["inconsistencies"]:
        next_steps.append("Vérifier avec le déclarant la chronologie et la date du sinistre.")
    if retrieval["results"]:
        next_steps.append("Comparer manuellement les extraits cités aux conditions du contrat du client.")
    else:
        next_steps.append("Consulter le contrat du client avant toute conclusion de garantie.")
    next_steps.append("Faire valider les dommages et la responsabilité par le gestionnaire; cette analyse ne prend aucune décision d'indemnisation.")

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
        summary_parts.append(f"Résultats enregistrés de {len(vision_evidence)} analyse(s) d'image inclus; la présence d'un véhicule n'est pas interprétée comme un dommage.")
    summary_parts.append(f"Pièces enregistrées : {len(documents)}. Documents manquants selon la liste minimale : {len(missing)}.")
    summary_parts.append("Traitement transparent par règles; aucun modèle génératif, OCR ou détecteur de dommage n'a été exécuté par cet agent.")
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
            "evidence": [*retrieval["results"], *extracted_evidence, *vision_evidence],
            "stored_findings": json.dumps(findings, ensure_ascii=False)}
