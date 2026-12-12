from collections import Counter
from datetime import datetime

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.ai.agent.service import analyze_claim
from app.ai.rag.service import (RAGUnavailable, delete_document as delete_rag_document,
                                generate_grounded_answer, index_health, ingest_local_documents,
                                ingest_uploaded_pdf, list_documents as list_rag_documents,
                                search_contracts)
from app.core.security import get_current_user
from app.db.session import get_db
from app.models import (AnalysisReport, Claim, Damage, Document, ImageAnalysis, User,
                        VisionDetectionReview)
from app.schemas.analysis import AnalysisReportRead, RAGSearchRequest

analytics_router = APIRouter(prefix="/analytics", tags=["analytics"])
analysis_router = APIRouter(tags=["analysis"])
rag_router = APIRouter(prefix="/rag", tags=["retrieval"])


@analytics_router.get("/summary")
def get_summary(db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    claims = db.scalars(select(Claim).where(Claim.owner_id == user.id)).all()
    claim_ids = [claim.id for claim in claims]
    documents = db.scalars(select(Document).where(Document.claim_id.in_(claim_ids))).all() if claim_ids else []
    damages = db.scalars(select(Damage).where(Damage.claim_id.in_(claim_ids))).all() if claim_ids else []
    statuses = Counter(claim.status.value for claim in claims)
    monthly = Counter(claim.created_at.strftime("%Y-%m") for claim in claims if claim.created_at)
    return {
        "total_claims": len(claims),
        "open_claims": statuses.get("open", 0) + statuses.get("under_review", 0),
        "claims_by_status": dict(statuses),
        "claims_by_month": dict(sorted(monthly.items())),
        "documents_total": len(documents),
        "documents_by_type": dict(Counter(doc.document_type for doc in documents)),
        "documents_pending_extraction": sum(doc.extraction_status in {"pending", "needs_ocr", "unavailable", "failed"} for doc in documents),
        "damages_total": len(damages),
        "damages_by_type": dict(Counter(damage.damage_type or "unclassified" for damage in damages)),
        "generated_at": datetime.now().astimezone().isoformat(),
    }


@analysis_router.post("/claims/{claim_id}/analyze", status_code=201)
def run_claim_analysis(claim_id: int, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    claim = db.scalar(select(Claim).options(selectinload(Claim.vehicles), selectinload(Claim.documents),
                                            selectinload(Claim.image_analyses))
                      .where(Claim.id == claim_id, Claim.owner_id == user.id))
    if claim is None:
        raise HTTPException(status_code=404, detail="Dossier de sinistre introuvable")
    result = analyze_claim(claim, claim.documents, claim.image_analyses)
    report_evidence = result.setdefault("evidence", [])
    human_reviews = []
    for image_analysis in claim.image_analyses:
        detections = image_analysis.results.get("damage_detections") or []
        reviews = db.scalars(select(VisionDetectionReview).where(
            VisionDetectionReview.image_analysis_id == image_analysis.id)).all()
        by_index = {item.detection_index: item for item in reviews}
        for index, original in enumerate(detections):
            review = by_index.get(index)
            decision = review.decision if review else "pending"
            entry = {"source": "human_review", "image_analysis_id": image_analysis.id,
                     "document_id": image_analysis.document_id, "detection_index": index,
                     "original_prediction": original, "decision": decision,
                     "corrected_category": review.corrected_category if review else None,
                     "description": review.description if review else None,
                     "observation": review.observation if review else None,
                     "justification": review.justification if review else None,
                     "reviewer_id": review.reviewer_id if review else None,
                     "reviewer_name": review.reviewer_name if review else None,
                     "reviewed_at": review.reviewed_at.isoformat() if review and review.reviewed_at else None}
            human_reviews.append(entry)
            report_evidence.append({"kind": "vision_human_review", "source": f"Analyse {image_analysis.id}, détection {index + 1}",
                                       "page": None, "excerpt": f"Décision du gestionnaire : {decision}. " +
                                       (f"Catégorie corrigée : {review.corrected_category}. " if review and review.corrected_category else "") +
                                       (f"Justification : {review.justification}. " if review and review.justification else "") +
                                       (f"Observation : {review.observation}" if review and review.observation else "")})
    if human_reviews:
        result["structured"]["human_vision_reviews"] = human_reviews
    report = AnalysisReport(claim_id=claim.id, summary=result["summary"],
                            recommendations=result["recommendations"], confidence=None,
                            evidence=result["evidence"], analysis=result["structured"])
    db.add(report)
    db.commit()
    db.refresh(report)
    return {"id": report.id, "claim_id": report.claim_id, "summary": report.summary,
            "recommendations": report.recommendations, "confidence": None,
            "analysis": report.analysis, "evidence": report.evidence, "created_at": report.created_at}


@analysis_router.get("/claims/{claim_id}/reports", response_model=list[AnalysisReportRead])
def list_claim_reports(claim_id: int, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    owns_claim = db.scalar(select(Claim.id).where(Claim.id == claim_id, Claim.owner_id == user.id))
    if owns_claim is None:
        raise HTTPException(status_code=404, detail="Dossier de sinistre introuvable")
    return db.scalars(select(AnalysisReport).where(AnalysisReport.claim_id == claim_id).order_by(AnalysisReport.created_at.desc())).all()


@analysis_router.get("/reports", response_model=list[AnalysisReportRead])
def list_reports(skip: int = Query(default=0, ge=0), limit: int = Query(default=100, ge=1, le=200),
                 db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    return db.scalars(select(AnalysisReport).join(Claim).where(Claim.owner_id == user.id)
                      .order_by(AnalysisReport.created_at.desc()).offset(skip).limit(limit)).all()


@rag_router.post("/search")
def search_policy_documents(payload: RAGSearchRequest, user: User = Depends(get_current_user)):
    query = payload.query.strip()
    if len(query) < 3:
        raise HTTPException(status_code=422, detail="query doit contenir entre 3 et 1 000 caractères")
    try:
        ingest_local_documents()
        result = search_contracts(query)
    except RAGUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from None
    return {**result,
            "answer": None if not result["results"] else "Réponse générée désactivée : consultez les extraits cités ci-dessous."}


@rag_router.get("/health")
def rag_health(user: User = Depends(get_current_user)):
    return index_health()


@rag_router.get("/documents")
def rag_documents(user: User = Depends(get_current_user)):
    try:
        return list_rag_documents(user.id)
    except RAGUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from None


@rag_router.post("/ingest", status_code=201)
async def rag_ingest(file: UploadFile | None = File(default=None), include_local: bool = True,
                    user: User = Depends(get_current_user)):
    if file is None and not include_local:
        raise HTTPException(status_code=422, detail="Ajoutez un PDF ou activez include_local.")
    uploaded = None
    if file is not None:
        if (file.content_type or "").split(";", 1)[0].strip().lower() != "application/pdf":
            raise HTTPException(status_code=415, detail="Seuls les documents PDF sont acceptés.")
        content = await file.read(20 * 1024 * 1024 + 1)
        if not content:
            raise HTTPException(status_code=400, detail="Le PDF est vide.")
        try:
            uploaded = ingest_uploaded_pdf(file.filename or "document.pdf", content, user.id)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None
        except RAGUnavailable as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from None
    local = ingest_local_documents() if include_local else {"indexed": 0, "skipped": 0, "errors": []}
    return {"uploaded": uploaded, "local": local}


@rag_router.delete("/documents/{document_id}", status_code=204)
def rag_delete_document(document_id: str, user: User = Depends(get_current_user)):
    try:
        deleted = delete_rag_document(document_id, user.id)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from None
    if not deleted:
        raise HTTPException(status_code=404, detail="Document indexé introuvable")
    return None


@rag_router.post("/query")
def rag_query(payload: RAGSearchRequest, user: User = Depends(get_current_user)):
    try:
        return generate_grounded_answer(payload.query, user.id)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    except RAGUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from None
