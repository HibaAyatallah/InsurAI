from collections import Counter
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.ai.agent.service import analyze_claim
from app.ai.rag.service import RAGUnavailable, search_contracts
from app.core.security import get_current_user
from app.db.session import get_db
from app.models import AnalysisReport, Claim, Damage, Document, User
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
    claim = db.scalar(select(Claim).options(selectinload(Claim.vehicles), selectinload(Claim.documents))
                      .where(Claim.id == claim_id, Claim.owner_id == user.id))
    if claim is None:
        raise HTTPException(status_code=404, detail="Dossier de sinistre introuvable")
    result = analyze_claim(claim, claim.documents)
    report = AnalysisReport(claim_id=claim.id, summary=result["summary"],
                            recommendations=result["recommendations"], confidence=None,
                            evidence=result["evidence"])
    db.add(report)
    db.commit()
    db.refresh(report)
    return {"id": report.id, "claim_id": report.claim_id, "summary": report.summary,
            "recommendations": report.recommendations, "confidence": None,
            "analysis": result["structured"], "created_at": report.created_at}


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
        result = search_contracts(query)
    except RAGUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from None
    return {**result, "method": "BM25 lexical, sans embeddings ni génération LLM",
            "answer": None if not result["results"] else "Réponse générée désactivée : consultez les extraits cités ci-dessous."}
