import logging
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import FileResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.ai.ocr.service import OCRUnavailable, extract_document
from app.ai.vision.service import ModelUnavailable, analyze_experimental_damage_image, detect_damages
from app.core.config import settings
from app.core.security import get_current_user
from app.db.session import get_db
from app.models import Claim, Damage, Document, ImageAnalysis, User
from app.schemas.analysis import DocumentListRead

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/documents", tags=["documents"])


def _get_owned_document(document_id: int, db: Session, user: User) -> Document:
    document = db.scalar(select(Document).join(Claim).where(Document.id == document_id, Claim.owner_id == user.id))
    if document is None:
        raise HTTPException(status_code=404, detail="Document introuvable")
    return document


@router.get("", response_model=list[DocumentListRead])
def list_documents(skip: int = 0, limit: int = 100, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    if skip < 0 or not 1 <= limit <= 200:
        raise HTTPException(status_code=422, detail="skip doit être positif et limit compris entre 1 et 200")
    rows = db.execute(
        select(Document, Claim.reference, Claim.title)
        .join(Claim, Claim.id == Document.claim_id)
        .where(Claim.owner_id == user.id)
        .order_by(Document.uploaded_at.desc()).offset(skip).limit(limit)
    ).all()
    return [DocumentListRead(id=doc.id, claim_id=doc.claim_id, claim_reference=reference, claim_title=title,
                             filename=doc.filename, content_type=doc.content_type, file_size=doc.file_size,
                             document_type=doc.document_type, extraction_status=doc.extraction_status,
                             uploaded_at=doc.uploaded_at) for doc, reference, title in rows]


@router.get("/{document_id}/download")
def download_document(document_id: int, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    document = _get_owned_document(document_id, db, user)
    root = settings.storage_dir.resolve()
    path = Path(document.stored_path).resolve()
    if root not in path.parents:
        logger.error("Refusing to serve path outside storage root for document %s", document_id)
        raise HTTPException(status_code=500, detail="Chemin du document invalide")
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Fichier stocké introuvable")
    return FileResponse(path, media_type=document.content_type, filename=document.filename)


@router.get("/{document_id}/extraction")
def get_extraction_result(document_id: int, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    document = _get_owned_document(document_id, db, user)
    return {"document_id": document.id, "filename": document.filename,
            "extraction_status": document.extraction_status, "text": document.extracted_text}


@router.post("/{document_id}/extract")
def extract_document_text(document_id: int, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    document = _get_owned_document(document_id, db, user)
    path = Path(document.stored_path).resolve()
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Fichier stocké introuvable")
    try:
        result = extract_document(path, document.content_type)
    except OCRUnavailable as exc:
        document.extraction_status = "unavailable"
        db.commit()
        raise HTTPException(status_code=503, detail=str(exc)) from None
    except Exception as exc:
        logger.exception("Document extraction failed for %s", document_id)
        document.extraction_status = "failed"
        db.commit()
        raise HTTPException(status_code=422, detail=f"Extraction impossible: {type(exc).__name__}") from None
    document.extracted_text = result["text"] or None
    document.extraction_status = "needs_ocr" if result.get("needs_ocr") else ("extracted" if result["text"] else "empty")
    db.commit()
    return {"document_id": document.id, "filename": document.filename, **result,
            "extraction_status": document.extraction_status,
            "note": "Le texte extrait est une extraction, pas une interprétation ni une validation de sinistre."}


@router.post("/{document_id}/detect-damages", status_code=status.HTTP_201_CREATED)
def run_damage_detection(document_id: int, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    document = _get_owned_document(document_id, db, user)
    if not document.content_type.startswith("image/"):
        raise HTTPException(status_code=415, detail="La détection de dommages nécessite une image")
    try:
        detections = detect_damages(Path(document.stored_path))
    except ModelUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from None
    saved = []
    for item in detections:
        coordinates = {"bbox_xyxy": item["bbox_xyxy"], "polygon_xy": item.get("polygon_xy")}
        damage = Damage(claim_id=document.claim_id, image_document_id=document.id,
                        description=f"Détection du modèle configuré, classe {item['damage_type']}",
                        damage_type=item["damage_type"], confidence=item["confidence"], coordinates=coordinates)
        db.add(damage)
        saved.append(item)
    db.commit()
    return {"document_id": document.id, "model_configured": True, "detections": saved,
            "note": "Résultat du modèle configuré; à vérifier par le gestionnaire. Une liste vide ne signifie pas absence de dommage."}


@router.post("/{document_id}/analyze-image", status_code=status.HTTP_201_CREATED)
def analyze_uploaded_image(document_id: int, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    document = _get_owned_document(document_id, db, user)
    if not document.content_type.startswith("image/"):
        raise HTTPException(status_code=415, detail="L'analyse visuelle nécessite une image")
    path = Path(document.stored_path).resolve()
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Fichier image stocké introuvable")
    try:
        result = analyze_experimental_damage_image(path)
    except ModelUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from None
    analysis_type = "experimental_damage_detection" if result["damage_model_available"] else "vehicle_presence_only"
    row = ImageAnalysis(claim_id=document.claim_id, document_id=document.id, analysis_type=analysis_type,
                        model_name=result["model_name"], results=result)
    db.add(row)
    db.commit()
    db.refresh(row)
    return {"id": row.id, "document_id": row.document_id, "analysis_type": row.analysis_type,
            "model_name": row.model_name, "results": row.results, "created_at": row.created_at}


@router.get("/{document_id}/image-analyses")
def list_image_analyses(document_id: int, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    _get_owned_document(document_id, db, user)
    rows = db.scalars(select(ImageAnalysis).where(ImageAnalysis.document_id == document_id)
                      .order_by(ImageAnalysis.created_at.desc())).all()
    return [{"id": row.id, "document_id": row.document_id, "analysis_type": row.analysis_type,
             "model_name": row.model_name, "results": row.results, "created_at": row.created_at} for row in rows]
