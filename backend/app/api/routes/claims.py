import logging
import uuid
from pathlib import Path, PurePosixPath

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.core.config import settings
from app.core.security import get_current_user
from app.db.session import get_db
from app.models import Claim, Document, User, Vehicle
from app.schemas.claim import ClaimCreate, ClaimRead, ClaimUpdate

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/claims", tags=["claims"])
ALLOWED_TYPES = {"application/pdf", "image/jpeg", "image/png", "image/webp"}
FILE_SIGNATURES = {
    "application/pdf": lambda data: data.startswith(b"%PDF-"),
    "image/jpeg": lambda data: data.startswith(b"\xff\xd8\xff"),
    "image/png": lambda data: data.startswith(b"\x89PNG\r\n\x1a\n"),
    "image/webp": lambda data: len(data) >= 12 and data.startswith(b"RIFF") and data[8:12] == b"WEBP",
}
EXTENSIONS = {"application/pdf": ".pdf", "image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp"}
DOCUMENT_TYPES = {"accident_report", "vehicle_registration", "policy", "invoice", "photo", "other"}


def _claim_query(claim_id: int, user: User):
    return (
        select(Claim)
        .options(selectinload(Claim.vehicles), selectinload(Claim.documents), selectinload(Claim.reports))
        .where(Claim.id == claim_id, Claim.owner_id == user.id)
    )


def _get_owned_claim(claim_id: int, db: Session, user: User) -> Claim:
    claim = db.scalar(_claim_query(claim_id, user))
    if claim is None:
        raise HTTPException(status_code=404, detail="Dossier de sinistre introuvable")
    return claim


@router.post("", response_model=ClaimRead, status_code=status.HTTP_201_CREATED)
def create_claim(payload: ClaimCreate, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    claim = Claim(
        reference=f"SIN-{uuid.uuid4().hex[:12].upper()}",
        title=payload.title.strip(),
        insured_name=payload.insured_name.strip(),
        description=payload.description.strip(),
        accident_date=payload.accident_date,
        location=payload.location,
        estimated_amount=payload.estimated_amount,
        owner_id=user.id,
    )
    if payload.vehicle:
        claim.vehicles.append(Vehicle(**payload.vehicle.model_dump()))
    db.add(claim)
    try:
        db.commit()
    except Exception:
        db.rollback()
        logger.exception("Claim creation failed")
        raise HTTPException(status_code=409, detail="Impossible de créer le dossier; vérifiez les données et réessayez") from None
    return _get_owned_claim(claim.id, db, user)


@router.get("", response_model=list[ClaimRead])
def list_claims(skip: int = Query(default=0, ge=0), limit: int = Query(default=50, ge=1, le=100),
                db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    statement = (
        select(Claim)
        .options(selectinload(Claim.vehicles), selectinload(Claim.documents))
        .where(Claim.owner_id == user.id)
        .order_by(Claim.created_at.desc()).offset(skip).limit(limit)
    )
    return db.scalars(statement).all()


@router.get("/{claim_id}", response_model=ClaimRead)
def get_claim(claim_id: int, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    return _get_owned_claim(claim_id, db, user)


@router.patch("/{claim_id}", response_model=ClaimRead)
def update_claim(claim_id: int, payload: ClaimUpdate, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    claim = _get_owned_claim(claim_id, db, user)
    for field, value in payload.model_dump(exclude_unset=True).items():
        setattr(claim, field, value.strip() if isinstance(value, str) else value)
    try:
        db.commit()
    except Exception:
        db.rollback()
        logger.exception("Claim update failed")
        raise HTTPException(status_code=409, detail="Impossible de mettre à jour le dossier") from None
    return _get_owned_claim(claim_id, db, user)


@router.delete("/{claim_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_claim(claim_id: int, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    claim = _get_owned_claim(claim_id, db, user)
    storage_root = settings.storage_dir.resolve()
    stored_paths = [Path(doc.stored_path).resolve() for doc in claim.documents]
    db.delete(claim)
    db.commit()
    for path in stored_paths:
        if storage_root not in path.parents:
            logger.error("Refusing to delete document outside storage root: %s", path)
            continue
        try:
            path.unlink(missing_ok=True)
        except OSError:
            logger.exception("Could not remove uploaded file %s", path)
    return None


@router.post("/{claim_id}/documents", response_model=ClaimRead, status_code=status.HTTP_201_CREATED)
async def upload_document(claim_id: int, file: UploadFile = File(...), document_type: str = Form(default="other"),
                          db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    _get_owned_claim(claim_id, db, user)
    if document_type not in DOCUMENT_TYPES:
        raise HTTPException(status_code=422, detail=f"Type de document invalide. Valeurs admises : {', '.join(sorted(DOCUMENT_TYPES))}")
    content_type = (file.content_type or "").split(";", 1)[0].strip().lower()
    if content_type not in ALLOWED_TYPES:
        raise HTTPException(status_code=415, detail="Format refusé. Utilisez PDF, JPEG, PNG ou WebP.")
    content = await file.read(settings.max_upload_size + 1)
    if not content:
        raise HTTPException(status_code=400, detail="Le fichier est vide")
    if len(content) > settings.max_upload_size:
        raise HTTPException(status_code=413, detail=f"Fichier trop volumineux (maximum {settings.max_upload_size // (1024 * 1024)} Mo)")
    if not FILE_SIGNATURES[content_type](content):
        raise HTTPException(status_code=415, detail="Le contenu du fichier ne correspond pas au format annoncé")
    if content_type.startswith("image/"):
        try:
            from io import BytesIO
            from PIL import Image
            with Image.open(BytesIO(content)) as image:
                image.verify()
        except Exception:
            raise HTTPException(status_code=415, detail="Image illisible ou endommagée") from None

    original_name = PurePosixPath((file.filename or "document").replace("\\", "/")).name[:255] or "document"
    safe_name = f"{uuid.uuid4().hex}{EXTENSIONS[content_type]}"
    directory = (settings.storage_dir / str(claim_id)).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / safe_name
    try:
        destination.write_bytes(content)
        document = Document(claim_id=claim_id, filename=original_name, stored_path=str(destination),
                            content_type=content_type, file_size=len(content), document_type=document_type,
                            extraction_status="pending")
        db.add(document)
        db.commit()
    except Exception:
        db.rollback()
        destination.unlink(missing_ok=True)
        logger.exception("Document upload failed")
        raise HTTPException(status_code=500, detail="Échec de l'enregistrement du document") from None
    return _get_owned_claim(claim_id, db, user)
