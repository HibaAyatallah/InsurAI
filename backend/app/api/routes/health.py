from fastapi import APIRouter

router = APIRouter(tags=["health"])


@router.get("/health", summary="État du serveur")
def health():
    return {"status": "ok", "service": "InsurAI API"}
