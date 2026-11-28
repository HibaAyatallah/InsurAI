from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import analysis, auth, claims, documents, health
from app.core.config import settings
from app.db.migrations import migrate_database


@asynccontextmanager
async def lifespan(_: FastAPI):
    migrate_database()
    yield


app = FastAPI(title=settings.app_name, version="0.1.0", description="API de gestion et d'analyse des sinistres automobiles", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_: Request, exc: RequestValidationError):
    # Pydantic may include non-finite floats or large/sensitive raw values in
    # `input`; keep useful field diagnostics while ensuring valid JSON output.
    errors = [{key: error[key] for key in ("loc", "msg", "type") if key in error}
              for error in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": errors})


app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_credentials=True, allow_methods=["*"], allow_headers=["*"])
app.include_router(health.router, prefix="/api/v1")
app.include_router(auth.router, prefix="/api/v1")
app.include_router(claims.router, prefix="/api/v1")
app.include_router(documents.router, prefix="/api/v1")
app.include_router(analysis.analytics_router, prefix="/api/v1")
app.include_router(analysis.analysis_router, prefix="/api/v1")
app.include_router(analysis.rag_router, prefix="/api/v1")


@app.get("/", include_in_schema=False)
def root():
    return {"name": settings.app_name, "docs": "/docs", "health": "/api/v1/health"}
