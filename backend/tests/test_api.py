from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app import main
from app.core.config import Settings, settings
from app.db.base import Base
from app.models.entities import AnalysisReport, Claim, Damage, Document, InsurancePolicy, User, Vehicle
from app.db.session import get_db


@pytest.fixture
def client(tmp_path, monkeypatch) -> Iterator[TestClient]:
    test_engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}", connect_args={"check_same_thread": False})
    TestingSession = sessionmaker(bind=test_engine, autoflush=False, autocommit=False)
    monkeypatch.setattr(main, "migrate_database", lambda: Base.metadata.create_all(bind=test_engine))
    monkeypatch.setattr(settings, "storage_dir", tmp_path / "uploads")

    def override_get_db():
        db = TestingSession()
        try:
            yield db
        finally:
            db.close()

    main.app.dependency_overrides[get_db] = override_get_db
    with TestClient(main.app) as test_client:
        registered = test_client.post("/api/v1/auth/register", json={
            "full_name": "Test Gestionnaire", "email": "test@example.com", "password": "Strong-test-pass-123",
        })
        assert registered.status_code == 201
        test_client.headers.update({"Authorization": f"Bearer {registered.json()['access_token']}"})
        yield test_client
    main.app.dependency_overrides.clear()
    test_engine.dispose()


def create_claim(client: TestClient) -> dict:
    response = client.post("/api/v1/claims", json={
        "insured_name": "Marie Test",
        "title": "Collision à un carrefour",
        "description": "Collision arrière en ville.",
        "vehicle": {"make": "Renault", "model": "Clio", "year": 2021},
    })
    assert response.status_code == 201
    return response.json()


def test_health_and_claim_crud(client: TestClient):
    assert client.get("/api/v1/health").json()["status"] == "ok"

    created = create_claim(client)
    claim_id = created["id"]
    assert created["vehicles"][0]["make"] == "Renault"
    assert client.get("/api/v1/claims", params={"skip": 0, "limit": 10}).json()[0]["id"] == claim_id
    assert client.get(f"/api/v1/claims/{claim_id}").status_code == 200

    updated = client.patch(f"/api/v1/claims/{claim_id}", json={"status": "under_review", "location": "Rabat"})
    assert updated.status_code == 200
    assert updated.json()["status"] == "under_review"
    assert updated.json()["location"] == "Rabat"

    assert client.delete(f"/api/v1/claims/{claim_id}").status_code == 204
    assert client.get(f"/api/v1/claims/{claim_id}").status_code == 404
    assert client.delete(f"/api/v1/claims/{claim_id}").status_code == 404


def test_claim_validation_and_pagination(client: TestClient):
    assert client.post("/api/v1/claims", json={"insured_name": "Marie Test", "title": "x", "description": "short"}).status_code == 422
    assert client.post("/api/v1/claims", json={"insured_name": "Marie Test", "title": "Accident valide", "description": "Description valide", "estimated_amount": -5}).status_code == 422
    assert client.get("/api/v1/claims", params={"limit": 101}).status_code == 422
    claim_id = create_claim(client)["id"]
    assert client.patch(f"/api/v1/claims/{claim_id}", json={"status": "unknown"}).status_code == 422
    assert client.patch(f"/api/v1/claims/{claim_id}", json={"title": None}).status_code == 422
    assert client.patch(f"/api/v1/claims/{claim_id}", json={"status": None}).status_code == 422


def test_claim_rejects_blank_text_and_non_finite_amount(client: TestClient):
    base = {"insured_name": "Marie Test", "title": "Accident valide", "description": "Description valide"}
    assert client.post("/api/v1/claims", json={**base, "title": "   "}).status_code == 422
    non_finite = '{"insured_name":"Marie Test","title":"Accident valide","description":"Description valide","estimated_amount":NaN}'
    assert client.post("/api/v1/claims", content=non_finite, headers={"Content-Type": "application/json"}).status_code == 422
    claim_id = create_claim(client)["id"]
    assert client.patch(f"/api/v1/claims/{claim_id}", json={"location": "   "}).status_code == 422


def test_upload_validates_format_size_and_persists_file(client: TestClient, monkeypatch):
    claim_id = create_claim(client)["id"]

    unsupported = client.post(f"/api/v1/claims/{claim_id}/documents", files={"file": ("x.txt", b"text", "text/plain")})
    assert unsupported.status_code == 415
    spoofed = client.post(f"/api/v1/claims/{claim_id}/documents", files={"file": ("fake.pdf", b"not a PDF", "application/pdf")})
    assert spoofed.status_code == 415
    empty = client.post(f"/api/v1/claims/{claim_id}/documents", files={"file": ("empty.pdf", b"", "application/pdf")})
    assert empty.status_code == 400

    pdf = b"%PDF-1.7\nminimal test document"
    uploaded = client.post(f"/api/v1/claims/{claim_id}/documents", files={"file": ("..\\receipt.pdf", pdf, "application/pdf")})
    assert uploaded.status_code == 201
    document = uploaded.json()["documents"][0]
    assert document["filename"] == "receipt.pdf"
    assert document["file_size"] == len(pdf)
    stored_files = list((settings.storage_dir / str(claim_id)).iterdir())
    assert len(stored_files) == 1 and stored_files[0].read_bytes() == pdf

    monkeypatch.setattr(settings, "max_upload_size", 5)
    too_large = client.post(f"/api/v1/claims/{claim_id}/documents", files={"file": ("large.pdf", pdf, "application/pdf")})
    assert too_large.status_code == 413


def test_pdf_text_extraction_and_ocr_status(client: TestClient):
    import pymupdf
    from io import BytesIO
    pdf_doc = pymupdf.open()
    page = pdf_doc.new_page()
    page.insert_text((72, 72), "Constat amiable, accident du 03/02/2026.")
    pdf_bytes = pdf_doc.tobytes()
    pdf_doc.close()
    claim_id = create_claim(client)["id"]
    response = client.post(f"/api/v1/claims/{claim_id}/documents", files={"file": ("constat.pdf", pdf_bytes, "application/pdf")}, data={"document_type": "accident_report"})
    assert response.status_code == 201
    doc_id = response.json()["documents"][0]["id"]
    extracted = client.post(f"/api/v1/documents/{doc_id}/extract")
    assert extracted.status_code == 200
    assert "Constat amiable" in extracted.json()["text"]
    assert extracted.json()["extraction_status"] == "extracted"
    persisted = client.get(f"/api/v1/documents/{doc_id}/extraction")
    assert persisted.status_code == 200 and "Constat amiable" in persisted.json()["text"]


def test_agent_rag_search_endpoint_returns_citations(client: TestClient):
    response = client.post("/api/v1/rag/search", json={"query": "garantie automobile accident exclusion"})
    assert response.status_code == 200
    result = response.json()
    assert result["method"] == "BM25 lexical, sans embeddings ni génération LLM"
    assert result["results"]
    assert all("source" in item and "page" in item for item in result["results"])


def test_upload_requires_existing_claim(client: TestClient):
    response = client.post("/api/v1/claims/12345/documents", files={"file": ("x.pdf", b"%PDF-1.7", "application/pdf")})
    assert response.status_code == 404


def test_authentication_and_claim_isolation(client: TestClient):
    assert client.get("/api/v1/claims", headers={"Authorization": "Bearer invalid"}).status_code == 401
    assert client.post("/api/v1/auth/login", json={"email": "test@example.com", "password": "incorrect-password"}).status_code == 401
    other = client.post("/api/v1/auth/register", json={
        "full_name": "Autre Gestionnaire", "email": "other@example.com", "password": "Other-strong-pass-123",
    })
    assert other.status_code == 201
    claim = create_claim(client)
    response = client.get(f"/api/v1/claims/{claim['id']}", headers={"Authorization": f"Bearer {other.json()['access_token']}"})
    assert response.status_code == 404


def test_analytics_documents_and_model_unavailable_are_truthful(client: TestClient):
    claim = create_claim(client)
    summary = client.get("/api/v1/analytics/summary").json()
    assert summary["total_claims"] == 1
    assert summary["open_claims"] == 1
    pdf = b"%PDF-1.7\nminimal test document"
    response = client.post(f"/api/v1/claims/{claim['id']}/documents", files={"file": ("policy.pdf", pdf, "application/pdf")}, data={"document_type": "policy"})
    assert response.status_code == 201
    assert len(client.get("/api/v1/documents").json()) == 1
    uploaded_doc = response.json()["documents"][0]
    assert client.get(f"/api/v1/documents/{uploaded_doc['id']}/download").status_code == 200
    detection = client.post(f"/api/v1/documents/{uploaded_doc['id']}/detect-damages")
    assert detection.status_code == 415


def test_claim_agent_report_persists_real_retrieval_evidence(client: TestClient):
    claim = create_claim(client)
    response = client.post(f"/api/v1/claims/{claim['id']}/analyze")
    assert response.status_code == 201
    result = response.json()
    assert result["analysis"]["mode"] == "rules_and_retrieval_only"
    assert result["analysis"]["decision"] == "human_review_required"
    assert result["confidence"] is None
    assert result["analysis"]["missing_documents"]
    reports = client.get(f"/api/v1/claims/{claim['id']}/reports")
    assert reports.status_code == 200 and len(reports.json()) == 1


def test_models_and_postgresql_configuration(client: TestClient):
    expected_tables = {"users", "claims", "vehicles", "documents", "damages", "insurance_policies", "analysis_reports"}
    assert expected_tables <= set(Base.metadata.tables)
    # Ensure ORM mappings for all requested entities are registered and PostgreSQL URLs parse.
    assert all(model.__table__.name in expected_tables for model in (User, Claim, Vehicle, Document, Damage, InsurancePolicy, AnalysisReport))
    postgres_settings = Settings(database_url="postgresql+psycopg://insurai:test@localhost:5432/insurai")
    from sqlalchemy.engine import make_url
    assert make_url(postgres_settings.database_url).drivername == "postgresql+psycopg"


def test_frontend_origin_is_allowed_by_cors(client: TestClient):
    response = client.options("/api/v1/health", headers={
        "Origin": "http://localhost:5173",
        "Access-Control-Request-Method": "GET",
    })
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://localhost:5173"
