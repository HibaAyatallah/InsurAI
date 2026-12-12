from collections.abc import Iterator
from pathlib import Path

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


def test_agent_rag_search_endpoint_returns_citations(client: TestClient, tmp_path, monkeypatch):
    from app.ai.rag import service

    source_dir = tmp_path / "policies"
    source_dir.mkdir()
    pdf = Path(__file__).resolve().parents[2] / "data" / "raw" / "insurance_documents" / "arrete_1053_06_0.pdf"
    (source_dir / pdf.name).write_bytes(pdf.read_bytes())
    monkeypatch.setattr(settings, "rag_index_path", tmp_path / "rag.sqlite3")
    monkeypatch.setattr(settings, "rag_upload_dir", tmp_path / "uploads")
    monkeypatch.setattr(settings, "insurance_docs_dir", source_dir)
    monkeypatch.setattr(service, "_embed", lambda texts, query=False: [[1.0, 0.0] for _ in texts])
    response = client.post("/api/v1/rag/search", json={"query": "garantie automobile accident exclusion"})
    assert response.status_code == 200
    result = response.json()
    # The fixture deliberately returns one constant vector for every text, so
    # the service must reject that uninformative vector signal and use BM25.
    assert result["method"] == "BM25 (signal vectoriel constant écarté)"
    assert result["vector_signal_active"] is False
    assert result["results"]
    assert all("source" in item and "page" in item for item in result["results"])


def test_rag_ingest_query_citations_and_private_document_deletion(client: TestClient, tmp_path, monkeypatch):
    from app.ai.rag import service as rag_service

    import pymupdf

    monkeypatch.setattr(settings, "rag_index_path", tmp_path / "rag.sqlite3")
    monkeypatch.setattr(settings, "rag_upload_dir", tmp_path / "rag_uploads")
    monkeypatch.setattr(settings, "insurance_docs_dir", tmp_path / "empty_corpus")
    monkeypatch.setattr(settings, "rag_min_score", 0.3)
    settings.insurance_docs_dir.mkdir(parents=True)
    monkeypatch.setattr(rag_service, "_embed", lambda texts, query=False: [[1.0, 0.0] for _ in texts])
    monkeypatch.setattr(rag_service, "_generate", lambda *_: "La franchise mentionnée est de 10 % [S1].")

    local_ingest = client.post("/api/v1/rag/ingest?include_local=true", data={})
    assert local_ingest.status_code == 201, local_ingest.text
    assert local_ingest.json()["local"]["errors"] == []

    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text((72, 72), "La franchise automobile est de 10 pour cent.")
    content = pdf.tobytes()
    pdf.close()
    imported = client.post("/api/v1/rag/ingest?include_local=false",
                           files={"file": ("contrat.pdf", content, "application/pdf")})
    assert imported.status_code == 201, imported.text
    document_id = imported.json()["uploaded"]["document_id"]
    listed = client.get("/api/v1/rag/documents")
    assert listed.status_code == 200 and len(listed.json()) == 1
    answer = client.post("/api/v1/rag/query", json={"query": "Quelle franchise est prévue ?"})
    assert answer.status_code == 200, answer.text
    assert "[S1]" in answer.json()["answer"]
    assert answer.json()["citations"][0]["source"] == "contrat.pdf"
    assert answer.json()["citations"][0]["page"] == 1

    other = client.post("/api/v1/auth/register", json={
        "full_name": "Compte Isolé", "email": "rag-other@example.com", "password": "Other-strong-pass-123",
    }).json()
    hidden = client.get("/api/v1/rag/documents", headers={"Authorization": f"Bearer {other['access_token']}"})
    assert hidden.status_code == 200 and hidden.json() == []
    removed = client.delete(f"/api/v1/rag/documents/{document_id}")
    assert removed.status_code == 204
    assert client.get("/api/v1/rag/documents").json() == []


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


def test_experimental_damage_analysis_persists_boxes_and_warning(client: TestClient, monkeypatch):
    from io import BytesIO
    from PIL import Image
    from app.api.routes import documents as document_routes

    claim = create_claim(client)
    image_bytes = BytesIO()
    Image.new("RGB", (24, 24), color="white").save(image_bytes, format="JPEG")
    uploaded = client.post(f"/api/v1/claims/{claim['id']}/documents",
                           files={"file": ("vehicle.jpg", image_bytes.getvalue(), "image/jpeg")},
                           data={"document_type": "photo"})
    assert uploaded.status_code == 201
    document_id = uploaded.json()["documents"][0]["id"]
    monkeypatch.setattr(document_routes, "analyze_experimental_damage_image", lambda _: {
        "model_name": "best.pt", "model_task": "detect", "model_classes": [
            "be_den", "mat_bo_phan", "mop_lom", "rach", "thung", "tray_son", "vo_kinh",
        ],
        "vehicle_detection_available": False, "damage_model_available": True,
        "vehicle_detections": [], "detection_count": 1,
        "image_size": {"width": 24, "height": 24},
        "damage_detections": [{"class_id": 2, "class_name": "mop_lom", "damage_type": "mop_lom",
                                "confidence": 0.61, "bbox_xyxy": [2, 3, 12, 15]}],
        "warning": "Modèle expérimental; le score n'est pas une probabilité.",
        "note": "Modèle expérimental; le score n'est pas une probabilité.",
    })
    result = client.post(f"/api/v1/documents/{document_id}/analyze-image")
    assert result.status_code == 201
    assert result.json()["analysis_type"] == "experimental_damage_detection"
    assert result.json()["results"]["damage_detections"][0]["class_name"] == "mop_lom"
    assert result.json()["results"]["damage_detections"][0]["bbox_xyxy"] == [2, 3, 12, 15]
    assert result.json()["results"]["detection_count"] == 1
    assert "expérimental" in result.json()["results"]["warning"]
    persisted = client.get(f"/api/v1/documents/{document_id}/image-analyses")
    assert persisted.status_code == 200 and persisted.json()[0]["id"] == result.json()["id"]
    assert persisted.json()[0]["results"]["image_size"] == {"width": 24, "height": 24}


def test_vision_reviews_are_individual_persistent_and_keep_original_predictions(client: TestClient, monkeypatch):
    from io import BytesIO
    from PIL import Image
    from app.api.routes import documents as document_routes

    claim = create_claim(client)
    image_bytes = BytesIO()
    Image.new("RGB", (24, 24), color="white").save(image_bytes, format="JPEG")
    uploaded = client.post(f"/api/v1/claims/{claim['id']}/documents",
                           files={"file": ("review.jpg", image_bytes.getvalue(), "image/jpeg")},
                           data={"document_type": "photo"})
    document_id = uploaded.json()["documents"][0]["id"]
    source_detections = [
        {"class_id": 2, "class_name": "mop_lom", "damage_type": "mop_lom", "confidence": 0.61, "bbox_xyxy": [2, 3, 12, 15]},
        {"class_id": 4, "class_name": "rach", "damage_type": "rach", "confidence": 0.73, "bbox_xyxy": [1, 2, 9, 11]},
        {"class_id": 5, "class_name": "thung", "damage_type": "thung", "confidence": 0.52, "bbox_xyxy": [4, 5, 14, 17]},
    ]
    monkeypatch.setattr(document_routes, "analyze_experimental_damage_image", lambda _: {
        "model_name": "best.pt", "model_task": "detect", "model_classes": [],
        "vehicle_detection_available": False, "damage_model_available": True,
        "vehicle_detections": [], "detection_count": 3, "image_size": {"width": 24, "height": 24},
        "damage_detections": source_detections, "warning": "Experimental", "note": "Experimental",
    })
    analysis = client.post(f"/api/v1/documents/{document_id}/analyze-image").json()
    analysis_id = analysis["id"]
    base = f"/api/v1/documents/{document_id}/image-analyses/{analysis_id}/detections"

    confirmed = client.post(f"{base}/0/review", json={"decision": "confirmed"})
    assert confirmed.status_code == 200
    assert confirmed.json()["review"]["decision"] == "confirmed"
    assert client.post(f"{base}/0/review", json={"decision": "confirmed"}).status_code == 200
    corrected = client.post(f"{base}/1/review", json={
        "decision": "corrected", "corrected_category": "Fissure observée",
        "observation": "Observation gestionnaire", "justification": "La classe proposée ne correspond pas à la photo.",
    })
    assert corrected.status_code == 200
    assert corrected.json()["original_detection"] == source_detections[1]
    assert client.post(f"{base}/2/review", json={"decision": "rejected"}).status_code == 422
    rejected = client.post(f"{base}/2/review", json={"decision": "rejected", "justification": "La zone encadrée ne montre pas le dommage indiqué."})
    assert rejected.status_code == 200

    persisted = client.get(f"/api/v1/documents/{document_id}/image-analyses").json()[0]
    assert [item["decision"] for item in persisted["reviews"]] == ["confirmed", "corrected", "rejected"]
    assert persisted["review_summary"] == {"status": "corrected", "total": 3, "pending": 0, "confirmed": 1, "corrected": 1, "rejected": 1}
    assert persisted["results"]["damage_detections"] == source_detections
    assert len(persisted["reviews"][0]["history"]) == 2
    assert persisted["reviews"][1]["history"][0]["reviewer_name"] == "Test Gestionnaire"

    outsider = client.post("/api/v1/auth/register", json={
        "full_name": "Autre Gestionnaire", "email": "outsider@example.com", "password": "Strong-other-pass-123",
    }).json()["access_token"]
    denied = client.get(f"/api/v1/documents/{document_id}/image-analyses", headers={"Authorization": f"Bearer {outsider}"})
    assert denied.status_code == 404


def test_claim_agent_report_persists_real_retrieval_evidence(client: TestClient, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "rag_index_path", tmp_path / "rag.sqlite3")
    monkeypatch.setattr(settings, "rag_upload_dir", tmp_path / "rag_uploads")
    monkeypatch.setattr(settings, "insurance_docs_dir", tmp_path / "empty_corpus")
    settings.insurance_docs_dir.mkdir(parents=True)
    claim = create_claim(client)
    response = client.post(f"/api/v1/claims/{claim['id']}/analyze")
    assert response.status_code == 201
    result = response.json()
    assert result["analysis"]["mode"] == "rules_and_hybrid_retrieval"
    assert result["analysis"]["decision"] == "human_review_required"
    assert result["confidence"] is None
    assert result["analysis"]["missing_documents"]
    reports = client.get(f"/api/v1/claims/{claim['id']}/reports")
    assert reports.status_code == 200 and len(reports.json()) == 1
    persisted = reports.json()[0]["analysis"]
    assert persisted["decision"] == "human_review_required"
    assert persisted["description_analysis"]["event_mentions"] == ["collision"]
    assert persisted["findings"]


def test_models_and_postgresql_configuration(client: TestClient):
    expected_tables = {"users", "claims", "vehicles", "documents", "damages", "insurance_policies", "analysis_reports", "image_analyses"}
    assert expected_tables <= set(Base.metadata.tables)
    # Ensure ORM mappings for all requested entities are registered and PostgreSQL URLs parse.
    assert all(model.__table__.name in expected_tables for model in (User, Claim, Vehicle, Document, Damage, InsurancePolicy, AnalysisReport))
    postgres_settings = Settings(database_url="postgresql+psycopg://insurai:test@localhost:5432/insurai")
    from sqlalchemy.engine import make_url
    assert make_url(postgres_settings.database_url).drivername == "postgresql+psycopg"


def test_frontend_origin_is_allowed_by_cors(client: TestClient):
    for origin in ("http://localhost:5173", "http://127.0.0.1:5173"):
        response = client.options("/api/v1/auth/login", headers={
            "Origin": origin,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        })
        assert response.status_code == 200
        assert response.headers["access-control-allow-origin"] == origin
        assert "POST" in response.headers["access-control-allow-methods"]
        assert "content-type" in response.headers["access-control-allow-headers"].lower()
