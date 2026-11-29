from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

from app.ai.agent.service import analyze_claim
from app.ai.nlp.service import analyze_description
from app.ai.rag.service import search_contracts


def test_rule_nlp_flags_conflicting_dates_without_claiming_fault():
    result = analyze_description("Collision déclarée le 2026-02-03 puis le 04/02/2026.", datetime(2026, 2, 5))
    assert result["method"] == "transparent_regex_rules_v1"
    assert result["dates"] == ["2026-02-03", "2026-02-04"]
    assert {item["type"] for item in result["inconsistencies"]} == {"multiple_dates", "declared_date_mismatch"}
    assert "responsabilité" in result["limitations"]


def test_rule_nlp_extracts_amounts_and_references_without_inventing_values():
    result = analyze_description("Montant estimé : 12 500,50 MAD. Référence SIN-AB1234.")
    assert result["amounts"] == [{"value": 12500.5, "currency": "MAD"}]
    assert result["references"] == ["SIN-AB1234"]


def test_claim_summary_labels_experimental_detections_without_deciding(monkeypatch):
    monkeypatch.setattr("app.ai.agent.service.search_contracts", lambda *args, **kwargs: {
        "status": "not_found", "results": [], "message": "aucun extrait",
    })
    claim = SimpleNamespace(
        reference="SIN-1", title="Collision", insured_name="Amina Test", description="Choc arrière déclaré.",
        accident_date=None, estimated_amount=None, vehicles=[],
    )
    analysis = SimpleNamespace(document_id=7, analysis_type="experimental_damage_detection", model_name="best.pt", results={
        "damage_model_available": True, "detection_count": 1, "vehicle_detections": [],
        "warning": "Modèle expérimental. L'absence de détection ne signifie pas l'absence de dommage.",
        "damage_detections": [{"damage_type": "thung", "class_name": "thung", "confidence": 0.42}],
    })
    document = SimpleNamespace(id=7, filename="photo.jpg", document_type="photo", extracted_text=None)
    result = analyze_claim(claim, [document], [analysis])
    assert result["structured"]["decision"] == "human_review_required"
    assert "Observations expérimentales" in result["summary"]
    assert "pas une expertise" in result["summary"]
    assert "Aucune décision d'indemnisation" in result["summary"]
    vision = result["structured"]["vision_model_results"][0]
    assert "thung" in vision["excerpt"]
    assert "probabilité de dommage réel" in vision["excerpt"]


def test_rag_retrieves_real_policy_excerpts_with_page_citations(tmp_path, monkeypatch):
    from app.ai.rag import service
    from app.core.config import settings

    source_dir = tmp_path / "policies"
    source_dir.mkdir()
    pdf = Path(__file__).resolve().parents[2] / "data" / "raw" / "insurance_documents" / "arrete_1053_06_0.pdf"
    (source_dir / pdf.name).write_bytes(pdf.read_bytes())
    monkeypatch.setattr(settings, "rag_index_path", tmp_path / "rag.sqlite3")
    monkeypatch.setattr(settings, "rag_upload_dir", tmp_path / "uploads")
    monkeypatch.setattr(settings, "insurance_docs_dir", source_dir)
    service.ingest_local_documents()
    result = search_contracts("garantie automobile accident exclusion", top_k=3)
    assert result["status"] == "retrieved"
    assert result["results"]
    assert all(item["source"].endswith(".pdf") and item["page"] >= 1 and item["excerpt"] for item in result["results"])
