from datetime import datetime
from pathlib import Path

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
