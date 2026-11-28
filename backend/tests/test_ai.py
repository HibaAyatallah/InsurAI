from datetime import datetime

from app.ai.nlp.service import analyze_description
from app.ai.rag.service import search_contracts


def test_rule_nlp_flags_conflicting_dates_without_claiming_fault():
    result = analyze_description("Collision déclarée le 2026-02-03 puis le 04/02/2026.", datetime(2026, 2, 5))
    assert result["method"] == "transparent_regex_rules_v1"
    assert result["dates"] == ["2026-02-03", "2026-02-04"]
    assert {item["type"] for item in result["inconsistencies"]} == {"multiple_dates", "declared_date_mismatch"}
    assert "responsabilité" in result["limitations"]


def test_rag_retrieves_real_policy_excerpts_with_page_citations():
    result = search_contracts("garantie automobile accident exclusion", top_k=3)
    assert result["status"] == "retrieved"
    assert result["results"]
    assert all(item["source"].endswith(".pdf") and item["page"] >= 1 and item["excerpt"] for item in result["results"])
