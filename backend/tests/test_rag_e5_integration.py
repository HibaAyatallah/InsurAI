"""Read-only corpus retrieval checks using real local E5 embeddings.

The service runs on a temporary copy of the SQLite index. E5 loading is local-only;
these integration tests never download models or alter the project index/documents.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from app.ai.rag import service
from app.core.config import settings


@pytest.fixture(scope="module")
def real_e5_index(tmp_path_factory):
    root = Path(__file__).resolve().parents[2]
    original = root / "storage" / "rag" / "index.sqlite3"
    if not original.is_file():
        pytest.skip("Index local absent : intégration E5 sur le corpus non disponible.")
    temp_root = tmp_path_factory.mktemp("insurai-e5-index")
    copied_index = temp_root / "index.sqlite3"
    shutil.copy2(original, copied_index)
    previous_path = settings.rag_index_path
    settings.rag_index_path = copied_index
    service._embedding_model.cache_clear()
    try:
        try:
            model = service._embedding_model()
        except service.RAGUnavailable as exc:
            pytest.skip(f"E5 non disponible dans le cache local; aucun téléchargement tenté: {exc}")
        assert settings.rag_embedding_model == "intfloat/multilingual-e5-small"
        assert model.get_embedding_dimension() == 384
        health = service.index_health()
        assert health["documents"] == 3
        assert health["chunks"] == 1227
        assert health["embedding_dimensions"] == [384]
        yield copied_index
    finally:
        settings.rag_index_path = previous_path
        service._embedding_model.cache_clear()


ASSURAUTO = "CG_AssurAuto_Plus_-_Version_11_2025_hCsirdU.pdf"


def _find(results, filename: str, page: int, phrase: str | None = None):
    return next((item for item in results if item["source"] == filename and item["page"] == page
                 and (phrase is None or phrase.casefold() in item["excerpt"].casefold())), None)


def test_real_e5_explicit_page_11_beats_table_of_contents(real_e5_index):
    query = "Selon la page 11 du document CG_AssurAuto_Plus, où sont mentionnées les garanties souscrites ?"
    result = service.retrieve(query, top_k=5)
    assert result["page_filter"] == 11
    assert result["source_filter"] == ASSURAUTO
    assert result["results"][0]["source"] == ASSURAUTO
    assert result["results"][0]["page"] == 11
    assert "garanties souscrites" in result["results"][0]["excerpt"].casefold()
    assert "conditions particuli" in result["results"][0]["excerpt"].casefold()


def test_real_e5_context_supports_reformulated_answer_with_exact_provenance(real_e5_index, monkeypatch):
    query = "Selon la page 11 du document CG_AssurAuto_Plus, où sont mentionnées les garanties souscrites ?"
    captured = {}

    def controlled_generation(system_prompt, user_prompt):
        captured["system"] = system_prompt
        captured["user"] = user_prompt
        return "Les garanties souscrites figurent aux Conditions Particulières [S1]."

    monkeypatch.setattr(service, "_generate", controlled_generation)
    result = service.generate_grounded_answer(query, top_k=5)
    assert result["citation_validation"] == "model_citations_validated"
    assert result["generation"] == settings.rag_llm_provider
    assert "figurent aux Conditions Particulières [S1]" in result["answer"]
    assert len(result["citations"]) == 1
    assert result["citations"][0]["source"] == ASSURAUTO
    assert result["citations"][0]["page"] == 11
    assert result["citations"][0]["excerpt"] in captured["user"]
    assert "Commence directement par les faits" in captured["system"]


def test_real_e5_finds_roles_of_general_and_particular_conditions(real_e5_index):
    result = service.retrieve("Quel est le rôle des conditions générales et des conditions particulières ?", top_k=5)
    passage = _find(result["results"], ASSURAUTO, 7, "Elles définissent la nature des garanties")
    assert passage is not None
    assert "Elles adaptent le contrat à chaque cas personnel" in passage["excerpt"]


def test_real_e5_finds_general_exclusions_not_only_specific_exclusions(real_e5_index):
    result = service.retrieve("Quelles sont les principales exclusions générales du contrat AssurAuto Plus ?", top_k=5)
    passage = _find(result["results"], ASSURAUTO, 33, "EXCLUSIONS GENERALES")
    assert passage is not None
    assert result["results"][0]["page"] == 33
    assert result["results"][0]["exclusion_scope"] == "general"
    assert any("assure pas" in item["excerpt"].casefold() for item in result["results"]
               if item["source"] == ASSURAUTO and item["page"] == 33)


def test_real_e5_specific_guarantee_exclusions_prioritize_the_guarantee_section(real_e5_index):
    query = "Quelles exclusions spécifiques s'appliquent à la garantie Protection du Conducteur dans CG_AssurAuto_Plus ?"
    result = service.retrieve(query, top_k=5)
    assert result["results"]
    assert result["results"][0]["source"] == ASSURAUTO
    assert result["results"][0]["page"] == 15
    assert result["results"][0]["exclusion_scope"] == "specific"


@pytest.mark.parametrize(("query", "expected_page", "scope"), [
    ("Quelles sont les principales exclusions générales du contrat AssurAuto Plus ?", 33, "general"),
    ("Quelles exclusions spécifiques s'appliquent à la garantie Protection du Conducteur dans CG_AssurAuto_Plus ?", 15, "specific"),
])
def test_real_contract_passages_produce_cited_extractive_fallback_on_incomplete_generation(
        real_e5_index, monkeypatch, query, expected_page, scope):
    monkeypatch.setattr(service, "_generate", lambda *_: "Voici quelques éléments du contrat.")
    result = service.generate_grounded_answer(query, top_k=5)
    assert result["generation"] == "extractive_fallback", [
        (item["page"], item["exclusion_scope"], repr(item["excerpt"][:360])) for item in result["results"]
    ]
    assert result["citation_validation"] == "exact_source_match"
    assert result["citations"]
    assert all(item["page"] == expected_page and item["exclusion_scope"] == scope for item in result["citations"]), result["citations"]
    for citation in result["citations"]:
        quoted = next(line for line in result["answer"].splitlines() if f"[{citation['citation']}]" in line)
        assert " ".join(quoted.split()[1:-1]).strip("«»") in " ".join(citation["excerpt"].split())


def test_real_e5_finds_complementary_guarantees_and_clause(real_e5_index):
    result = service.retrieve("Quelles garanties complémentaires sont prévues ?", top_k=5)
    listed = _find(result["results"], ASSURAUTO, 42, "Indemnité complémentaire")
    assert listed is not None
    assert "Perte financière" in listed["excerpt"]
    assert "Rachat de franchise" in listed["excerpt"]


def test_real_e5_finds_claim_reporting_conditions(real_e5_index):
    result = service.retrieve("Quelles sont les conditions de déclaration d'un sinistre ?", top_k=5)
    passage = next((item for item in result["results"] if item["source"] == ASSURAUTO
                    and item["page"] in {38, 39} and "cinq (5) jours" in item["excerpt"]), None)
    assert passage is not None


def test_real_e5_finds_limits_and_franchises(real_e5_index):
    result = service.retrieve("Quelles sont les limites et franchises applicables ?", top_k=5)
    passage = _find(result["results"], ASSURAUTO, 40, "limites de garantie et franchises")
    assert passage is not None
    assert "Conditions" in passage["excerpt"] and "Particulières" in passage["excerpt"]


def test_real_e5_unnamed_contracts_keep_per_passage_provenance(real_e5_index):
    result = service.retrieve("Quelles sont les conditions de déclaration d'un sinistre ?", top_k=5)
    assert result["source_filter"] is None
    assert all(item["source"] and item["page"] > 0 and item["excerpt"] for item in result["results"])
    assert len({item["source"] for item in result["results"]}) >= 2


def test_real_e5_synonyms_find_non_covered_situations(real_e5_index):
    result = service.retrieve("Quelles situations ne sont pas couvertes par le contrat ?", top_k=5)
    passage = _find(result["results"], ASSURAUTO, 33, "EXCLUSIONS GENERALES")
    assert passage is not None


def test_real_e5_explicit_comparison_keeps_both_contracts_separate(real_e5_index):
    query = ("Comparez le délai général de cinq jours pour déclarer un sinistre dans le contrat "
             "AssurAuto Plus avec celui du contrat AXA.")
    result = service.retrieve(query, top_k=5)
    assert result["source_filter"] is None
    assert ASSURAUTO in result["comparison_sources"]
    assert "axa_conditions.pdf" in result["comparison_sources"]
    assert {ASSURAUTO, "axa_conditions.pdf"} <= {item["source"] for item in result["results"]}

