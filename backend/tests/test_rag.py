import json
from pathlib import Path

import pytest

from app.ai.rag import service
from app.core.config import settings


def make_pdf(text: str) -> bytes:
    import pymupdf

    document = pymupdf.open()
    page = document.new_page()
    if text:
        page.insert_text((72, 72), text)
    content = document.tobytes()
    document.close()
    return content


def fake_embed(texts: list[str], *, query: bool = False) -> list[list[float]]:
    return [[1.0, 0.0] if "franchise" in text.casefold() else [0.0, 1.0] for text in texts]


@pytest.fixture
def isolated_index(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "rag_index_path", tmp_path / "rag.sqlite3")
    monkeypatch.setattr(settings, "rag_upload_dir", tmp_path / "uploads")
    monkeypatch.setattr(settings, "insurance_docs_dir", tmp_path / "source")
    (tmp_path / "source").mkdir()
    monkeypatch.setattr(service, "_embed", fake_embed)
    return tmp_path


@pytest.fixture
def indexed_assurauto_contract(isolated_index, monkeypatch):
    """Index a copy of the checked-in contract into pytest's temporary directory only."""
    monkeypatch.setattr(service, "_embed", lambda texts, query=False: [[1.0, 0.0] for _ in texts])
    source = Path(__file__).resolve().parents[2] / "data" / "raw" / "insurance_documents" / "CG_AssurAuto_Plus_-_Version_11_2025_hCsirdU.pdf"
    assert source.is_file(), "Le contrat de référence doit être présent dans data/raw."
    indexed = service.ingest_uploaded_pdf(source.name, source.read_bytes(), owner_id=7)
    assert indexed["status"] == "indexed"
    return source.name


def test_chunking_keeps_paragraphs_and_overlaps(isolated_index, monkeypatch):
    monkeypatch.setattr(settings, "rag_chunk_size", 70)
    monkeypatch.setattr(settings, "rag_chunk_overlap", 12)
    chunks = service._split_page("Premier paragraphe contient une clause. Deuxième phrase liée.\n\nAutre paragraphe sur la franchise.")
    assert len(chunks) >= 2
    assert all(len(chunk) <= 70 for chunk in chunks)
    assert any("franchise" in chunk for chunk in chunks)


def test_pdf_ingestion_is_persisted_deduplicated_and_cited(isolated_index):
    content = make_pdf("La franchise automobile est de 10 pour cent après un sinistre garanti.")
    first = service.ingest_uploaded_pdf("conditions.pdf", content, owner_id=7)
    second = service.ingest_uploaded_pdf("autre-nom.pdf", content, owner_id=7)
    assert first["status"] == "indexed"
    assert second["status"] == "already_indexed"
    result = service.retrieve("Quelle franchise est prévue ?", owner_id=7)
    assert result["status"] == "retrieved"
    assert result["results"][0]["source"] == "conditions.pdf"
    assert result["results"][0]["page"] == 1
    assert result["results"][0]["citation"] == "S1"
    listed = service.list_documents(7)
    assert len(listed) == 1 and listed[0]["chunk_count"] >= 1
    assert service.delete_document(first["document_id"], 7)
    assert service.list_documents(7) == []


def test_local_reingestion_replaces_changed_source_without_duplicate(isolated_index):
    source = settings.insurance_docs_dir / "policy.pdf"
    source.write_bytes(make_pdf("La franchise automobile est de 10 pour cent."))
    first = service.ingest_local_documents()
    first_doc = service.list_documents(3)[0]
    source.write_bytes(make_pdf("La garantie automobile couvre le bris de glace."))
    second = service.ingest_local_documents()
    second_doc = service.list_documents(3)[0]
    assert first["indexed"] == 1 and second["indexed"] == 1
    assert len(service.list_documents(3)) == 1
    assert first_doc["document_id"] == second_doc["document_id"]
    assert "bris de glace" in service.retrieve("garantie bris de glace", 3)["results"][0]["excerpt"]


def test_scanned_or_invalid_pdf_fails_with_clear_message(isolated_index, monkeypatch):
    from app.ai.ocr import service as ocr_service

    monkeypatch.setattr(ocr_service, "_easyocr_reader",
                        lambda: (_ for _ in ()).throw(ocr_service.OCRUnavailable("poids OCR absents")))
    with pytest.raises(ValueError, match="signature PDF"):
        service.ingest_uploaded_pdf("broken.pdf", b"not a pdf", owner_id=2)
    with pytest.raises(ValueError, match="sans texte extractible"):
        service.ingest_uploaded_pdf("scan.pdf", make_pdf(""), owner_id=2)


def test_grounded_generation_uses_only_retrieved_context(isolated_index, monkeypatch):
    service.ingest_uploaded_pdf("conditions.pdf", make_pdf("La franchise automobile est de 10 pour cent."), owner_id=7)
    seen = {}

    def fake_generate(system, prompt):
        seen["system"] = system
        seen["prompt"] = prompt
        return "Le contrat indique une franchise de 10 pour cent [S1]."

    monkeypatch.setattr(service, "_generate", fake_generate)
    answer = service.generate_grounded_answer("Quelle franchise est prévue ?", owner_id=7)
    assert answer["answer"].endswith("[S1].")
    assert answer["citations"][0]["source"] == "conditions.pdf"
    assert "page 1" in seen["prompt"] and "uniquement les extraits" in seen["system"]


def test_supported_model_sentence_gets_source_page_citation(isolated_index, monkeypatch):
    service.ingest_uploaded_pdf("conditions.pdf", make_pdf("La franchise automobile est de 10 pour cent."), owner_id=7)
    monkeypatch.setattr(service, "_generate", lambda *_: "La franchise automobile est de 10 pour cent.")
    result = service.generate_grounded_answer("Quelle franchise est prévue ?", owner_id=7)
    assert result["generation"] == settings.rag_llm_provider
    assert result["citation_validation"] == "lexical_overlap_repaired"
    assert result["answer"].endswith("[S1].")
    assert result["citations"][0]["page"] == 1


def test_uncited_or_fabricated_citation_is_rejected(isolated_index, monkeypatch):
    service.ingest_uploaded_pdf("conditions.pdf", make_pdf("La franchise automobile est de 10 pour cent."), owner_id=7)
    monkeypatch.setattr(service, "_generate", lambda *_: "Le contrat garantit une réparation pour tous les dommages.")
    result = service.generate_grounded_answer("Quelle franchise est prévue ?", owner_id=7)
    assert result["generation"] == "rejected_uncited_or_unsupported_response"
    assert "non confirmés" in result["answer"]


def test_numeric_claim_not_present_in_contract_is_rejected(isolated_index, monkeypatch):
    service.ingest_uploaded_pdf("conditions.pdf", make_pdf("La franchise automobile est de 10 pour cent."), owner_id=7)
    monkeypatch.setattr(service, "_generate", lambda *_: "La franchise automobile est de 90 pour cent [S1].")
    result = service.generate_grounded_answer("Quelle est la franchise automobile ?", owner_id=7)
    assert result["generation"] == "rejected_uncited_or_unsupported_response"


def test_partial_answer_keeps_supported_claim_and_marks_only_unsupported_claim(isolated_index, monkeypatch):
    service.ingest_uploaded_pdf("conditions.pdf", make_pdf("La franchise automobile est de 10 pour cent."), owner_id=7)
    monkeypatch.setattr(service, "_generate", lambda *_: (
        "La franchise automobile est de 10 pour cent [S1]. La couverture est de 90 pour cent [S1]."))
    result = service.generate_grounded_answer("Quelle est la franchise prévue ?", owner_id=7)
    assert result["generation"] == settings.rag_llm_provider
    assert result["citation_validation"] == "partial_support_with_uncertain_claims"
    assert "franchise automobile" in result["answer"]
    assert "À vérifier" in result["answer"] and "90 pour cent" in result["answer"]
    assert len(result["citations"]) == 1
    assert result["citations"][0]["source"] == "conditions.pdf"
    assert result["citations"][0]["page"] == 1


def test_french_reformulation_and_list_claims_keep_exact_source_citation(isolated_index, monkeypatch):
    source = "Les garanties souscrites sont mentionnées aux Conditions Particulières.\nLes exclusions générales ne couvrent pas les dommages intentionnels."
    service.ingest_uploaded_pdf("axa_conditions.pdf", make_pdf(source), owner_id=7)
    monkeypatch.setattr(service, "_generate", lambda *_: (
        "• Les garanties souscrites figurent aux conditions particulières [S1].\n"
        "• Les dommages intentionnels sont exclus des garanties [S1]."))
    result = service.generate_grounded_answer("Quelles garanties et exclusions sont mentionnées ?", owner_id=7)
    assert result["citation_validation"] == "model_citations_validated"
    assert "figurent aux conditions particulières [S1]" in result["answer"]
    assert "dommages intentionnels sont exclus des garanties [S1]" in result["answer"]
    assert result["citations"][0]["source"] == "axa_conditions.pdf"
    assert result["citations"][0]["page"] == 1
    assert "garanties souscrites" in result["citations"][0]["excerpt"]


def test_rag_answer_caps_supported_claims_and_does_not_return_a_long_list(isolated_index, monkeypatch):
    service.ingest_uploaded_pdf("conditions.pdf", make_pdf("La franchise automobile est de 10 pour cent."), owner_id=7)
    monkeypatch.setattr(service, "_generate", lambda *_: " ".join(
        "La franchise automobile est de 10 pour cent [S1]." for _ in range(7)))
    result = service.generate_grounded_answer("Quelle franchise automobile est prévue ?", owner_id=7)
    assert len(result["answer"].splitlines()) <= 5
    assert result["answer"].count("La franchise automobile") <= 4


@pytest.mark.parametrize("generator_failure", ["incomplete", "unavailable"])
def test_rag_uses_verbatim_extracts_when_generation_fails(isolated_index, monkeypatch, generator_failure):
    source = (
        "VI. LES EXCLUSIONS GENERALES\n"
        "• Les dommages survenus au cours de compétitions sont exclus sauf stipulations contraires.\n"
        "• Les dommages causés intentionnellement par l'assuré."
    )
    service.ingest_uploaded_pdf("conditions.pdf", make_pdf(source), owner_id=7)
    if generator_failure == "unavailable":
        def fail(*_):
            raise service.RAGUnavailable("LLM unavailable")
        monkeypatch.setattr(service, "_generate", fail)
    else:
        monkeypatch.setattr(service, "_generate", lambda *_: "Voici les exclusions générales du contrat.")
    result = service.generate_grounded_answer("Quelles sont les exclusions générales ?", owner_id=7)
    assert result["generation"] == "extractive_fallback"
    assert result["citation_validation"] == "exact_source_match"
    assert "Les dommages survenus au cours de compétitions sont exclus" in result["answer"]
    assert result["citations"]
    assert all(item["page"] == 1 and item["citation"] in result["answer"] for item in result["citations"])


def test_opposite_negation_is_not_supported(isolated_index, monkeypatch):
    service.ingest_uploaded_pdf("conditions.pdf", make_pdf("Le vol est couvert par la garantie souscrite."), owner_id=7)
    monkeypatch.setattr(service, "_generate", lambda *_: "Le vol n'est pas couvert par la garantie [S1].")
    result = service.generate_grounded_answer("Le vol est-il couvert ?", owner_id=7)
    assert result["generation"] == "rejected_uncited_or_unsupported_response"
    assert "Aucune affirmation" in result["answer"]


def test_negated_exclusion_is_not_mistaken_for_an_applicable_exclusion(isolated_index, monkeypatch):
    service.ingest_uploaded_pdf("conditions.pdf", make_pdf("Les exclusions ne s'appliquent pas aux dommages causés par la grêle."), owner_id=7)
    monkeypatch.setattr(service, "_generate", lambda *_: "Les dommages causés par la grêle sont exclus [S1].")
    result = service.generate_grounded_answer("Quelles exclusions s'appliquent ?", owner_id=7)
    assert result["generation"] == "rejected_uncited_or_unsupported_response"
    assert "grêle sont exclus" in result["answer"]


def test_true_but_off_topic_claim_is_not_accepted_as_an_answer(isolated_index, monkeypatch):
    service.ingest_uploaded_pdf(
        "conditions.pdf",
        make_pdf("La franchise automobile est fixée aux Conditions Particulières. La garantie Défense et Recours ne produit ses effets que devant les juridictions indiquées."),
        owner_id=7,
    )
    monkeypatch.setattr(service, "_generate", lambda *_: "La garantie Défense et Recours est limitée aux juridictions indiquées [S1].")
    result = service.generate_grounded_answer("Quel est le montant de la franchise automobile ?", owner_id=7)
    assert result["generation"] == "rejected_uncited_or_unsupported_response"
    assert "À vérifier" not in result["answer"]
    assert "non confirmés" in result["answer"]


def test_unsupported_french_spelled_number_is_flagged(isolated_index, monkeypatch):
    service.ingest_uploaded_pdf("conditions.pdf", make_pdf("Le délai de déclaration est de cinq jours."), owner_id=7)
    monkeypatch.setattr(service, "_generate", lambda *_: "Le délai de déclaration est de trente jours [S1].")
    result = service.generate_grounded_answer("Quel est le délai ?", owner_id=7)
    assert result["generation"] == "rejected_uncited_or_unsupported_response"


def test_model_abstention_is_preserved_as_no_factual_claim(isolated_index, monkeypatch):
    service.ingest_uploaded_pdf("conditions.pdf", make_pdf("La franchise automobile est de 10 pour cent."), owner_id=7)
    monkeypatch.setattr(service, "_generate", lambda *_: "Je ne trouve pas la réponse dans les extraits fournis [S1].")
    result = service.generate_grounded_answer("Quelle franchise est prévue ?", owner_id=7)
    assert result["citation_validation"] == "safe_abstention"
    assert result["generation"] == settings.rag_llm_provider
    assert result["citations"] == []


REFERENCE_QUESTION = (
    "Selon le document CG_AssurAuto_Plus, où sont mentionnées les garanties souscrites et où sont "
    "précisées les conditions d'application de chaque garantie ainsi que les règles d'indemnisation ?"
)


def test_assurauto_reference_retrieval_rank_and_llm_context(indexed_assurauto_contract, monkeypatch):
    result = service.retrieve(REFERENCE_QUESTION, owner_id=7)
    assert result["source_filter"] == indexed_assurauto_contract
    assert result["results"]
    first = result["results"][0]
    assert first["source"] == indexed_assurauto_contract
    assert first["page"] == 11
    assert "garanties souscrites" in first["excerpt"].casefold()
    assert "conditions particuli" in first["excerpt"].casefold()
    assert "règles d" in first["excerpt"].casefold() and "indemnisation" in first["excerpt"].casefold()
    assert first["lexical_rank"] == 1
    assert "score" in first and first["score"] < 1  # RRF rank score, not a truth probability.

    captured = {}
    def fake_generate(system, prompt):
        captured["system"] = system
        captured["prompt"] = prompt
        return (
            "Les garanties souscrites sont mentionnées aux Conditions Particulières. "
            "Les conditions d'application et les règles d'indemnisation sont précisées dans les Conditions Générales [S1]."
        )

    monkeypatch.setattr(service, "_generate", fake_generate)
    answer = service.generate_grounded_answer(REFERENCE_QUESTION, owner_id=7)
    assert answer["generation"] == settings.rag_llm_provider
    assert answer["citation_validation"] in {"model_citations_validated", "lexical_overlap_repaired"}
    assert "page 11" in captured["prompt"]
    assert indexed_assurauto_contract in captured["prompt"]
    assert "garanties souscrites" in captured["prompt"].casefold()
    assert answer["citations"][0]["page"] == 11


@pytest.mark.parametrize(("query", "expected_page", "expected_text"), [
    ("Quelles sont les principales exclusions générales du contrat CG_AssurAuto_Plus ?", 33, "exclusions generales"),
    ("Quelles exclusions spécifiques s'appliquent à la garantie Protection du Conducteur dans CG_AssurAuto_Plus ?", 15, "exclusions"),
    ("Que prévoit la garantie Indemnité complémentaire dans CG_AssurAuto_Plus ?", 24, "indemnité complémentaire"),
    ("Dans quel délai l'assuré doit-il déclarer un sinistre à l'Assureur dans CG_AssurAuto_Plus ?", 38, "cinq (5) jours"),
    ("Où sont fixés les montants des limites de garantie et des franchises pour chaque garantie souscrite dans CG_AssurAuto_Plus ?", 40, "franchises"),
])
def test_assurauto_contract_topics_retrieve_expected_evidence(
        indexed_assurauto_contract, query, expected_page, expected_text):
    result = service.retrieve(query, owner_id=7)
    assert result["results"]
    assert all(item["source"] == indexed_assurauto_contract for item in result["results"])
    assert any(item["page"] == expected_page and expected_text in item["excerpt"].casefold()
               for item in result["results"])
    if expected_page in {15, 33}:
        expected_scope = "general" if expected_page == 33 else "specific"
        matching = next(item for item in result["results"] if item["page"] == expected_page)
        assert matching["exclusion_scope"] == expected_scope


def test_exclusion_page_scopes_separate_general_from_guarantee_specific_text():
    general = "VI . LES EXCLUSIONS GENERALES\nPour l'ensemble des garanties, le contrat ne couvre pas..."
    specific = ("Garantie Protection du Conducteur\nExclusions\nOutre les exclusions prévues au paragraphe "
                "« Exclusions Générales », sont également applicables les exclusions suivantes")
    assert service._requested_exclusion_scope("Quelles sont les exclusions générales ?") == "general"
    assert service._requested_exclusion_scope("Quelles exclusions spécifiques à la garantie ?") == "specific"
    assert service._page_exclusion_scope(general) == "general"
    assert service._page_exclusion_scope(specific) == "specific"
    assert service._page_exclusion_scope("Exclusions Générales », et sans préjudice des dispositions de l'article 18") is None


def test_exclusion_scope_is_carried_only_within_the_matching_contract_section():
    rows = [
        {"id": "s1", "document_id": "doc", "page": 15,
         "text": "Exclusions\nOutre les exclusions prévues au paragraphe Exclusions Générales, sont également applicables les exclusions suivantes :"},
        {"id": "s2", "document_id": "doc", "page": 15, "text": "• Les conséquences directes ou indirectes d'un état de santé défectueux ;"},
        {"id": "s3", "document_id": "doc", "page": 15, "text": "Protection du Conducteur\nLa garantie est souscrite lorsqu'elle est mentionnée aux Conditions Particulières."},
        {"id": "s4", "document_id": "doc", "page": 15, "text": "Les dommages corporels sont garantis."},
    ]
    assert service._chunk_exclusion_scopes(rows) == {"s1": "specific", "s2": "specific", "s3": None, "s4": None}


def test_named_guarantee_queries_reject_passages_from_other_guarantees():
    query = "Quelles exclusions spécifiques s'appliquent à la garantie Protection du Conducteur dans CG_AssurAuto_Plus ?"
    assert service._requested_subject_terms(query) == {"protection", "conducteur"}
    assert service._passage_matches_query_subject(query, "Protection du Conducteur · exclusions spécifiques du contrat")
    assert not service._passage_matches_query_subject(query, "Garantie Vol · les vols commis par les membres de la famille sont exclus")


def test_embedding_dimension_mismatch_is_reported_without_changing_index(isolated_index):
    service.ingest_uploaded_pdf("conditions.pdf", make_pdf("Conditions générales et garanties souscrites."), owner_id=7)
    before = service.list_documents(7)
    service._embed = lambda texts, query=False: [[1.0, 0.0, 0.0] for _ in texts]
    with pytest.raises(service.RAGUnavailable, match="Dimension d'embedding incompatible"):
        service.retrieve("garanties souscrites", owner_id=7)
    assert service.list_documents(7) == before


def test_index_health_reports_runtime_dimensions_and_unverified_model(isolated_index):
    service.ingest_uploaded_pdf("conditions.pdf", make_pdf("Conditions générales et garanties souscrites."), owner_id=7)
    health = service.index_health()
    assert health["embedding_model"] == settings.rag_embedding_model
    assert health["embedding_runtime"] == "sentence-transformers (local_files_only)"
    assert health["embedding_dimensions"] == [2]
    assert health["embedding_model_identity_verified"] is False


def test_rank_fusion_uses_lexical_and_informative_vector_ranks(isolated_index, monkeypatch):
    def contrasting_embed(texts: list[str], *, query: bool = False) -> list[list[float]]:
        return [[1.0, 0.0] if query or "semantic-only" in text.casefold() else [0.0, 1.0] for text in texts]

    monkeypatch.setattr(service, "_embed", contrasting_embed)
    service.ingest_uploaded_pdf("lexical.pdf", make_pdf("Franchise accident stipulation."), owner_id=7)
    service.ingest_uploaded_pdf("semantic.pdf", make_pdf("Semantic-only passage about amount borne by the insured."), owner_id=7)
    result = service.retrieve("franchise", owner_id=7)
    assert result["vector_signal_active"] is True
    assert result["score_type"] == "rank_fusion_not_probability"
    assert result["results"][0]["excerpt"].startswith("Franchise accident")
    semantic_only = next(item for item in result["results"] if "Semantic-only" in item["excerpt"])
    assert semantic_only["lexical_rank"] > result["results"][0]["lexical_rank"]
    assert semantic_only["vector_rank"] == 1


def test_comparison_context_keeps_contracts_in_separate_groups(isolated_index, monkeypatch):
    service.ingest_uploaded_pdf("assurauto_plus.pdf", make_pdf("La franchise du contrat AssurAuto est prévue."), owner_id=7)
    service.ingest_uploaded_pdf("axa_conditions.pdf", make_pdf("La franchise du contrat AXA est prévue."), owner_id=7)
    captured = {}

    def abstain(system, prompt):
        captured["system"] = system
        captured["prompt"] = prompt
        return "Je ne trouve pas la réponse dans les extraits fournis [S1]."

    monkeypatch.setattr(service, "_generate", abstain)
    query = "Comparez les franchises du contrat AssurAuto Plus et du contrat AXA."
    result = service.generate_grounded_answer(query, owner_id=7)
    assert result["comparison_sources"] == ["assurauto_plus.pdf", "axa_conditions.pdf"]
    assert "DOCUMENT : assurauto_plus.pdf" in captured["prompt"]
    assert "DOCUMENT : axa_conditions.pdf" in captured["prompt"]
    assert "garde leurs clauses séparées" in captured["system"]


def test_no_relevant_context_does_not_call_generator(isolated_index, monkeypatch):
    service.ingest_uploaded_pdf("conditions.pdf", make_pdf("La franchise automobile est de 10 pour cent."), owner_id=7)
    monkeypatch.setattr(service, "_generate", lambda *_: pytest.fail("LLM must not run without relevant context"))
    result = service.generate_grounded_answer("Une question sur les extraterrestres ?", owner_id=7)
    assert result["status"] == "not_found"
    assert result["generation"] == "skipped_no_relevant_context"


def test_openai_compatible_provider_parses_generated_text(monkeypatch):
    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def read(self):
            return json.dumps({"choices": [{"message": {"content": "Réponse vérifiable [S1]."}}]}).encode()

    captured = {}

    def fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["payload"] = json.loads(request.data)
        captured["timeout"] = timeout
        return Response()

    monkeypatch.setattr(settings, "rag_llm_provider", "openai-compatible")
    monkeypatch.setattr(settings, "rag_llm_base_url", "https://llm.example/v1")
    monkeypatch.setattr(settings, "rag_llm_model", "small-model")
    monkeypatch.setattr(settings, "rag_llm_api_key", "")
    monkeypatch.setattr(service.urllib.request, "urlopen", fake_urlopen)
    result = service._generate("Réponds depuis le contexte", "Contexte de test.")
    assert result == "Réponse vérifiable [S1]."
    assert captured["url"] == "https://llm.example/v1/chat/completions"
    assert captured["payload"]["model"] == "small-model"
    assert captured["payload"]["max_tokens"] == 384


def test_ollama_generation_uses_plain_chat_and_a_bounded_output_budget(monkeypatch):
    class Response:
        def __enter__(self): return self
        def __exit__(self, *_): return False
        def read(self): return b'{"message":{"content":"Grounded answer [S1]."}}'

    captured = {}
    def fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["payload"] = json.loads(request.data)
        return Response()

    monkeypatch.setattr(settings, "rag_llm_provider", "ollama")
    monkeypatch.setattr(settings, "rag_llm_base_url", "http://localhost:11434")
    monkeypatch.setattr(settings, "rag_llm_model", "llama3.2")
    monkeypatch.setattr(service.urllib.request, "urlopen", fake_urlopen)
    assert service._generate("system", "context") == "Grounded answer [S1]."
    assert captured["url"] == "http://localhost:11434/api/chat"
    assert captured["payload"]["stream"] is False
    assert captured["payload"]["options"] == {"temperature": 0.1, "num_predict": 384}

