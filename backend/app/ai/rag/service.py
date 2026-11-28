from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any

from app.core.config import settings

STOP_WORDS = {"avec", "dans", "pour", "sans", "sur", "une", "des", "les", "par", "est", "sont", "aux", "qui", "que", "du", "de", "la", "le", "et", "au", "un", "en", "ou", "the", "and", "for", "with", "from", "this", "that"}


class RAGUnavailable(RuntimeError):
    pass


def _tokens(text: str) -> list[str]:
    folded = unicodedata.normalize("NFKD", text.casefold())
    plain = "".join(char for char in folded if not unicodedata.combining(char))
    return [word for word in re.findall(r"[a-z0-9]{2,}", plain) if word not in STOP_WORDS]


def _corpus() -> list[dict[str, Any]]:
    root = settings.insurance_docs_dir.resolve()
    if not root.is_dir():
        return []
    pdfs = sorted(root.rglob("*.pdf"))
    signature = tuple((str(path), path.stat().st_mtime_ns, path.stat().st_size) for path in pdfs)
    return _load_corpus(signature)


@lru_cache(maxsize=2)
def _load_corpus(signature: tuple[tuple[str, int, int], ...]) -> list[dict[str, Any]]:
    if not signature:
        return []
    try:
        import pymupdf
    except ImportError as exc:
        raise RAGUnavailable("PyMuPDF requis pour lire les contrats PDF") from exc
    chunks: list[dict[str, Any]] = []
    for source, _, _ in signature:
        try:
            with pymupdf.open(source) as pdf:
                for page_number, page in enumerate(pdf, start=1):
                    text = page.get_text("text").strip()
                    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
                    buffer = ""
                    for paragraph in paragraphs:
                        if buffer and len(buffer) + len(paragraph) > 1300:
                            chunks.append({"source": Path(source).name, "page": page_number, "text": buffer})
                            buffer = ""
                        if len(paragraph) > 1800:
                            if buffer:
                                chunks.append({"source": Path(source).name, "page": page_number, "text": buffer})
                                buffer = ""
                            for start in range(0, len(paragraph), 1300):
                                chunks.append({"source": Path(source).name, "page": page_number,
                                               "text": paragraph[start:start + 1300]})
                        else:
                            buffer = f"{buffer}\n\n{paragraph}".strip()
                    if buffer:
                        chunks.append({"source": Path(source).name, "page": page_number, "text": buffer})
        except Exception as exc:
            raise RAGUnavailable(f"Impossible de lire {Path(source).name}: {type(exc).__name__}") from exc
    for chunk in chunks:
        chunk["tokens"] = _tokens(chunk["text"])
    return chunks


def search_contracts(query: str, top_k: int = 5) -> dict[str, Any]:
    query_terms = _tokens(query)
    if not query_terms:
        return {"status": "invalid_query", "results": [], "message": "La question ne contient pas de termes recherchables."}
    corpus = _corpus()
    if not corpus:
        return {"status": "no_documents", "results": [], "message": "Aucun contrat PDF indexable dans le répertoire configuré."}
    document_frequency = Counter(term for chunk in corpus for term in set(chunk["tokens"]))
    average_length = sum(len(chunk["tokens"]) for chunk in corpus) / len(corpus) or 1
    scored = []
    for chunk in corpus:
        counts = Counter(chunk["tokens"])
        length = len(chunk["tokens"])
        score = 0.0
        for term in query_terms:
            frequency = counts[term]
            if not frequency:
                continue
            idf = math.log(1 + (len(corpus) - document_frequency[term] + 0.5) / (document_frequency[term] + 0.5))
            score += idf * (frequency * 2.2) / (frequency + 1.2 * (0.25 + 0.75 * length / average_length))
        if score > 0:
            scored.append((score, chunk))
    scored.sort(key=lambda item: (-item[0], item[1]["source"], item[1]["page"]))
    results = [{"source": chunk["source"], "page": chunk["page"], "score": round(score, 5),
                "excerpt": chunk["text"][:1600]} for score, chunk in scored[:max(1, min(top_k, 10))]]
    return {"status": "retrieved" if results else "not_found", "results": results,
            "message": "Extraits retrouvés avec recherche BM25 lexicale; aucune réponse générée sans modèle configuré." if results
                       else "Aucun extrait suffisamment pertinent n'a été trouvé; aucune garantie n'est inférée."}
