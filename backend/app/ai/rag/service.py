from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import unicodedata
import urllib.error
import urllib.request
import uuid
from collections import Counter
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from typing import Any

from app.core.config import settings

STOP_WORDS = {"avec", "dans", "pour", "sans", "sur", "une", "des", "les", "par", "est", "sont", "aux", "qui", "que", "du", "de", "la", "le", "et", "au", "un", "en", "ou", "the", "and", "for", "with", "from", "this", "that", "selon", "document", "documents", "quelle", "quelles", "quel", "quels", "contrat", "contrats", "indique", "indiquer", "prevu", "prevoit"}
ALLOWED_PDF_SIZE = 20 * 1024 * 1024


class RAGUnavailable(RuntimeError):
    pass


@contextmanager
def _connect(path: Path):
    db = sqlite3.connect(path)
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def _tokens(text: str) -> list[str]:
    folded = unicodedata.normalize("NFKD", text.casefold())
    plain = "".join(char for char in folded if not unicodedata.combining(char))
    return [_canonical_token(word) for word in re.findall(r"[a-z0-9]{2,}", plain) if word not in STOP_WORDS]


def _canonical_token(word: str) -> str:
    """A deliberately small plural normalizer for French insurance terminology."""
    if len(word) > 5 and word.endswith("ies"):
        return word[:-1]
    if len(word) > 4 and word.endswith("s"):
        return word[:-1]
    return word


_VALIDATION_EQUIVALENTS = {
    # Narrow insurance-language equivalences used only by the answer validator.
    # Retrieval tokens and ranking are deliberately left unchanged.
    "souscrire": "souscrit", "souscrite": "souscrit", "souscrits": "souscrit",
    "souscrites": "souscrit", "souscrivent": "souscrit",
    "mentionner": "mentionner", "mentionne": "mentionner", "mentionnes": "mentionner",
    "mentionnee": "mentionner", "mentionnees": "mentionner",
    "indiquer": "indiquer", "indique": "indiquer", "indiques": "indiquer",
    "indiquee": "indiquer", "indiquees": "indiquer",
    "preciser": "preciser", "precise": "preciser", "precises": "preciser",
    "precisee": "preciser", "precisees": "preciser",
    "exclusion": "exclusion", "exclusions": "exclusion", "exclu": "exclusion",
    "exclue": "exclusion", "exclus": "exclusion", "exclues": "exclusion",
    "noncouvert": "exclusion", "noncouverte": "exclusion", "noncouverts": "exclusion",
    "nongaranti": "exclusion", "nongarantie": "exclusion", "nongaranties": "exclusion",
    "complementaire": "complementaire", "complementaires": "complementaire",
    "optionnel": "complementaire", "optionnelle": "complementaire",
    "optionnels": "complementaire", "optionnelles": "complementaire",
    "facultatif": "complementaire", "facultative": "complementaire",
    "facultatifs": "complementaire", "facultatives": "complementaire",
    "couvre": "couverture", "couvrent": "couverture", "couvrait": "couverture",
    "couvert": "couverture", "couverte": "couverture", "couverts": "couverture",
    "couvertes": "couverture", "couvrir": "couverture",
    "garanti": "couverture", "garantie": "couverture", "garanties": "couverture",
    "garantit": "couverture", "garantissent": "couverture", "garantir": "couverture",
}
_VALIDATION_IGNORED = STOP_WORDS | {
    "cette", "ces", "son", "sa", "ses", "leur", "leurs", "etre", "a", "ont", "ete",
    "fait", "font", "selon", "figurent", "figure", "mentionner", "indiquer", "preciser",
    "stipuler", "prevoir", "constituer", "concerner", "sagit", "comme", "ainsi",
}
_QUERY_BROAD_TERMS = {"couverture", "garantir", "assurance", "vehicule", "automobile"}


def _validation_tokens(text: str) -> list[str]:
    folded = unicodedata.normalize("NFKD", text.casefold())
    plain = "".join(char for char in folded if not unicodedata.combining(char))
    raw = re.findall(r"[a-z0-9]{2,}", plain)
    joined = re.sub(r"\s+", "", plain)
    tokens = []
    for word in raw:
        canonical = _canonical_token(word)
        normalized = _VALIDATION_EQUIVALENTS.get(canonical, canonical)
        if word in _VALIDATION_IGNORED or canonical in _VALIDATION_IGNORED or normalized in _VALIDATION_IGNORED:
            continue
        tokens.append(normalized)
    if any(term in joined for term in ("noncouvert", "nongaranti")):
        tokens.append("exclusion")
    return tokens


def _has_negative_meaning(text: str) -> bool:
    # A contractual exclusion expresses negative coverage even when it is written
    # without a grammatical "ne ... pas" construction.
    tokens = _validation_tokens(text)
    terms = set(tokens)
    explicit_negation = terms & {"non", "ne", "pas", "jamais", "aucun", "aucune", "ni"}
    folded = unicodedata.normalize("NFKD", text.casefold())
    plain = "".join(char for char in folded if not unicodedata.combining(char))
    negates_exclusion = bool(
        re.search(r"\bne\b.{0,35}\bpas\b.{0,25}\b(exclu\w*|exclusion\w*)\b", plain)
        or re.search(r"\bexclusion\w*\b.{0,45}\bne\b.{0,25}\b(appliqu\w*|concern\w*)\b.{0,25}\bpas\b", plain)
    )
    if explicit_negation and negates_exclusion:
        # "n'est pas exclu" / "l'exclusion ne s'applique pas" reverses coverage.
        return False
    return bool(explicit_negation or terms & {"sans", "sauf", "hors"} or "exclusion" in terms)


_FRENCH_NUMBER_WORDS = {
    "zero": 0, "deux": 2, "trois": 3, "quatre": 4, "cinq": 5, "six": 6,
    "sept": 7, "huit": 8, "neuf": 9, "dix": 10, "onze": 11, "douze": 12,
    "treize": 13, "quatorze": 14, "quinze": 15, "seize": 16, "vingt": 20,
    "trente": 30, "quarante": 40, "cinquante": 50, "soixante": 60,
}


def _numeric_facts(text: str) -> set[str]:
    folded = unicodedata.normalize("NFKD", text.casefold())
    plain = "".join(char for char in folded if not unicodedata.combining(char))
    found = {str(float(number.replace(",", "."))).rstrip("0").rstrip(".")
             if "." in number or "," in number else str(int(number))
             for number in re.findall(r"\d+(?:[.,]\d+)?", plain)}
    words = re.findall(r"[a-z]+", plain)
    index = 0
    while index < len(words):
        if words[index] not in _FRENCH_NUMBER_WORDS:
            index += 1
            continue
        value = _FRENCH_NUMBER_WORDS[words[index]]
        if value == 4 and index + 1 < len(words) and words[index + 1] == "vingt":
            value = 80
            index += 1
        next_index = index + 1
        if next_index < len(words) and words[next_index] == "et":
            next_index += 1
        if value >= 10 and next_index < len(words) and words[next_index] in _FRENCH_NUMBER_WORDS:
            unit = _FRENCH_NUMBER_WORDS[words[next_index]]
            if 2 <= unit <= 16:
                value += unit
                index = next_index
        found.add(str(value))
        index += 1
    return found


def _claim_is_supported(claim: str, excerpt: str) -> tuple[bool, float]:
    claim_tokens = _validation_tokens(claim)
    if not claim_tokens or len(set(claim_tokens)) < 2:
        return False, 0.0
    numbers = _numeric_facts(claim)
    if numbers and not numbers <= _numeric_facts(excerpt):
        return False, 0.0
    # PDF extraction often inserts line breaks in the middle of a sentence. Join
    # those wraps first, then test each sentence independently for polarity.
    source_spans = [span.strip() for span in re.split(r"(?<=[.!?;])\s+", excerpt.replace("\n", " ")) if span.strip()]
    best_coverage = 0.0
    for span in source_spans:
        if numbers and not numbers <= _numeric_facts(span):
            continue
        source_tokens = _validation_tokens(span)
        if _has_negative_meaning(claim) != _has_negative_meaning(span):
            continue
        claim_terms = set(claim_tokens)
        coverage = len(claim_terms & set(source_tokens)) / len(claim_terms)
        best_coverage = max(best_coverage, coverage)
    # Require substantial token evidence; this is a conservative lexical check,
    # not a semantic probability. A source must still support every number and polarity.
    configured_threshold = max(0.80, min(1.0, float(settings.rag_answer_overlap_threshold)))
    return best_coverage >= configured_threshold, best_coverage


def _claim_is_relevant_to_query(claim: str, query: str, source_names: list[str]) -> bool:
    claim_terms = set(_validation_tokens(claim))
    source_terms = {token for name in source_names for token in _tokens(Path(name).stem)}
    clauses = [part for part in re.split(r"(?i)\b(?:et|mais|ainsi que)\b|[?;]", query) if part.strip()]
    for clause in clauses:
        terms = set(_validation_tokens(clause)) - source_terms - {"page", "non", "ne", "pas", "aucun", "aucune"}
        focus = terms - _QUERY_BROAD_TERMS
        # A clause asking only about a broad concept (e.g. "quelle garantie")
        # can match that concept; otherwise require one of its specific terms.
        if (focus or terms) and (focus or terms) & claim_terms:
            return True
    return False


def _split_answer_claims(answer: str) -> list[tuple[str, set[str]]]:
    claims: list[tuple[str, set[str]]] = []
    for line in answer.splitlines():
        line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip()
        if not line:
            continue
        parts = re.split(r"(?<=[.!?;])\s+", line)
        for part in parts:
            ids = set(re.findall(r"\[(S\d+)\]", part))
            text = re.sub(r"\[S\d+\]", "", part).strip(" \t\r\n-•*.,;:!?—")
            if text:
                claims.append((text, ids))
    return claims


def _ordered_term_coverage(claim_tokens: list[str], source_tokens: list[str]) -> float:
    """Measure whether claim terms occur in the same order in the cited excerpt."""
    if not claim_tokens:
        return 0.0
    matched = 0
    for token in source_tokens:
        if token == claim_tokens[matched]:
            matched += 1
            if matched == len(claim_tokens):
                break
    return matched / len(claim_tokens)


def _index_path() -> Path:
    path = settings.rag_index_path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with _connect(path) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS rag_documents (
            id TEXT PRIMARY KEY, owner_id INTEGER, filename TEXT NOT NULL, source_path TEXT,
            sha256 TEXT NOT NULL, origin TEXT NOT NULL, status TEXT NOT NULL,
            page_count INTEGER NOT NULL DEFAULT 0, chunk_count INTEGER NOT NULL DEFAULT 0,
            extraction_method TEXT NOT NULL DEFAULT 'pdf_text_layer',
            error TEXT, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(owner_id, sha256))""")
        db.execute("""CREATE TABLE IF NOT EXISTS rag_chunks (
            id TEXT PRIMARY KEY, document_id TEXT NOT NULL REFERENCES rag_documents(id) ON DELETE CASCADE,
            page INTEGER NOT NULL, ordinal INTEGER NOT NULL, text TEXT NOT NULL,
            extraction_method TEXT NOT NULL DEFAULT 'pdf_text_layer', tokens TEXT NOT NULL, embedding TEXT NOT NULL,
            UNIQUE(document_id, page, ordinal))""")
        document_columns = {row[1] for row in db.execute("PRAGMA table_info(rag_documents)")}
        if "extraction_method" not in document_columns:
            db.execute("ALTER TABLE rag_documents ADD COLUMN extraction_method TEXT NOT NULL DEFAULT 'pdf_text_layer'")
        chunk_columns = {row[1] for row in db.execute("PRAGMA table_info(rag_chunks)")}
        if "extraction_method" not in chunk_columns:
            db.execute("ALTER TABLE rag_chunks ADD COLUMN extraction_method TEXT NOT NULL DEFAULT 'pdf_text_layer'")
        db.execute("CREATE INDEX IF NOT EXISTS ix_rag_chunks_document ON rag_chunks(document_id)")
    return path


@lru_cache(maxsize=1)
def _embedding_model():
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RAGUnavailable("Embeddings indisponibles: installez sentence-transformers et le modèle multilingue configuré.") from exc
    try:
        return SentenceTransformer(settings.rag_embedding_model, device="cpu", local_files_only=True)
    except Exception as exc:
        raise RAGUnavailable(
            f"Modèle d'embedding absent du cache local ({settings.rag_embedding_model}); "
            "le téléchargement automatique est désactivé."
        ) from exc


def _embed(texts: list[str], *, query: bool = False) -> list[list[float]]:
    model = _embedding_model()
    prefix = "query: " if query else "passage: "
    try:
        vectors = model.encode([prefix + text for text in texts], normalize_embeddings=True,
                              convert_to_numpy=True, show_progress_bar=False)
        return [[float(value) for value in row] for row in vectors]
    except Exception as exc:
        raise RAGUnavailable(f"Calcul des embeddings impossible ({type(exc).__name__}).") from exc


def _split_page(text: str) -> list[str]:
    """Split a single PDF page by paragraphs/sentences, retaining overlap."""
    size = settings.rag_chunk_size
    overlap = min(settings.rag_chunk_overlap, max(0, size - 1))
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    pieces: list[str] = []
    current = ""
    for paragraph in paragraphs:
        sentences = re.split(r"(?<=[.!?;:])\s+", paragraph)
        for sentence in sentences:
            if len(sentence) > size:
                if current:
                    pieces.append(current)
                    current = ""
                start = 0
                while start < len(sentence):
                    end = min(len(sentence), start + size)
                    pieces.append(sentence[start:end].strip())
                    if end == len(sentence):
                        break
                    start = max(start + 1, end - overlap)
                continue
            candidate = f"{current} {sentence}".strip()
            if current and len(candidate) > size:
                pieces.append(current)
                tail = current[-overlap:].strip() if overlap else ""
                combined = f"{tail} {sentence}".strip()
                while len(combined) > size:
                    pieces.append(combined[:size].strip())
                    combined = combined[max(1, size - overlap):].strip()
                current = combined
            else:
                current = candidate
        if current:
            pieces.append(current)
            current = ""
    return [piece for piece in pieces if piece]


def _pdf_pages(content: bytes, filename: str) -> list[dict[str, Any]]:
    try:
        import pymupdf
    except ImportError as exc:
        raise RAGUnavailable("PyMuPDF requis pour lire les documents PDF.") from exc
    try:
        with pymupdf.open(stream=content, filetype="pdf") as pdf:
            pages = []
            reader = None
            for number, page in enumerate(pdf, start=1):
                text = page.get_text("text").strip()
                method = "pdf_text_layer"
                if not text:
                    try:
                        from app.ai.ocr.service import _easyocr_reader
                        import numpy as np
                        if reader is None:
                            reader = _easyocr_reader()
                        pixmap = page.get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False)
                        image = np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(pixmap.height, pixmap.width, pixmap.n)
                        text = "\n".join(str(item[1]).strip() for item in reader.readtext(image, detail=1, paragraph=False)
                                          if len(item) > 1 and str(item[1]).strip())
                        method = "easyocr" if text else "easyocr_no_text"
                    except Exception:
                        method = "ocr_unavailable"
                pages.append({"page": number, "text": text, "method": method})
    except Exception as exc:
        raise ValueError(f"PDF illisible ({type(exc).__name__}).") from exc
    if not pages:
        raise ValueError("Le PDF ne contient aucune page.")
    if not any(item["text"] for item in pages):
        raise ValueError("PDF scanné sans texte extractible; l'OCR EasyOCR n'est pas disponible ou n'a trouvé aucun texte. Vérifiez les poids OCR locaux.")
    return pages


def _store_pdf(*, filename: str, content: bytes, owner_id: int | None, origin: str,
               source_path: str | None = None, upload_path: Path | None = None) -> dict[str, Any]:
    if not content.startswith(b"%PDF-"):
        raise ValueError("Le fichier ne possède pas une signature PDF valide.")
    if len(content) > ALLOWED_PDF_SIZE:
        raise ValueError("PDF trop volumineux (maximum 20 Mo).")
    digest = hashlib.sha256(content).hexdigest()
    path = _index_path()
    with _connect(path) as db:
        db.row_factory = sqlite3.Row
        if owner_id is None:
            existing = db.execute("SELECT * FROM rag_documents WHERE owner_id IS NULL AND sha256=?", (digest,)).fetchone()
        else:
            existing = db.execute("SELECT * FROM rag_documents WHERE sha256=? AND (owner_id=? OR owner_id IS NULL)",
                                  (digest, owner_id)).fetchone()
        if existing:
            document = _public_document(existing)
            document["status"] = "already_indexed"
            return document
        pages = _pdf_pages(content, filename)
        chunks = [(page["page"], ordinal, chunk, page["method"]) for page in pages
                  for ordinal, chunk in enumerate(_split_page(page["text"]), start=1)]
        if not chunks:
            raise ValueError("Aucun passage textuel exploitable n'a été trouvé dans le PDF.")
        vectors = _embed([chunk for _, _, chunk, _ in chunks])
        replace = None
        if owner_id is None and source_path:
            replace = db.execute("SELECT id FROM rag_documents WHERE owner_id IS NULL AND source_path=?", (source_path,)).fetchone()
        document_id = replace["id"] if replace else uuid.uuid4().hex
        extraction_method = "mixed_pdf_text_and_ocr" if {item["method"] for item in pages} >= {"pdf_text_layer", "easyocr"} else (
            "easyocr" if any(item["method"] == "easyocr" for item in pages) else "pdf_text_layer")
        status = "partial" if any(not item["text"] for item in pages) else "indexed"
        try:
            if replace:
                db.execute("DELETE FROM rag_chunks WHERE document_id=?", (document_id,))
                db.execute("UPDATE rag_documents SET filename=?, source_path=?, sha256=?, origin=?, status=?, page_count=?, chunk_count=?, extraction_method=?, error=NULL WHERE id=?",
                           (filename, source_path, digest, origin, status, len(pages), len(chunks), extraction_method, document_id))
            else:
                db.execute("INSERT INTO rag_documents(id, owner_id, filename, source_path, sha256, origin, status, page_count, chunk_count, extraction_method) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                           (document_id, owner_id, filename, source_path, digest, origin, status, len(pages), len(chunks), extraction_method))
            for (page, ordinal, text, method), vector in zip(chunks, vectors, strict=True):
                db.execute("INSERT INTO rag_chunks(id, document_id, page, ordinal, text, extraction_method, tokens, embedding) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                           (uuid.uuid4().hex, document_id, page, ordinal, text, method,
                            json.dumps(_tokens(text), ensure_ascii=False), json.dumps(vector)))
            db.commit()
        except Exception:
            db.rollback()
            if upload_path:
                upload_path.unlink(missing_ok=True)
            raise
        row = db.execute("SELECT * FROM rag_documents WHERE id=?", (document_id,)).fetchone()
        return _public_document(row)


def ingest_local_documents() -> dict[str, Any]:
    root = settings.insurance_docs_dir.resolve()
    if not root.is_dir():
        return {"indexed": 0, "skipped": 0, "errors": [{"file": str(root), "message": "Dossier absent"}]}
    indexed = skipped = 0
    errors = []
    for source in sorted(root.rglob("*.pdf")):
        try:
            result = _store_pdf(filename=source.name, content=source.read_bytes(), owner_id=None,
                                origin="local_corpus", source_path=str(source.resolve()))
            indexed += result["status"] in {"indexed", "partial"}
            skipped += result["status"] == "already_indexed"
        except Exception as exc:
            errors.append({"file": source.name, "message": str(exc)})
    return {"indexed": indexed, "skipped": skipped, "errors": errors}


def ingest_uploaded_pdf(filename: str, content: bytes, owner_id: int) -> dict[str, Any]:
    safe_filename = Path(filename.replace("\\", "/")).name[:255] or "document.pdf"
    digest = hashlib.sha256(content).hexdigest()
    path = _index_path()
    with _connect(path) as db:
        row = db.execute("SELECT id FROM rag_documents WHERE owner_id=? AND sha256=?", (owner_id, digest)).fetchone()
        if row:
            return {"document_id": row[0], "filename": safe_filename, "status": "already_indexed"}
    upload_root = settings.rag_upload_dir.resolve() / str(owner_id)
    upload_root.mkdir(parents=True, exist_ok=True)
    stored_path = upload_root / f"{uuid.uuid4().hex}.pdf"
    stored_path.write_bytes(content)
    try:
        result = _store_pdf(filename=safe_filename, content=content, owner_id=owner_id,
                            origin="user_upload", source_path=str(stored_path), upload_path=stored_path)
    except Exception:
        stored_path.unlink(missing_ok=True)
        raise
    if result["status"] == "already_indexed":
        stored_path.unlink(missing_ok=True)
    return result


def _public_document(row: sqlite3.Row) -> dict[str, Any]:
    return {"document_id": row["id"], "filename": row["filename"], "origin": row["origin"],
            "status": row["status"], "page_count": row["page_count"], "chunk_count": row["chunk_count"],
            "extraction_method": row["extraction_method"],
            "created_at": row["created_at"]}


def list_documents(owner_id: int) -> list[dict[str, Any]]:
    path = _index_path()
    with _connect(path) as db:
        db.row_factory = sqlite3.Row
        rows = db.execute("SELECT * FROM rag_documents WHERE owner_id IS NULL OR owner_id=? ORDER BY filename COLLATE NOCASE", (owner_id,)).fetchall()
        return [_public_document(row) for row in rows]


def delete_document(document_id: str, owner_id: int) -> bool:
    path = _index_path()
    with _connect(path) as db:
        db.execute("PRAGMA foreign_keys=ON")
        db.row_factory = sqlite3.Row
        row = db.execute("SELECT * FROM rag_documents WHERE id=?", (document_id,)).fetchone()
        if row is None:
            return False
        if row["owner_id"] is None:
            raise PermissionError("Les documents locaux partagés ne peuvent pas être supprimés depuis l'interface.")
        if row["owner_id"] != owner_id:
            return False
        source = Path(row["source_path"]) if row["source_path"] else None
        db.execute("DELETE FROM rag_chunks WHERE document_id=?", (document_id,))
        db.execute("DELETE FROM rag_documents WHERE id=?", (document_id,))
        db.commit()
    if source:
        upload_root = settings.rag_upload_dir.resolve()
        resolved = source.resolve()
        if upload_root in resolved.parents:
            resolved.unlink(missing_ok=True)
    return True


def index_health() -> dict[str, Any]:
    path = _index_path()
    with _connect(path) as db:
        documents, chunks = db.execute("SELECT COUNT(*), (SELECT COUNT(*) FROM rag_chunks) FROM rag_documents").fetchone()
        dimensions = sorted({len(json.loads(row[0])) for row in db.execute(
            "SELECT DISTINCT embedding FROM rag_chunks")})
    return {"status": "documents_indexed" if documents else "empty", "documents": documents, "chunks": chunks,
            "embedding_model": settings.rag_embedding_model, "llm_provider": settings.rag_llm_provider,
            "embedding_runtime": "sentence-transformers (local_files_only)",
            "embedding_dimensions": dimensions, "embedding_model_identity_verified": False,
            "llm_model": settings.rag_llm_model, "llm_url": settings.rag_llm_base_url}


def _requested_page(query: str) -> int | None:
    """Return a page only for an explicit page reference, not article/clause numbers."""
    match = re.search(r"(?i)(?<!\w)(?:page|p\.)\s*(?:n[°o]\s*)?(\d{1,3})(?!\d)", query)
    return int(match.group(1)) if match else None


def _is_comparison_query(query: str) -> bool:
    folded = unicodedata.normalize("NFKD", query.casefold())
    folded = "".join(char for char in folded if not unicodedata.combining(char))
    return bool(re.search(r"\bcompar\w*\b|\bversus\b|\bvs\.?\b", folded))


def _requested_source(rows: list[sqlite3.Row], query: str) -> str | None:
    """Resolve a unique filename alias; never scope a comparison to one contract."""
    if _is_comparison_query(query):
        return None
    matches = _matched_sources(rows, query)
    if not matches or (len(matches) > 1 and matches[0][:2] == matches[1][:2]):
        return None
    return matches[0][2]


def _matched_sources(rows: list[sqlite3.Row], query: str) -> list[str]:
    query_terms = set(_tokens(query))
    filenames = {row["filename"] for row in rows}
    aliases: dict[str, set[str]] = {}
    common = {"cg", "condition", "conditions", "generale", "general", "assurance", "contrat", "auto"}
    for filename in filenames:
        stem = Path(filename).stem
        stem = re.split(r"[_ -]+(?:version|v\d|20\d{2})", stem, maxsplit=1, flags=re.IGNORECASE)[0]
        aliases[filename] = set(_tokens(stem)) - common
    token_frequency = Counter(term for terms in aliases.values() for term in terms)
    matches: list[tuple[float, int, str]] = []
    for filename, terms in aliases.items():
        distinctive = {term for term in terms if token_frequency[term] == 1}
        matched = distinctive & query_terms
        if distinctive and matched:
            coverage = len(matched) / len(distinctive)
            if coverage >= 0.8:
                matches.append((coverage, len(matched), filename))
    if not matches:
        return []
    matches.sort(key=lambda item: (-item[0], -item[1], item[2]))
    return matches


def _query_variants(query: str) -> list[str]:
    """Small, domain-specific multi-query expansion; each variant is ranked independently."""
    tokens = set(_tokens(query))
    folded = unicodedata.normalize("NFKD", query.casefold())
    folded = "".join(char for char in folded if not unicodedata.combining(char))
    variants = [query]
    exclusion_scope = _requested_exclusion_scope(query)
    if (tokens & {"exclusion", "exclu", "exclue", "exclus"} or
            any(term.startswith("couvert") for term in tokens) or
            ("risque" in tokens and "garantie" in tokens)):
        if exclusion_scope == "specific":
            variants.extend(("exclusions spécifiques à la garantie", "exclusions prévues pour cette garantie"))
        else:
            variants.extend(("exclusions générales", "cas non couverts", "risques exclus",
                             "situations non garanties", "section VI les exclusions générales"))
    if "complementaire" in tokens or "complementaires" in tokens:
        variants.extend(("garanties complémentaires proposées", "indemnité complémentaire perte financière",
                         "perte d'exploitation rachat de vétusté rachat de franchise marchandises transportées"))
    if "sinistre" in tokens and re.search(r"declar|aviser|obligation", folded):
        if "catastrophique" not in tokens and "catastrophique" not in folded:
            variants.extend(("obligations de l'assuré en cas de sinistre", "délai de déclaration du sinistre",
                             "déclarer le sinistre dès connaissance au plus tard dans les cinq jours",
                             "déclaration du sinistre sous peine de déchéance"))
    if tokens & {"limite", "franchise", "plafond"}:
        variants.extend(("limites de garantie et franchises", "montant fixé aux Conditions Particulières pour chaque garantie"))
    if {"condition", "generale", "particuliere"} <= tokens or ("generale" in tokens and "particuliere" in tokens):
        variants.append("Conditions Générales définissent nature garanties conditions limites exclusions; Conditions Particulières adaptent contrat au cas personnel")
    unique: list[str] = []
    seen: set[tuple[str, ...]] = set()
    for variant in variants:
        signature = tuple(_tokens(variant))
        if signature and signature not in seen:
            seen.add(signature)
            unique.append(variant)
    return unique


def _folded_text(text: str) -> str:
    folded = unicodedata.normalize("NFKD", text.casefold())
    return "".join(char for char in folded if not unicodedata.combining(char))


def _requested_exclusion_scope(query: str) -> str | None:
    folded = _folded_text(query)
    if re.search(r"\b(?:exclusion\w*\s+generale\w*|generale\w*\s+exclusion\w*|pour l'ensemble des garanties|toutes les garanties)\b", folded):
        return "general"
    if re.search(r"\b(?:exclusion\w*\s+(?:specifique\w*|particuliere\w*)|(?:specifique\w*|particuliere\w*)\s+exclusion\w*|exclusion\w*.{0,40}\bgarantie\b)", folded):
        return "specific"
    return None


def _requested_subject_terms(query: str) -> set[str]:
    """Extract a named guarantee after 'garantie' when the question supplies one."""
    folded = _folded_text(query)
    match = re.search(r"\bgaranties?\s+(.+?)(?=\s+\b(?:dans|du contrat|du document|selon|pour)\b|[?;]|$)", folded)
    if not match:
        return set()
    ignored = {"garantie", "garanties", "contrat", "conditions", "generales", "generale", "particulieres",
               "assurance", "assurauto", "plus", "exclusion", "exclusions", "specifique", "specifiques",
               "sont", "applicables", "appliquent", "quelle", "quelles", "prevues", "prevue", "couvre",
               "et", "de", "du", "des", "la", "le", "les", "un", "une", "au", "aux"}
    return set(_validation_tokens(match.group(1))) - ignored


def _passage_matches_query_subject(query: str, passage: str) -> bool:
    subject = _requested_subject_terms(query)
    return not subject or subject <= set(_validation_tokens(passage))


def _page_exclusion_scope(text: str) -> str | None:
    """Classify contract passages from their printed headings and wording."""
    folded = _folded_text(text)
    if re.search(r"(?m)^\s*(?:[ivxlc]+\s*\.?\s*)?(?:les\s+)?exclusions\s+generales\s*[:.\-–—]?\s*$", folded):
        return "general"
    if (re.search(r"\boutre les exclusions prevues au paragraphe[\s\S]{0,300}exclusions suivantes\b", folded)
            or re.search(r"(?m)^\s*exclusions? specifiques\b", folded)):
        return "specific"
    return None


def _chunk_exclusion_scopes(rows: list[sqlite3.Row]) -> dict[str, str | None]:
    """Carry an exclusion heading only across its own section, not the whole page."""
    scopes: dict[str, str | None] = {}
    active: dict[tuple[str, int], str | None] = {}
    for row in rows:
        key = (row["document_id"], row["page"])
        text = row["text"]
        explicit = _page_exclusion_scope(text)
        lines = [line.strip(" \t\r\n■•·-") for line in text.splitlines() if line.strip()]
        section_header = any(
            re.fullmatch(r"(?:protection|garantie|limites de garantie|conditions particuli[eè]res)(?:[\s\w'’\-]+)?", _folded_text(line))
            for line in lines
        )
        if section_header and explicit is None:
            active[key] = None
        if explicit:
            active[key] = explicit
        scopes[row["id"]] = explicit or active.get(key)
    return scopes


def _is_table_of_contents(text: str) -> bool:
    opening = text[:260].casefold()
    page_refs = len(re.findall(r"(?m)^\s*\d{1,3}\s*$", text))
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    toc_header = bool(re.search(r"\b(?:sommaire|table des mati[eè]res)\b", opening))
    return (toc_header and page_refs >= 2) or (page_refs >= 6 and len(lines) >= 15 and page_refs / len(lines) >= 0.16)


def _heading_line(line: str) -> bool:
    line = line.strip(" \t\r\n■•-–—")
    line = re.sub(r"^[IVXLC0-9\s.:()-]+", "", line).strip()
    return 4 <= len(line) <= 100 and any(char.isalpha() for char in line) and line.isupper()


def _chunk_with_context(row: sqlite3.Row, rows_by_key: dict[tuple[str, int, int], sqlite3.Row],
                        query_terms: set[str]) -> tuple[str, str | None]:
    text = row["text"]
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    heading = next((line.strip(" \t■•-–—") for line in reversed(lines[-3:]) if _heading_line(line)), None)
    current_terms = set(_tokens(text))
    previous = rows_by_key.get((row["document_id"], row["page"], row["ordinal"] - 1))
    following = rows_by_key.get((row["document_id"], row["page"], row["ordinal"] + 1))
    if previous and len((set(_tokens(previous["text"])) & query_terms) - current_terms) >= 2:
        text = f"{previous['text'].rstrip()}\n\n{text.lstrip()}"
        current_terms.update(_tokens(previous["text"]))
    last_bullet = max(text.rfind("•"), text.rfind("·"))
    bullet_continues = last_bullet >= 0 and text.rstrip().endswith((",", ":"))
    if following and (heading or bullet_continues or
                      len((set(_tokens(following["text"])) & query_terms) - current_terms) >= 2):
        text = f"{text.rstrip()}\n\n{following['text'].lstrip()}"
    return text, heading


def retrieve(query: str, owner_id: int | None = None, top_k: int = 5) -> dict[str, Any]:
    query = query.strip()
    if len(query) < 3 or len(query) > 1000:
        raise ValueError("La question doit contenir entre 3 et 1 000 caractères.")
    path = _index_path()
    with _connect(path) as db:
        db.row_factory = sqlite3.Row
        if owner_id is None:
            rows = db.execute("SELECT c.*, d.filename FROM rag_chunks c JOIN rag_documents d ON d.id=c.document_id ORDER BY d.filename, c.page, c.ordinal").fetchall()
        else:
            rows = db.execute("SELECT c.*, d.filename FROM rag_chunks c JOIN rag_documents d ON d.id=c.document_id WHERE d.owner_id IS NULL OR d.owner_id=? ORDER BY d.filename, c.page, c.ordinal", (owner_id,)).fetchall()
    if not rows:
        return {"status": "no_documents", "method": "BM25 + embeddings (RRF)", "results": [], "message": "Aucun document textuel indexé."}
    requested_source = _requested_source(rows, query)
    comparison_sources = [item[2] for item in _matched_sources(rows, query)] if _is_comparison_query(query) else []
    if requested_source:
        rows = [row for row in rows if row["filename"] == requested_source]
    elif comparison_sources:
        rows = [row for row in rows if row["filename"] in comparison_sources]
    requested_page = _requested_page(query)
    if requested_page is not None:
        rows = [row for row in rows if row["page"] == requested_page]
    if not rows:
        return {"status": "not_found", "method": "contraintes de document/page", "results": [],
                "source_filter": requested_source, "comparison_sources": comparison_sources,
                "page_filter": requested_page,
                "message": "Aucun passage indexé ne correspond au document et à la page explicitement demandés."}
    variants = _query_variants(query)
    query_vectors = _embed(variants, query=True)
    if not query_vectors or any(not vector or any(not math.isfinite(value) for value in vector) for vector in query_vectors):
        raise RAGUnavailable("Le modèle d'embedding a renvoyé un vecteur vide ou invalide.")
    stored_dimensions = {len(json.loads(row["embedding"])) for row in rows}
    query_dimensions = {len(vector) for vector in query_vectors}
    if len(query_dimensions) != 1 or stored_dimensions != query_dimensions:
        raise RAGUnavailable(
            "Dimension d'embedding incompatible avec l'index existant "
            f"(requêtes={sorted(query_dimensions)}, index={sorted(stored_dimensions)}). "
            "Une migration non destructive des embeddings est nécessaire avant de changer de modèle."
        )
    chunk_scopes = _chunk_exclusion_scopes(rows)
    requested_exclusion_scope = _requested_exclusion_scope(query)
    query_terms = [Counter(_tokens(variant)) for variant in variants]
    query_tokens = [_tokens(variant) for variant in variants]
    row_tokens = {row["id"]: [_canonical_token(token) for token in json.loads(row["tokens"])] for row in rows}
    dfs = Counter(term for row in rows for term in set(row_tokens[row["id"]]))
    average_length = sum(len(row_tokens[row["id"]]) for row in rows) / len(rows) or 1
    scored = []
    for row in rows:
        terms = row_tokens[row["id"]]
        counts = Counter(terms)
        length = len(terms)
        lexical_scores = []
        for qterms, variant_tokens in zip(query_terms, query_tokens, strict=True):
            bm25 = 0.0
            for term in qterms:
                frequency = counts[term]
                if frequency:
                    idf = math.log(1 + (len(rows) - dfs[term] + 0.5) / (dfs[term] + 0.5))
                    bm25 += idf * (frequency * 2.2) / (frequency + 1.2 * (0.25 + 0.75 * length / average_length))
            # Exact adjacent content-word phrases are strong evidence for named clauses.
            for left, right in zip(variant_tokens, variant_tokens[1:]):
                if any(terms[position] == left and terms[position + 1] == right
                       for position in range(max(0, length - 1))):
                    phrase_idf = sum(math.log(1 + (len(rows) - dfs[term] + 0.5) / (dfs[term] + 0.5))
                                         for term in (left, right) if dfs[term])
                    bm25 += phrase_idf
            lexical_scores.append(bm25)
        vector = json.loads(row["embedding"])
        cosines = [sum(a * b for a, b in zip(query_vector, vector, strict=True)) for query_vector in query_vectors]
        scored.append({"row": row, "bm25": max(lexical_scores, default=0.0), "cosine": max(cosines),
                       "exclusion_scope": chunk_scopes.get(row["id"])})
    # Raw BM25 and cosine live on different, corpus-dependent scales. Fuse their
    # independent ranks instead of presenting their weighted sum as confidence.
    lexical_order = sorted(scored, key=lambda item: (-item["bm25"], item["row"]["filename"], item["row"]["page"], item["row"]["ordinal"]))
    vector_order = sorted(scored, key=lambda item: (-item["cosine"], item["row"]["filename"], item["row"]["page"], item["row"]["ordinal"]))
    lexical_ranks = {id(item): rank for rank, item in enumerate(lexical_order, start=1)}
    vector_ranks = {id(item): rank for rank, item in enumerate(vector_order, start=1)}
    vector_informative = max(item["cosine"] for item in scored) - min(item["cosine"] for item in scored) > 1e-6
    for item in scored:
        item["lexical_rank"] = lexical_ranks[id(item)]
        item["vector_rank"] = vector_ranks[id(item)]
        item["rrf"] = (3 / (60 + item["lexical_rank"]) +
                       (1 / (60 + item["vector_rank"]) if vector_informative else 0))
    # Keep a candidate when either retriever found evidence. The threshold is
    # applied only to cosine; a positive BM25 match is never discarded by fusion.
    candidates = [item for item in scored if item["bm25"] > 0 or item["cosine"] >= settings.rag_min_score]
    toc_requested = bool(set(_tokens(query)) & {"sommaire", "table", "matiere"})
    content_candidates = [item for item in candidates if not _is_table_of_contents(item["row"]["text"])]
    if content_candidates and not toc_requested:
        candidates = content_candidates
    def scope_priority(item: dict[str, Any]) -> int:
        if requested_exclusion_scope is None or item["exclusion_scope"] is None:
            return 1
        return 0 if item["exclusion_scope"] == requested_exclusion_scope else 2

    candidates.sort(key=lambda item: (scope_priority(item), -item["rrf"], item["row"]["filename"],
                                      item["row"]["page"], item["row"]["ordinal"]))
    selected = []
    seen_text: set[str] = set()
    rows_by_key = {(row["document_id"], row["page"], row["ordinal"]): row for row in rows}
    all_query_terms = {term for variant in query_terms for term in variant}
    if _is_comparison_query(query) and comparison_sources:
        source_buckets = {source: [item for item in candidates if item["row"]["filename"] == source]
                          for source in comparison_sources}
        ordered_candidates = []
        while any(source_buckets.values()):
            for source in comparison_sources:
                if source_buckets[source]:
                    ordered_candidates.append(source_buckets[source].pop(0))
    else:
        ordered_candidates = candidates
    for item in ordered_candidates:
        excerpt, section = _chunk_with_context(item["row"], rows_by_key, all_query_terms)
        normalized = " ".join(_tokens(excerpt))
        if normalized in seen_text:
            continue
        seen_text.add(normalized)
        selected.append({**item, "excerpt": excerpt, "section": section})
        if len(selected) >= max(1, min(top_k, 8)):
            break
    results = []
    for index, item in enumerate(selected, start=1):
        row = item["row"]
        results.append({"citation": f"S{index}", "source": row["filename"], "page": row["page"],
                        "extraction_method": row["extraction_method"], "score": round(item["rrf"], 6),
                        "lexical_rank": item["lexical_rank"], "vector_rank": item["vector_rank"],
                        "passage_type": "section_context" if item["section"] else "contract_text",
                        "section": item["section"], "exclusion_scope": item["exclusion_scope"],
                        "excerpt": item["excerpt"]})
    subject_terms = _requested_subject_terms(query)
    if subject_terms:
        subject_matched = [item for item in results if subject_terms <= set(_validation_tokens(item["excerpt"]))]
        if subject_matched:
            results = subject_matched
            for index, item in enumerate(results, start=1):
                item["citation"] = f"S{index}"
    return {"status": "retrieved" if results else "not_found",
            "method": "fusion des rangs BM25 + embeddings (RRF)" if vector_informative else "BM25 (signal vectoriel constant écarté)",
            "embedding_model": settings.rag_embedding_model, "embedding_dimension": len(query_vectors[0]),
            "vector_signal_active": vector_informative, "score_type": "rank_fusion_not_probability",
            "source_filter": requested_source, "comparison_sources": comparison_sources,
            "page_filter": requested_page,
            "results": results,
            "message": "Passages indexés retrouvés avec page et provenance." if results
                       else "Aucun passage ne dépasse le seuil de pertinence; aucune réponse ne sera générée."}


def generate_grounded_answer(query: str, owner_id: int | None = None, top_k: int = 5) -> dict[str, Any]:
    retrieval = retrieve(query, owner_id, top_k)
    if not retrieval["results"]:
        return {**retrieval, "answer": "Les documents indexés ne contiennent pas de passage suffisamment pertinent pour répondre.",
                "generation": "skipped_no_relevant_context"}
    citations = retrieval["results"]
    grouped_context = []
    for source in dict.fromkeys(item["source"] for item in citations):
        passages = [item for item in citations if item["source"] == source]
        grouped_context.append(f"DOCUMENT : {source}\n" + "\n\n".join(
            f"[{item['citation']} | {item['source']} | page {item['page']}" +
            (f" | portée des exclusions : {item['exclusion_scope']}" if item.get("exclusion_scope") else "") +
            f"]\n{item['excerpt']}" for item in passages))
    context = "\n\n".join(grouped_context)
    system_prompt = (
        "Réponds en français en utilisant uniquement les extraits. Commence directement par les faits, sans introduction. "
        "Donne au plus trois points courts, un fait par ligne, au plus 22 mots par point. "
        "Reprends une clause complète et fidèle au texte; termine chaque point par sa citation exacte [S1] (identifiant présent dans les extraits). "
        "Pour les exclusions, utilise le passage de portée correspondante : générales pour l'ensemble des garanties, ou propres à la garantie demandée. "
        "Pour plusieurs contrats, garde leurs clauses séparées; ne compare que si la question le demande. "
        "N'invente aucun fait, chiffre ou citation et ne conclus jamais sur l'indemnisation. "
        "Si aucune clause ne répond à la question, réponds exactement : Je ne trouve pas la réponse dans les extraits fournis [S1]."
    )
    user_prompt = f"Question: {query}\n\nContexte documentaire vérifié:\n{context}"
    try:
        answer = _generate(system_prompt, user_prompt)
    except RAGUnavailable:
        fallback_result = _try_extractive_fallback(retrieval, query, owner_id)
        if fallback_result:
            fallback_retrieval, fallback = fallback_result
            return {**fallback_retrieval, **fallback, "generation": "extractive_fallback",
                    "citation_validation": "exact_source_match",
                    "notice": "Génération locale indisponible. Les lignes ci-dessus sont des extraits exacts du contrat, pas une reformulation du modèle. Validation humaine requise."}
        raise
    valid = {item["citation"] for item in citations}
    # Validate each factual statement against its own cited passage, allowing a
    # supported statement to survive when another statement is uncertain.
    abstention = re.sub(r"\[S\d+\]", "", answer).strip(" .!?\r\n").casefold()
    if abstention in {
        "je ne trouve pas la réponse dans les extraits fournis",
        "je ne trouve pas la reponse dans les extraits fournis",
    }:
        return {**retrieval, "answer": "Je ne trouve pas la réponse dans les extraits fournis.",
                "generation": settings.rag_llm_provider, "citations": [],
                "citation_validation": "safe_abstention",
                "notice": "Le modèle n'a avancé aucune affirmation factuelle; aucun passage ne permet de répondre."}
    claims = _split_answer_claims(answer)
    repaired_claims: list[str] = []
    uncertain_claims: list[str] = []
    repaired = False
    used_ids: set[str] = set()
    invalid_citation = False
    seen_claims: set[str] = set()
    for claim, claim_refs in claims:
        claim_key = " ".join(_folded_text(re.sub(r"\[S\d+\]", "", claim)).split()).strip(" .!?:;")
        if claim_key in seen_claims:
            continue
        seen_claims.add(claim_key)
        if claim_refs - valid:
            invalid_citation = True
        if len(claim.split()) > 30 or len(repaired_claims) >= 4:
            uncertain_claims.append(claim)
            continue
        if not _claim_is_relevant_to_query(
            claim, query, [name for name in [retrieval.get("source_filter"), *retrieval.get("comparison_sources", [])] if name]
        ):
            uncertain_claims.append(claim)
            continue
        supported: list[tuple[float, dict[str, Any]]] = []
        for citation in citations:
            if not _passage_matches_query_subject(query, citation["excerpt"]):
                continue
            ok, coverage = _claim_is_supported(claim, citation["excerpt"])
            if ok:
                supported.append((coverage, citation))
        if not supported:
            uncertain_claims.append(claim)
            continue
        # Keep the model's citation only if that exact passage supports this claim.
        cited = next((item for item in supported if item[1]["citation"] in claim_refs), None)
        if cited is None:
            cited = max(supported, key=lambda item: item[0])
            repaired = True
        _, best = cited
        used_ids.add(best["citation"])
        repaired_claims.append(f"{claim.rstrip(' .!?;:')} [{best['citation']}].")
    if not repaired_claims:
        fallback_result = _try_extractive_fallback(retrieval, query, owner_id)
        if fallback_result:
            fallback_retrieval, fallback = fallback_result
            return {**fallback_retrieval, **fallback, "generation": "extractive_fallback",
                    "citation_validation": "exact_source_match",
                    "notice": "La réponse générée n'a pas été validée. Les lignes ci-dessus sont des extraits exacts du contrat, pas une réponse générée. Validation humaine requise."}
        unresolved = next((re.sub(r"\[S\d+\]", "", claim).strip(" .!?:;")
                           for claim in uncertain_claims if len(claim.split()) <= 22), None)
        answer = (f"Aucune affirmation confirmée. Éléments non confirmés : {unresolved}."
                  if unresolved else "Je ne trouve pas de réponse suffisamment étayée dans les extraits récupérés. Reformulez la question ou vérifiez les pages citées.")
        generation = "rejected_uncited_or_unsupported_response"
        validation = "no_supported_claims"
    elif not claims:
        answer = "Les extraits récupérés ne permettent pas de confirmer une réponse. Lancez une recherche complémentaire ou reformulez la question."
        generation = "rejected_uncited_or_unsupported_response"
        validation = "no_supported_claims"
    else:
        if uncertain_claims:
            unresolved = next((re.sub(r"\[S\d+\]", "", claim).strip(" .!?:;")
                               for claim in uncertain_claims if len(claim.split()) <= 22), None)
            if unresolved:
                repaired_claims.append(f"À vérifier (non confirmés) : {unresolved}.")
            else:
                repaired_claims.append("À vérifier — les détails non confirmés ne sont pas repris comme des faits.")
        answer = "\n".join(repaired_claims)
        generation = settings.rag_llm_provider
        validation = ("partial_support_with_uncertain_claims" if uncertain_claims else
                      "lexical_overlap_repaired" if repaired or invalid_citation else "model_citations_validated")
    used_citations = [item for item in citations if item["citation"] in used_ids]
    return {**retrieval, "answer": answer, "generation": generation,
            "citations": used_citations if used_ids else [],
            "citation_validation": validation,
            "notice": ("Les éléments marqués « À vérifier » ne sont pas présentés comme des faits. Les citations affichées indiquent le document, la page et l'extrait associé. "
                       "Vérification humaine requise; aucune décision de garantie.")}


def _extractive_fallback(passages: list[dict[str, Any]], query: str) -> dict[str, Any] | None:
    """Return at most two complete clauses copied verbatim from relevant cited passages."""
    requested_scope = _requested_exclusion_scope(query)
    selected: list[tuple[dict[str, Any], str]] = []
    seen: set[str] = set()
    scope_passages = [passage for passage in passages
                      if not requested_scope or passage.get("exclusion_scope") == requested_scope]
    preferred_page = ((scope_passages[0].get("source"), scope_passages[0].get("page"))
                      if requested_scope and scope_passages else None)
    for passage in passages:
        if requested_scope and passage.get("exclusion_scope") != requested_scope:
            continue
        if preferred_page and (passage.get("source"), passage.get("page")) != preferred_page:
            continue
        excerpt = passage.get("excerpt") or ""
        source_normalized = " ".join(excerpt.split())
        # Contract lists use a bullet before each item. Keeping only a complete
        # bullet-delimited item avoids stitching fragments across PDF chunks.
        parts = re.split(r"[•·](?=\s+[A-ZÀ-Þ])", excerpt)
        for raw_clause in parts[1:]:
            clause = " ".join(raw_clause.split()).strip(" \t\r\n•")
            if not clause or len(clause.split()) > 75 or clause[-1] not in ".;:!?":
                continue
            normalized_clause = " ".join(clause.split())
            if normalized_clause not in source_normalized or normalized_clause in seen:
                continue
            seen.add(normalized_clause)
            selected.append((passage, normalized_clause))
            if len(selected) >= 2:
                break
        if len(selected) >= 2:
            break
    if not selected:
        return None
    answer = "\n".join(f"- « {clause} » [{passage['citation']}]" for passage, clause in selected)
    used_ids = {passage["citation"] for passage, _ in selected}
    used_passages = [passage for passage in passages if passage["citation"] in used_ids]
    return {"answer": answer, "citations": used_passages}


def _try_extractive_fallback(retrieval: dict[str, Any], query: str,
                             owner_id: int | None) -> tuple[dict[str, Any], dict[str, Any]] | None:
    passages = retrieval.get("results", [])
    fallback = _extractive_fallback(passages, query)
    if fallback:
        return retrieval, fallback
    scope = _requested_exclusion_scope(query)
    if not scope:
        return None
    first_scoped = next((item for item in passages if item.get("exclusion_scope") == scope), None)
    if not first_scoped:
        return None
    # A page filter brings adjacent indexed chunks into the evidence set when
    # the first top-ranked excerpt ends in the middle of a bullet clause.
    try:
        expanded = retrieve(f"{query} page {first_scoped['page']}", owner_id=owner_id, top_k=8)
    except RAGUnavailable:
        return None
    fallback = _extractive_fallback(expanded.get("results", []), query)
    return (expanded, fallback) if fallback else None


def _generate(system_prompt: str, user_prompt: str) -> str:
    provider = settings.rag_llm_provider.casefold()
    if provider == "ollama":
        endpoint = settings.rag_llm_base_url.rstrip("/") + "/api/chat"
        payload = {"model": settings.rag_llm_model, "stream": False, "messages": [
            {"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
            "options": {"temperature": 0.1, "num_predict": 384}}
        request = urllib.request.Request(endpoint, data=json.dumps(payload).encode(),
                                          headers={"Content-Type": "application/json"}, method="POST")
    elif provider == "openai-compatible":
        endpoint = settings.rag_llm_base_url.rstrip("/") + "/chat/completions"
        payload = {"model": settings.rag_llm_model, "temperature": 0.1, "max_tokens": 384, "messages": [
            {"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]}
        headers = {"Content-Type": "application/json"}
        if settings.rag_llm_api_key:
            headers["Authorization"] = f"Bearer {settings.rag_llm_api_key}"
        request = urllib.request.Request(endpoint, data=json.dumps(payload).encode(), headers=headers, method="POST")
    else:
        raise RAGUnavailable("RAG_LLM_PROVIDER doit être 'ollama' ou 'openai-compatible'.")
    try:
        with urllib.request.urlopen(request, timeout=settings.rag_llm_timeout_seconds) as response:
            data = json.loads(response.read())
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise RAGUnavailable(f"Fournisseur LLM indisponible ({settings.rag_llm_provider}); vérifiez son URL et son état.") from exc
    except (json.JSONDecodeError, KeyError, IndexError, TypeError) as exc:
        raise RAGUnavailable("Réponse invalide du fournisseur LLM.") from exc
    try:
        answer = data["message"]["content"] if provider == "ollama" else data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise RAGUnavailable("Réponse incomplète du fournisseur LLM.") from exc
    answer = str(answer).strip()
    if not answer:
        raise RAGUnavailable("Le fournisseur LLM a renvoyé une réponse vide.")
    return answer


def search_contracts(query: str, top_k: int = 5) -> dict[str, Any]:
    """Compatibility wrapper for the deterministic analysis agent."""
    return retrieve(query, owner_id=None, top_k=top_k)
