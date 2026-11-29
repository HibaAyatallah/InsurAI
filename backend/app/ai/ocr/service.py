from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

from app.core.config import settings


class OCRUnavailable(RuntimeError):
    pass


def extract_document(path: Path, content_type: str) -> dict[str, Any]:
    if content_type == "application/pdf":
        try:
            import pymupdf
        except ImportError as exc:
            raise OCRUnavailable("PyMuPDF absent; installez les dépendances backend") from exc
        pages = []
        with pymupdf.open(path) as pdf:
            for page_number, page in enumerate(pdf, start=1):
                text = page.get_text("text").strip()
                method = "pdf_text_layer" if text else "no_text_layer"
                if not text:
                    try:
                        reader = _easyocr_reader()
                        import numpy as np
                        pixmap = page.get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False)
                        image = np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(pixmap.height, pixmap.width, pixmap.n)
                        results = reader.readtext(image, detail=1, paragraph=False)
                        text = "\n".join(str(item[1]).strip() for item in results if len(item) > 1 and str(item[1]).strip())
                        method = "easyocr" if text else "easyocr_no_text"
                    except Exception:
                        method = "ocr_unavailable"
                pages.append({"page": page_number, "text": text, "method": method})
        combined = "\n\n".join(f"[Page {item['page']}]\n{item['text']}" for item in pages if item["text"])
        methods = {item["method"] for item in pages}
        method = "mixed_pdf_text_and_ocr" if "easyocr" in methods and "pdf_text_layer" in methods else (
            "easyocr" if "easyocr" in methods else "ocr_unavailable" if "ocr_unavailable" in methods else "pdf_text_layer")
        return {"text": combined, "pages": pages, "method": method,
                "needs_ocr": any(item["method"] in {"ocr_unavailable", "easyocr_no_text", "no_text_layer"} for item in pages)}
    if content_type.startswith("image/"):
        try:
            reader = _easyocr_reader()
        except (ImportError, FileNotFoundError, RuntimeError) as exc:
            raise OCRUnavailable(str(exc)) from exc
        try:
            results = reader.readtext(str(path), detail=1, paragraph=False)
        except Exception as exc:
            raise OCRUnavailable(f"Échec OCR image: {type(exc).__name__}") from exc
        words = [str(item[1]).strip() for item in results if len(item) > 1 and str(item[1]).strip()]
        return {"text": "\n".join(words), "pages": [], "method": "easyocr", "needs_ocr": False,
                "regions": [{"text": item[1], "confidence": float(item[2])} for item in results if len(item) > 2]}
    raise OCRUnavailable("Type de document non pris en charge pour l'extraction")


@lru_cache(maxsize=1)
def _easyocr_reader():
    try:
        import easyocr
    except ImportError as exc:
        raise OCRUnavailable("EasyOCR n'est pas installé") from exc
    model_dir = settings.ocr_model_dir.resolve()
    if not model_dir.is_dir() or not any(model_dir.iterdir()):
        raise OCRUnavailable(f"Poids OCR absents de {model_dir}; installez les poids explicitement avant l'OCR image")
    try:
        return easyocr.Reader(["fr", "en"], gpu=False, model_storage_directory=str(model_dir), download_enabled=False)
    except Exception as exc:
        raise OCRUnavailable(f"Chargement EasyOCR impossible: {type(exc).__name__}") from exc
