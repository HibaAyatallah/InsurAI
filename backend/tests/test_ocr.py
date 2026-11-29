import pytest

from app.ai.ocr import service


def test_scanned_pdf_reports_missing_local_ocr_without_inventing_text(tmp_path, monkeypatch):
    import pymupdf

    pdf = pymupdf.open()
    pdf.new_page()
    path = tmp_path / "scan.pdf"
    pdf.save(path)
    pdf.close()
    monkeypatch.setattr(service, "_easyocr_reader", lambda: (_ for _ in ()).throw(service.OCRUnavailable("poids OCR absents")))

    result = service.extract_document(path, "application/pdf")
    assert result["text"] == ""
    assert result["needs_ocr"] is True
    assert result["pages"][0]["method"] == "ocr_unavailable"
