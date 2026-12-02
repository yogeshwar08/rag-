"""
Unit tests for PDF validation, PyMuPDF text extraction, and document analysis.
"""

from pathlib import Path
import sys

import fitz
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.services.document_analysis import analyze_document
from app.services.pdf_service import PDFExtractionError, extract_text_from_pdf
from app.utils.file_utils import PDFValidationError, validate_pdf_upload


def _create_sample_pdf(path: Path, page_texts: list[str]) -> None:
    """Helper to generate a real in-memory/on-disk PDF using PyMuPDF."""
    doc = fitz.open()
    for text in page_texts:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    doc.save(str(path))
    doc.close()


def test_validate_pdf_upload_rejects_invalid_files():
    max_bytes = 25 * 1024 * 1024

    with pytest.raises(PDFValidationError, match="Only '.pdf' files are supported"):
        validate_pdf_upload("notes.txt", b"hello", max_bytes)

    with pytest.raises(PDFValidationError, match="empty"):
        validate_pdf_upload("empty.pdf", b"", max_bytes)

    with pytest.raises(PDFValidationError, match="exceeds"):
        validate_pdf_upload("huge.pdf", b"a" * (max_bytes + 1), max_bytes)

    safe_name = validate_pdf_upload("My Report (2026).pdf", b"%PDF-1.4...", max_bytes)
    assert safe_name.endswith(".pdf")


def test_extract_text_preserves_pages_and_skips_blank_pages(tmp_path: Path):
    pdf_path = tmp_path / "sample.pdf"
    _create_sample_pdf(
        pdf_path,
        [
            "Page one introduces Retrieval-Augmented Generation.",
            "",  # Blank page should be skipped while total_pages stays 3
            "Page three explains FAISS vector similarity search.",
        ],
    )

    result = extract_text_from_pdf(
        file_path=pdf_path,
        original_filename="sample.pdf",
        file_size_bytes=pdf_path.stat().st_size,
    )

    assert result.total_pages == 3
    assert result.non_empty_pages == 2
    assert [p.page_number for p in result.pages] == [1, 3]
    assert result.pages[0].filename == "sample.pdf"
    assert "Retrieval-Augmented Generation" in result.pages[0].text

    analysis = analyze_document(result)
    assert analysis.total_pages == 3
    assert analysis.non_empty_pages == 2
    assert analysis.total_words > 0
    assert analysis.total_characters > 0


def test_corrupted_and_no_text_pdfs_raise_clear_errors(tmp_path: Path):
    corrupt_path = tmp_path / "corrupt.pdf"
    corrupt_path.write_bytes(b"not actually a pdf file")

    with pytest.raises(PDFExtractionError, match="corrupted"):
        extract_text_from_pdf(corrupt_path, "corrupt.pdf", corrupt_path.stat().st_size)

    blank_pdf_path = tmp_path / "scanned.pdf"
    _create_sample_pdf(blank_pdf_path, ["", "   "])

    with pytest.raises(PDFExtractionError, match="OCR"):
        extract_text_from_pdf(blank_pdf_path, "scanned.pdf", blank_pdf_path.stat().st_size)
