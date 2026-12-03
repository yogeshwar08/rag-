"""
Unit tests for PDF validation, pypdf text extraction, and document analysis.
Uses a minimal pure-Python PDF generator so tests require zero native C libraries.
"""

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.services.document_analysis import analyze_document
from app.services.pdf_service import PDFExtractionError, extract_text_from_pdf, extract_text_from_pdf_bytes
from app.utils.file_utils import PDFValidationError, validate_pdf_upload


def build_minimal_pdf_bytes(page_texts: list[str]) -> bytes:
    """Create a valid PDF 1.4 document in memory with one page per entry in `page_texts`."""
    objects: list[bytes] = []

    # 1: Catalog, 2: Pages, 3: Font, then for each page: Page obj + Content stream obj
    num_pages = len(page_texts)
    page_ids = [4 + i * 2 for i in range(num_pages)]

    objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects.append(f"2 0 obj\n<< /Type /Pages /Kids [{kids}] /Count {num_pages} >>\nendobj\n".encode("ascii"))
    objects.append(b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n")

    for i, text in enumerate(page_texts):
        page_id = 4 + i * 2
        content_id = page_id + 1
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream_data = (
            f"BT\n/F1 12 Tf\n72 720 Td\n({escaped}) Tj\nET\n".encode("latin-1")
            if text.strip()
            else b""
        )
        page_obj = (
            f"{page_id} 0 obj\n"
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_id} 0 R >>\n"
            f"endobj\n"
        ).encode("ascii")
        content_obj = (
            f"{content_id} 0 obj\n<< /Length {len(stream_data)} >>\nstream\n".encode("ascii")
            + stream_data
            + b"\nendstream\nendobj\n"
        )
        objects.append(page_obj)
        objects.append(content_obj)

    header = b"%PDF-1.4\n"
    body = bytearray(header)
    offsets = [0]
    for obj in objects:
        offsets.append(len(body))
        body.extend(obj)

    xref_pos = len(body)
    body.extend(f"xref\n0 {len(offsets)}\n".encode("ascii"))
    body.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        body.extend(f"{off:010d} 00000 n \n".encode("ascii"))

    body.extend(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    return bytes(body)


def test_validate_pdf_upload_rejects_invalid_files():
    max_bytes = 4 * 1024 * 1024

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
    pdf_bytes = build_minimal_pdf_bytes(
        [
            "Page one introduces Retrieval-Augmented Generation.",
            "",  # Blank page should be skipped while total_pages stays 3
            "Page three explains cosine vector similarity search.",
        ]
    )
    pdf_path.write_bytes(pdf_bytes)

    result = extract_text_from_pdf(
        file_path=pdf_path,
        original_filename="sample.pdf",
        file_size_bytes=len(pdf_bytes),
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


def test_corrupted_and_no_text_pdfs_raise_clear_errors():
    with pytest.raises(PDFExtractionError, match="corrupted"):
        extract_text_from_pdf_bytes(b"not actually a pdf file", "corrupt.pdf")

    blank_pdf_bytes = build_minimal_pdf_bytes(["", "   "])
    with pytest.raises(PDFExtractionError, match="OCR"):
        extract_text_from_pdf_bytes(blank_pdf_bytes, "scanned.pdf")
