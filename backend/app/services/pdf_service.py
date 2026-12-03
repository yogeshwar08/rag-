"""
PDF Text Extraction Service (`backend/app/services/pdf_service.py`)

Why this file exists:
    PDF files store text using drawing instructions rather than plain text. Before we can
    chunk or search a document, we need to parse the PDF and extract its readable text
    page by page while remembering which page each paragraph came from.

How it works:
    Uses `pypdf` (a lightweight pure-Python PDF parser under 1 MB so it deploys cleanly
    on Vercel Serverless Functions) to read pages in order, clean blank lines, preserve
    1-based page numbers, skip empty pages, and detect scanned/image-only PDFs honestly.
"""

import io
from pathlib import Path
from typing import List, Optional

from pypdf import PdfReader

from app.schemas import ExtractedPage, PDFExtractionResult


class PDFExtractionError(ValueError):
    """Raised when a PDF is corrupted, encrypted, or has no selectable text."""


def _clean_page_text(raw_text: str) -> str:
    """
    Normalize excessive blank lines and trailing spaces while preserving paragraph breaks
    so the chunker can still split cleanly on `\\n\\n`.
    """
    lines = [line.rstrip() for line in raw_text.replace("\r\n", "\n").splitlines()]
    cleaned_lines: List[str] = []
    blank_run = 0

    for line in lines:
        if line.strip() == "":
            blank_run += 1
            if blank_run <= 1 and cleaned_lines:
                cleaned_lines.append("")
        else:
            blank_run = 0
            cleaned_lines.append(line)

    return "\n".join(cleaned_lines).strip()


def extract_text_from_pdf_bytes(
    file_bytes: bytes,
    original_filename: str,
) -> PDFExtractionResult:
    """
    Parse PDF bytes directly in memory with `pypdf` and extract text page by page.

    Input:
        file_bytes: Raw binary content of the uploaded PDF.
        original_filename: Original name of the uploaded PDF for citations.

    Output:
        PDFExtractionResult containing page counts and non-empty `ExtractedPage` objects.
    """
    if not file_bytes:
        raise PDFExtractionError("The uploaded PDF file is empty (0 bytes).")

    try:
        reader = PdfReader(io.BytesIO(file_bytes))
    except Exception as exc:
        raise PDFExtractionError(
            "Unable to open this PDF. The file may be corrupted or not a valid PDF document."
        ) from exc

    if reader.is_encrypted:
        raise PDFExtractionError(
            "This PDF is password-protected. Please upload an unlocked PDF."
        )

    try:
        total_pages = len(reader.pages)
    except Exception as exc:
        raise PDFExtractionError(
            "Unable to read pages from this PDF. The file may be corrupted."
        ) from exc

    if total_pages == 0:
        raise PDFExtractionError("This PDF has 0 pages and contains no content to process.")

    extracted_pages: List[ExtractedPage] = []

    # Read pages one by one (1-based numbering matches what users see in a PDF viewer)
    for page_number, page in enumerate(reader.pages, start=1):
        try:
            raw_text = page.extract_text() or ""
        except Exception as exc:
            raise PDFExtractionError(
                f"Failed while reading page {page_number}. The PDF structure may be corrupted."
            ) from exc

        cleaned_text = _clean_page_text(raw_text)
        if not cleaned_text:
            continue

        extracted_pages.append(
            ExtractedPage(
                page_number=page_number,
                text=cleaned_text,
                filename=original_filename,
            )
        )

    if not extracted_pages:
        raise PDFExtractionError(
            "No selectable text was found in this PDF. It appears to be a scanned or "
            "image-only PDF, which requires OCR (not included in this beginner version)."
        )

    return PDFExtractionResult(
        filename=original_filename,
        file_size_bytes=len(file_bytes),
        total_pages=total_pages,
        non_empty_pages=len(extracted_pages),
        pages=extracted_pages,
    )


def extract_text_from_pdf(
    file_path: Path,
    original_filename: str,
    file_size_bytes: Optional[int] = None,
) -> PDFExtractionResult:
    """Convenience wrapper that reads a PDF file from disk and extracts its pages."""
    if not file_path.exists():
        raise PDFExtractionError(f"Uploaded file not found at {file_path}.")
    pdf_bytes = file_path.read_bytes()
    result = extract_text_from_pdf_bytes(pdf_bytes, original_filename=original_filename)
    if file_size_bytes is not None:
        result.file_size_bytes = file_size_bytes
    return result
