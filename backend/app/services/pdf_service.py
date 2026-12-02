"""
PDF Text Extraction Service (`backend/app/services/pdf_service.py`)

Why this file exists:
    PDF files store text using drawing instructions rather than plain text. Before we can
    chunk or search a document, we need to open the PDF and extract its readable text
    page by page while remembering which page each paragraph came from.

How it works:
    Uses PyMuPDF (`fitz`) to open the PDF, loop through every page in order, extract
    text, skip blank pages, and reject scanned/image-only PDFs honestly without OCR.
"""

from pathlib import Path
from typing import List

import fitz  # PyMuPDF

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
            # Keep at most one blank line between paragraphs
            if blank_run <= 1 and cleaned_lines:
                cleaned_lines.append("")
        else:
            blank_run = 0
            cleaned_lines.append(line)

    return "\n".join(cleaned_lines).strip()


def extract_text_from_pdf(
    file_path: Path,
    original_filename: str,
    file_size_bytes: int,
) -> PDFExtractionResult:
    """
    Open a PDF with PyMuPDF and extract text page by page with page metadata.

    Input:
        file_path: Path to the saved PDF on disk.
        original_filename: Original name of the uploaded PDF for citations.
        file_size_bytes: Exact byte size of the uploaded PDF.

    Output:
        PDFExtractionResult containing page counts and non-empty `ExtractedPage` objects.
    """
    if not file_path.exists():
        raise PDFExtractionError(f"Uploaded file not found at {file_path}.")

    try:
        doc = fitz.open(str(file_path))
    except Exception as exc:
        raise PDFExtractionError(
            "Unable to open this PDF. The file may be corrupted or not a valid PDF document."
        ) from exc

    try:
        if doc.needs_pass:
            raise PDFExtractionError(
                "This PDF is password-protected. Please upload an unlocked PDF."
            )

        total_pages = len(doc)
        if total_pages == 0:
            raise PDFExtractionError("This PDF has 0 pages and contains no content to process.")

        extracted_pages: List[ExtractedPage] = []

        # Read pages one by one (1-based numbering matches what users see in a PDF viewer)
        for page_number, page in enumerate(doc, start=1):
            raw_text = page.get_text("text") or ""
            cleaned_text = _clean_page_text(raw_text)

            # Skip blank or image-only pages so empty chunks are never created
            if not cleaned_text:
                continue

            extracted_pages.append(
                ExtractedPage(
                    page_number=page_number,
                    text=cleaned_text,
                    filename=original_filename,
                )
            )
    finally:
        doc.close()

    if not extracted_pages:
        raise PDFExtractionError(
            "No selectable text was found in this PDF. It appears to be a scanned or "
            "image-only PDF, which requires OCR (not included in this beginner version)."
        )

    return PDFExtractionResult(
        filename=original_filename,
        file_size_bytes=file_size_bytes,
        total_pages=total_pages,
        non_empty_pages=len(extracted_pages),
        pages=extracted_pages,
    )
