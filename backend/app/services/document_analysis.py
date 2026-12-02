"""
Document Analysis Service (`backend/app/services/document_analysis.py`)

Why this file exists:
    Calculates real, verifiable summary statistics from the extracted PDF pages so users
    can inspect document size, page coverage, and text volume before asking questions.
"""

from app.schemas import DocumentAnalysis, PDFExtractionResult
from app.utils.file_utils import format_file_size


def analyze_document(extraction: PDFExtractionResult) -> DocumentAnalysis:
    """
    Compute real document statistics from extracted PDF pages.

    Input:
        extraction: PDFExtractionResult produced by `pdf_service.extract_text_from_pdf`.

    Output:
        DocumentAnalysis containing filename, size, page counts, character count, and word count.
    """
    total_characters = sum(len(page.text) for page in extraction.pages)
    total_words = sum(len(page.text.split()) for page in extraction.pages)

    return DocumentAnalysis(
        filename=extraction.filename,
        file_size_bytes=extraction.file_size_bytes,
        file_size_display=format_file_size(extraction.file_size_bytes),
        total_pages=extraction.total_pages,
        non_empty_pages=extraction.non_empty_pages,
        total_characters=total_characters,
        total_words=total_words,
    )
