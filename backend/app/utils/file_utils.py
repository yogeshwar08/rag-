"""
File Validation and Formatting Utilities (`backend/app/utils/file_utils.py`)

Why this file exists:
    Handles safe filename cleanup, upload size formatting, and basic validation checks
    before a file is saved to disk or opened by PyMuPDF.
"""

from pathlib import Path
import re


class PDFValidationError(ValueError):
    """Raised when an uploaded file fails extension, size, or content checks."""


def format_file_size(size_bytes: int) -> str:
    """Convert raw byte count into a human-readable string (B, KB, or MB)."""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes / (1024 * 1024):.2f} MB"


def sanitize_filename(filename: str) -> str:
    """
    Strip directory paths and unsafe characters from an uploaded filename so it can be
    safely stored inside `backend/data/uploads/`.
    """
    base_name = Path(filename or "document.pdf").name
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", base_name).strip("._")
    if not cleaned:
        cleaned = "document.pdf"
    if not cleaned.lower().endswith(".pdf"):
        cleaned = f"{cleaned}.pdf"
    return cleaned


def validate_pdf_upload(filename: str, file_bytes: bytes, max_size_bytes: int) -> str:
    """
    Validate an uploaded PDF before processing.

    Checks performed:
        1. File has a `.pdf` extension (blocks `.txt`, `.docx`, images, etc.).
        2. File is not empty (0 bytes).
        3. File does not exceed the configured upload limit (default 25 MB).

    Returns:
        A safe, sanitized filename string.
    """
    if not filename:
        raise PDFValidationError("No file was selected. Please choose a PDF file to upload.")

    extension = Path(filename).suffix.lower()
    if extension != ".pdf":
        raise PDFValidationError(
            f"Unsupported file format '{extension or 'unknown'}'. Only '.pdf' files are supported."
        )

    if not file_bytes:
        raise PDFValidationError("The uploaded file is empty (0 bytes). Please upload a valid PDF.")

    if len(file_bytes) > max_size_bytes:
        limit_mb = max_size_bytes / (1024 * 1024)
        actual_mb = len(file_bytes) / (1024 * 1024)
        raise PDFValidationError(
            f"File size ({actual_mb:.2f} MB) exceeds the {limit_mb:.0f} MB upload limit."
        )

    return sanitize_filename(filename)
