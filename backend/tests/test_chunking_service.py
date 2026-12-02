"""
Unit tests for LangChain RecursiveCharacterTextSplitter chunking and metadata preservation.
"""

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.schemas import ExtractedPage, PDFExtractionResult
from app.services.chunking_service import chunk_extracted_pages


def test_chunk_extracted_pages_preserves_page_numbers_and_metadata():
    page_1_text = ("RAG combines document retrieval with LLM generation. " * 25).strip()
    page_2_text = ("FAISS enables fast similarity search over dense embeddings. " * 20).strip()

    extraction = PDFExtractionResult(
        filename="rag_notes.pdf",
        file_size_bytes=2048,
        total_pages=2,
        non_empty_pages=2,
        pages=[
            ExtractedPage(page_number=1, text=page_1_text, filename="rag_notes.pdf"),
            ExtractedPage(page_number=2, text=page_2_text, filename="rag_notes.pdf"),
        ],
    )

    chunks = chunk_extracted_pages(extraction, chunk_size=300, chunk_overlap=50)

    assert len(chunks) > 2
    assert chunks[0].chunk_id == "chunk_1"
    assert chunks[0].chunk_index == 0
    assert chunks[0].source_filename == "rag_notes.pdf"

    page_1_chunks = [c for c in chunks if c.page_number == 1]
    page_2_chunks = [c for c in chunks if c.page_number == 2]
    assert len(page_1_chunks) >= 2
    assert len(page_2_chunks) >= 2
    assert all(c.chunk_size == len(c.text) for c in chunks)
    assert all(c.chunk_size <= 300 for c in chunks)


def test_chunk_extracted_pages_validates_config():
    extraction = PDFExtractionResult(
        filename="test.pdf",
        file_size_bytes=100,
        total_pages=1,
        non_empty_pages=1,
        pages=[ExtractedPage(page_number=1, text="Hello world", filename="test.pdf")],
    )

    with pytest.raises(ValueError, match="chunk_overlap"):
        chunk_extracted_pages(extraction, chunk_size=200, chunk_overlap=200)
