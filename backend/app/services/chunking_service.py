"""
Text Chunking Service (`backend/app/services/chunking_service.py`)

Why this file exists:
    Full PDF pages (or whole documents) are too long to embed into a single vector and
    would dilute specific facts. Chunking splits each extracted page into smaller,
    focused text passages so FAISS similarity search can pinpoint exact relevant answers.

Why RecursiveCharacterTextSplitter is used:
    LangChain's `RecursiveCharacterTextSplitter` tries to split on natural boundaries
    in priority order: paragraphs (`\\n\\n`), then lines (`\\n`), then sentences (`. `),
    and finally spaces (` `). This avoids cutting words in half whenever possible.

Chunk size & overlap intuition:
    - `chunk_size` (default 800 chars): Maximum target length of each chunk.
      * Too small (e.g. 100 chars): Sentences lose surrounding context and answers feel incomplete.
      * Too large (e.g. 4000 chars): Multiple unrelated topics mix into one embedding vector,
        reducing search accuracy and wasting LLM prompt tokens.
    - `chunk_overlap` (default 120 chars): Number of characters repeated between consecutive
      chunks on the same page so ideas that cross a split boundary are not lost.
"""

from typing import List, Optional

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import settings
from app.schemas import ChunkItem, PDFExtractionResult


DEFAULT_SEPARATORS: List[str] = ["\n\n", "\n", ". ", " ", ""]


def chunk_extracted_pages(
    extraction: PDFExtractionResult,
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None,
    separators: Optional[List[str]] = None,
) -> List[ChunkItem]:
    """
    Split each extracted PDF page into smaller chunks while preserving page metadata.

    Input:
        extraction: PDFExtractionResult containing page-by-page text and filename.
        chunk_size: Maximum characters per chunk (defaults to `settings.chunk_size`).
        chunk_overlap: Overlapping characters between adjacent chunks (`settings.chunk_overlap`).
        separators: Ordered list of split delimiters.

    Output:
        Ordered list of `ChunkItem` objects, each keeping its exact `page_number`
        and `source_filename`.
    """
    effective_size = chunk_size if chunk_size is not None else settings.chunk_size
    effective_overlap = chunk_overlap if chunk_overlap is not None else settings.chunk_overlap
    effective_separators = separators or DEFAULT_SEPARATORS

    if effective_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if effective_overlap < 0 or effective_overlap >= effective_size:
        raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=effective_size,
        chunk_overlap=effective_overlap,
        separators=effective_separators,
        length_function=len,
    )

    chunks: List[ChunkItem] = []
    chunk_index = 0

    # Split page-by-page (never across page boundaries) so every chunk has one exact source page.
    for page in extraction.pages:
        page_chunks = splitter.split_text(page.text)
        for text_piece in page_chunks:
            cleaned_piece = text_piece.strip()
            if not cleaned_piece:
                continue

            chunks.append(
                ChunkItem(
                    chunk_id=f"chunk_{chunk_index + 1}",
                    chunk_index=chunk_index,
                    text=cleaned_piece,
                    page_number=page.page_number,
                    source_filename=page.filename,
                    chunk_size=len(cleaned_piece),
                )
            )
            chunk_index += 1

    return chunks
