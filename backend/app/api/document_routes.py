"""
Document API Routes (`backend/app/api/document_routes.py`)

Why this file exists:
    Exposes HTTP endpoints for uploading a PDF (`POST /documents/upload`) and inspecting
    the current document's analysis, chunks, and FAISS status (`GET /documents/status`).
"""

from fastapi import APIRouter, File, HTTPException, Query, UploadFile, status

from app.schemas import DocumentStatusResponse
from app.services.embedding_service import EmbeddingError
from app.services.pdf_service import PDFExtractionError
from app.services.rag_pipeline import rag_pipeline
from app.services.vector_store import VectorStoreError
from app.utils.file_utils import PDFValidationError


router = APIRouter(prefix="/documents", tags=["Documents"])


@router.post("/upload", response_model=DocumentStatusResponse)
async def upload_document(file: UploadFile = File(...)) -> DocumentStatusResponse:
    """
    Upload a PDF, extract text per page, analyze stats, chunk text, generate embeddings,
    and build a FAISS similarity search index.
    """
    file_bytes = await file.read()
    filename = file.filename or ""

    try:
        return rag_pipeline.process_pdf_upload(filename=filename, file_bytes=file_bytes)
    except (PDFValidationError, PDFExtractionError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except (EmbeddingError, VectorStoreError) as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc


@router.get("/status", response_model=DocumentStatusResponse)
def get_document_status(
    preview_limit: int = Query(default=20, ge=1, le=200),
) -> DocumentStatusResponse:
    """
    Return the current uploaded document's processing status, statistics,
    chunk preview list, and embedding/FAISS metadata.
    """
    return rag_pipeline.get_status(preview_limit=preview_limit)
