"""
Chat / Query API Routes (`backend/app/api/chat_routes.py`)

Why this file exists:
    Exposes the `POST /query` endpoint so the React chat interface can submit a user's
    question (along with the portable `document_session` on Vercel) and receive a
    Gemini answer grounded in the uploaded PDF's matching chunks.
"""

from fastapi import APIRouter, HTTPException, status

from app.schemas import QueryRequest, QueryResponse
from app.services.embedding_service import EmbeddingError
from app.services.gemini_service import GeminiServiceError
from app.services.rag_pipeline import NoDocumentLoadedError, rag_pipeline
from app.services.vector_store import VectorStoreError


router = APIRouter(tags=["Question Answering"])


@router.post("/query", response_model=QueryResponse)
def query_document(payload: QueryRequest) -> QueryResponse:
    """
    Accept a user question, retrieve the top-k matching PDF chunks,
    and ask Gemini to generate a grounded answer with source page citations.
    """
    try:
        return rag_pipeline.ask_question(
            question=payload.question,
            top_k=payload.top_k,
            document_session=payload.document_session,
        )
    except NoDocumentLoadedError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except (ValueError, VectorStoreError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
    except GeminiServiceError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc
    except EmbeddingError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc
