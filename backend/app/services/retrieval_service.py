"""
Retrieval Service (`backend/app/services/retrieval_service.py`)

Why this file exists:
    This is the "R" (Retrieval) step at query time. When a user asks a question, we must
    find the most relevant pieces of the uploaded PDF before calling Gemini.
"""

from typing import List, Optional

from app.config import settings
from app.schemas import RetrievedChunk
from app.services.embedding_service import embed_query
from app.services.vector_store import VectorStore


def retrieve_relevant_chunks(
    question: str,
    vector_store: VectorStore,
    top_k: Optional[int] = None,
) -> List[RetrievedChunk]:
    """
    Embed a user question and retrieve the `top_k` most similar chunks from the vector store.
    """
    cleaned_question = question.strip()
    if not cleaned_question:
        raise ValueError("Question cannot be empty.")

    effective_top_k = top_k if top_k is not None else settings.top_k
    query_vector = embed_query(cleaned_question)
    matches = vector_store.search(query_vector=query_vector, top_k=effective_top_k)

    return [
        RetrievedChunk(
            chunk_id=chunk.chunk_id,
            source_filename=chunk.source_filename,
            page_number=chunk.page_number,
            similarity_score=score,
            text=chunk.text,
        )
        for chunk, score in matches
    ]
