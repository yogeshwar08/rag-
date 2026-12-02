"""
Retrieval Service (`backend/app/services/retrieval_service.py`)

Why this file exists:
    This is the "R" (Retrieval) step at query time. When a user asks a question, we must
    find the most relevant pieces of the uploaded PDF before calling Gemini.

How retrieval works:
    1. Take the user's question string.
    2. Convert it into an embedding vector using the exact same Sentence Transformers model
       that embedded the PDF chunks (so question and chunks live in the same vector space).
    3. Search the FAISS index for the `top_k` nearest vectors (default `top_k=4`).
    4. Return the matching chunks along with their source filename, page number, and
       cosine similarity score.
"""

from typing import List, Optional

from app.config import settings
from app.schemas import RetrievedChunk
from app.services.embedding_service import embed_query
from app.services.vector_store import FaissVectorStore


def retrieve_relevant_chunks(
    question: str,
    vector_store: FaissVectorStore,
    top_k: Optional[int] = None,
) -> List[RetrievedChunk]:
    """
    Embed a user question and retrieve the `top_k` most similar chunks from FAISS.

    Input:
        question: Natural-language question entered by the user.
        vector_store: Active `FaissVectorStore` holding the uploaded PDF's vectors.
        top_k: Number of chunks to retrieve (defaults to `settings.top_k`, i.e., 4).

    Output:
        List of `RetrievedChunk` objects ordered from highest similarity score to lowest.
    """
    cleaned_question = question.strip()
    if not cleaned_question:
        raise ValueError("Question cannot be empty.")

    effective_top_k = top_k if top_k is not None else settings.top_k
    query_vector = embed_query(cleaned_question)
    matches = vector_store.search(query_vector=query_vector, top_k=effective_top_k)

    retrieved: List[RetrievedChunk] = []
    for chunk, score in matches:
        retrieved.append(
            RetrievedChunk(
                chunk_id=chunk.chunk_id,
                source_filename=chunk.source_filename,
                page_number=chunk.page_number,
                similarity_score=score,
                text=chunk.text,
            )
        )

    return retrieved
