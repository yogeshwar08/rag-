"""
Embedding Generation Service (`backend/app/services/embedding_service.py`)

Why this file exists:
    Computers cannot directly compare the meaning of two sentences using raw text alone.
    An embedding model converts each text chunk (and later, each user question) into a
    fixed-length list of numbers (a vector) that captures semantic meaning.

Why pure-Python + Gemini Embeddings are used here:
    Vercel Serverless Functions have a strict 250 MB bundle size limit and free-tier
    memory constraints. Using Google's `gemini-embedding-001` via `google-genai` plus
    pure-Python L2 normalization keeps the entire backend under ~45 MB with zero heavy
    C++ dependencies like PyTorch, NumPy, or FAISS.
"""

import math
from typing import List, Optional, Sequence

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from app.config import settings


class EmbeddingError(RuntimeError):
    """Raised when Gemini embeddings fail due to missing key, quota, or network errors."""


BATCH_SIZE = 50


def normalize_vector(values: Sequence[float]) -> List[float]:
    """L2-normalize a single vector so dot product equals exact Cosine Similarity."""
    norm = math.sqrt(sum(v * v for v in values))
    if norm == 0.0:
        return [0.0 for _ in values]
    return [float(v) / norm for v in values]


def _call_gemini_embeddings(
    texts: List[str],
    task_type: str,
    api_key: Optional[str] = None,
    model_name: Optional[str] = None,
    dimension: Optional[int] = None,
) -> List[List[float]]:
    """Call Google Gemini `embed_content` in batches and return L2-normalized vectors."""
    resolved_key = (api_key if api_key is not None else settings.gemini_api_key).strip()
    if not resolved_key or resolved_key == "your_gemini_api_key_here":
        raise EmbeddingError(
            "GEMINI_API_KEY is not configured. Add your Gemini API key in environment variables "
            "(or `backend/.env`) before uploading a PDF."
        )

    resolved_model = (model_name or settings.embedding_model).strip() or "gemini-embedding-001"
    resolved_dim = dimension or settings.embedding_dimension

    all_vectors: List[List[float]] = []

    try:
        client = genai.Client(api_key=resolved_key)
        for start in range(0, len(texts), BATCH_SIZE):
            batch = texts[start : start + BATCH_SIZE]
            response = client.models.embed_content(
                model=resolved_model,
                contents=batch,
                config=types.EmbedContentConfig(
                    task_type=task_type,
                    output_dimensionality=resolved_dim,
                ),
            )
            embeddings = getattr(response, "embeddings", None) or []
            if len(embeddings) != len(batch):
                raise EmbeddingError(
                    f"Expected {len(batch)} embeddings from Gemini, got {len(embeddings)}."
                )
            for item in embeddings:
                all_vectors.append(normalize_vector(item.values))
    except EmbeddingError:
        raise
    except genai_errors.APIError as exc:
        message = str(exc)
        lowered = message.lower()
        if "api key" in lowered or "401" in lowered or "403" in lowered or "permission" in lowered:
            raise EmbeddingError(
                "Invalid Gemini API key or permission denied while generating embeddings."
            ) from exc
        if "429" in lowered or "quota" in lowered or "resource_exhausted" in lowered:
            raise EmbeddingError(
                "Gemini embedding API rate limit or quota exceeded. Wait a moment and try again."
            ) from exc
        raise EmbeddingError(f"Gemini embedding API error: {message}") from exc
    except Exception as exc:
        raise EmbeddingError(f"Failed to generate embeddings via Gemini API: {exc}") from exc

    return all_vectors


def embed_texts(
    texts: List[str],
    api_key: Optional[str] = None,
    model_name: Optional[str] = None,
) -> List[List[float]]:
    """
    Convert a list of PDF chunk strings into a list of L2-normalized embedding vectors.
    """
    if not texts:
        raise EmbeddingError("Cannot generate embeddings for an empty list of texts.")

    return _call_gemini_embeddings(
        texts=texts,
        task_type="RETRIEVAL_DOCUMENT",
        api_key=api_key,
        model_name=model_name,
    )


def embed_query(
    question: str,
    api_key: Optional[str] = None,
    model_name: Optional[str] = None,
) -> List[float]:
    """
    Convert a single user question into one L2-normalized embedding vector using
    `RETRIEVAL_QUERY` task type for optimal matching against document chunks.
    """
    cleaned = question.strip()
    if not cleaned:
        raise EmbeddingError("Cannot embed an empty question.")

    vectors = _call_gemini_embeddings(
        texts=[cleaned],
        task_type="RETRIEVAL_QUERY",
        api_key=api_key,
        model_name=model_name,
    )
    return vectors[0]
