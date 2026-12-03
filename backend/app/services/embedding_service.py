"""
Embedding Generation Service (`backend/app/services/embedding_service.py`)

Why this file exists:
    Computers cannot directly compare the meaning of two sentences using raw text alone.
    An embedding model converts each text chunk (and later, each user question) into a
    fixed-length list of numbers (a vector) that captures semantic meaning.

Why Gemini Embeddings are used here:
    Local PyTorch + Sentence Transformers models require ~500-700 MB of RAM, which exceeds
    Render Free tier's 512 MB memory limit. Using Google's `gemini-embedding-001` via the
    `google-genai` SDK keeps the backend memory footprint under ~150 MB while producing
    high-quality semantic vectors for FAISS.

How cosine similarity works:
    We L2-normalize every returned vector with NumPy (`vector / norm`). When vectors have
    unit length (norm = 1.0), their dot product in FAISS `IndexFlatIP` equals exact Cosine
    Similarity (between -1 and +1, where values closer to +1 mean stronger similarity).
"""

from typing import List, Optional

from google import genai
from google.genai import errors as genai_errors
from google.genai import types
import numpy as np

from app.config import settings


class EmbeddingError(RuntimeError):
    """Raised when Gemini embeddings fail due to missing key, quota, or network errors."""


BATCH_SIZE = 50


def _normalize_vectors(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize each row vector so FAISS `IndexFlatIP` computes exact Cosine Similarity."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    normalized = vectors / norms
    return np.ascontiguousarray(normalized, dtype=np.float32)


def _call_gemini_embeddings(
    texts: List[str],
    task_type: str,
    api_key: Optional[str] = None,
    model_name: Optional[str] = None,
    dimension: Optional[int] = None,
) -> np.ndarray:
    """Call Google Gemini `embed_content` in batches and return normalized `float32` vectors."""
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
                all_vectors.append(list(item.values))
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

    matrix = np.asarray(all_vectors, dtype=np.float32)
    return _normalize_vectors(matrix)


def embed_texts(
    texts: List[str],
    api_key: Optional[str] = None,
    model_name: Optional[str] = None,
) -> np.ndarray:
    """
    Convert a list of PDF chunk strings into a 2D NumPy float32 matrix of L2-normalized vectors.

    Input:
        texts: List of chunk text strings.

    Output:
        NumPy array of shape `(len(texts), embedding_dimension)` with dtype `float32`.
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
) -> np.ndarray:
    """
    Convert a single user question into a `(1, embedding_dimension)` float32 vector
    using `RETRIEVAL_QUERY` task type for optimal matching against document chunks.
    """
    cleaned = question.strip()
    if not cleaned:
        raise EmbeddingError("Cannot embed an empty question.")

    return _call_gemini_embeddings(
        texts=[cleaned],
        task_type="RETRIEVAL_QUERY",
        api_key=api_key,
        model_name=model_name,
    )
