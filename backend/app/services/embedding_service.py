"""
Embedding Generation Service (`backend/app/services/embedding_service.py`)

Why this file exists:
    Computers cannot directly compare the meaning of two sentences using raw text alone.
    An embedding model converts each text chunk (and later, each user question) into a
    fixed-length list of numbers (a vector) that captures semantic meaning.

How semantic similarity works:
    Texts with similar meanings produce vectors pointing in similar directions.
    Because we L2-normalize every vector (`normalize_embeddings=True`), the dot product
    between two vectors equals their Cosine Similarity (between -1 and +1, where values
    closer to +1 mean stronger semantic similarity).

Why the model is loaded once and cached:
    Loading a neural network into memory takes a couple of seconds. Caching it in
    `_MODEL_CACHE` lets us reuse the same model across uploads and every user question
    without reloading or re-embedding the PDF on every query.
"""

from typing import Dict, List, Optional

import numpy as np
from sentence_transformers import SentenceTransformer

from app.config import settings


class EmbeddingError(RuntimeError):
    """Raised when the Sentence Transformers model cannot be loaded or fails to encode."""


_MODEL_CACHE: Dict[str, SentenceTransformer] = {}


def get_embedding_model(model_name: Optional[str] = None) -> SentenceTransformer:
    """
    Load the SentenceTransformer model once and reuse the cached instance.

    Input:
        model_name: HuggingFace / Sentence-Transformers model identifier.
                    Defaults to `settings.embedding_model` (`all-MiniLM-L6-v2`).

    Output:
        Loaded `SentenceTransformer` instance ready for `.encode()`.
    """
    resolved_name = model_name or settings.embedding_model
    if resolved_name not in _MODEL_CACHE:
        try:
            # Try loading from local HuggingFace cache first so cached models start instantly
            # even when offline; fall back to downloading if not yet cached.
            try:
                _MODEL_CACHE[resolved_name] = SentenceTransformer(
                    resolved_name,
                    local_files_only=True,
                )
            except Exception:
                _MODEL_CACHE[resolved_name] = SentenceTransformer(resolved_name)
        except Exception as exc:
            raise EmbeddingError(
                f"Failed to load embedding model '{resolved_name}'. "
                "Check your internet connection for first-time download or verify the model name."
            ) from exc
    return _MODEL_CACHE[resolved_name]


def embed_texts(texts: List[str], model_name: Optional[str] = None) -> np.ndarray:
    """
    Convert a list of chunk strings into a 2D NumPy float32 matrix of L2-normalized vectors.

    Input:
        texts: List of chunk text strings.
        model_name: Optional embedding model override.

    Output:
        NumPy array of shape `(len(texts), embedding_dimension)` with dtype `float32`.
        For `sentence-transformers/all-MiniLM-L6-v2`, `embedding_dimension` is 384.
    """
    if not texts:
        raise EmbeddingError("Cannot generate embeddings for an empty list of texts.")

    model = get_embedding_model(model_name)
    try:
        vectors = model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
    except Exception as exc:
        raise EmbeddingError(f"Failed to generate chunk embeddings: {exc}") from exc

    return np.ascontiguousarray(vectors, dtype=np.float32)


def embed_query(question: str, model_name: Optional[str] = None) -> np.ndarray:
    """
    Convert a single user question into a `(1, embedding_dimension)` float32 vector
    using the exact same embedding model used for the document chunks.
    """
    cleaned = question.strip()
    if not cleaned:
        raise EmbeddingError("Cannot embed an empty question.")

    return embed_texts([cleaned], model_name=model_name)
