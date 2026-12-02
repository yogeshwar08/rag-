"""
FAISS Vector Database Service (`backend/app/services/vector_store.py`)

Why this file exists:
    Once text chunks are converted into 384-dimensional vectors, we need a fast way to
    find which chunks are closest in meaning to a user's question. FAISS (Facebook AI
    Similarity Search) stores those vectors in memory and performs fast vector similarity search.

Why metadata must be preserved separately:
    FAISS only stores raw numerical vectors by integer position (0, 1, 2, ...). It does
    not know the original text, filename, or PDF page number. This module keeps the
    `chunks` list aligned by exact index position (`vector[i] <-> chunks[i]`) and saves
    both `index.faiss` and `chunks.json` to `backend/data/indexes/`.

Why IndexFlatIP is used:
    `IndexFlatIP` computes the Inner Product (dot product). Because `embedding_service.py`
    produces L2-normalized vectors, Inner Product equals exact Cosine Similarity!
"""

import json
from pathlib import Path
from typing import List, Optional, Tuple

import faiss
import numpy as np

from app.config import INDEXES_DIR
from app.schemas import ChunkItem


class VectorStoreError(RuntimeError):
    """Raised when FAISS indexing or similarity search cannot proceed."""


class FaissVectorStore:
    """In-memory + disk-persisted FAISS index paired with chunk metadata."""

    def __init__(self, index_dir: Path = INDEXES_DIR) -> None:
        self.index_dir = index_dir
        self.index: Optional[faiss.Index] = None
        self.chunks: List[ChunkItem] = []
        self.embedding_dimension: int = 0

    @property
    def is_ready(self) -> bool:
        """Return True when a populated FAISS index and aligned chunks exist."""
        return self.index is not None and self.index.ntotal > 0 and len(self.chunks) > 0

    def build_index(self, chunks: List[ChunkItem], embeddings: np.ndarray) -> None:
        """
        Create a fresh FAISS `IndexFlatIP` index from normalized chunk embeddings.

        Input:
            chunks: Ordered list of `ChunkItem` metadata objects.
            embeddings: 2D `float32` NumPy matrix of shape `(len(chunks), dimension)`.
        """
        if not chunks:
            raise VectorStoreError("Cannot build a FAISS index with zero chunks.")
        if embeddings.ndim != 2 or embeddings.shape[0] != len(chunks):
            raise VectorStoreError(
                f"Embedding count ({embeddings.shape[0] if embeddings.ndim == 2 else 0}) "
                f"does not match chunk count ({len(chunks)})."
            )

        vectors = np.ascontiguousarray(embeddings, dtype=np.float32)
        dimension = int(vectors.shape[1])

        try:
            index = faiss.IndexFlatIP(dimension)
            index.add(vectors)
        except Exception as exc:
            raise VectorStoreError(f"Failed to build FAISS index: {exc}") from exc

        self.index = index
        self.chunks = list(chunks)
        self.embedding_dimension = dimension
        self._save_to_disk()

    def search(self, query_vector: np.ndarray, top_k: int = 4) -> List[Tuple[ChunkItem, float]]:
        """
        Search the FAISS index for the `top_k` most semantically similar chunks.

        Input:
            query_vector: Normalized `float32` vector of shape `(1, dimension)`.
            top_k: Maximum number of matching chunks to return.

        Output:
            List of `(ChunkItem, similarity_score)` sorted from highest similarity to lowest.
        """
        if not self.is_ready or self.index is None:
            raise VectorStoreError("No PDF index is loaded. Please upload a PDF first.")

        vector = np.ascontiguousarray(query_vector, dtype=np.float32)
        if vector.ndim != 2 or vector.shape[1] != self.embedding_dimension:
            raise VectorStoreError(
                f"Query embedding dimension mismatch: expected {self.embedding_dimension}, "
                f"got {vector.shape[1] if vector.ndim == 2 else 'invalid'}."
            )

        k = max(1, min(top_k, len(self.chunks)))
        scores, indices = self.index.search(vector, k)

        results: List[Tuple[ChunkItem, float]] = []
        for idx, score in zip(indices[0], scores[0]):
            if idx == -1 or idx >= len(self.chunks):
                continue
            results.append((self.chunks[int(idx)], round(float(score), 4)))
        return results

    def clear(self) -> None:
        """Reset the in-memory index and remove persisted index files."""
        self.index = None
        self.chunks = []
        self.embedding_dimension = 0
        for filename in ("index.faiss", "chunks.json"):
            file_path = self.index_dir / filename
            if file_path.exists():
                file_path.unlink()

    def _save_to_disk(self) -> None:
        """Persist `index.faiss` and `chunks.json` so beginners can inspect the artifacts."""
        if self.index is None:
            return
        self.index_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(self.index_dir / "index.faiss"))
        chunks_payload = [chunk.model_dump() for chunk in self.chunks]
        (self.index_dir / "chunks.json").write_text(
            json.dumps(chunks_payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
