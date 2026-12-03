"""
Vector Store & Cosine Similarity Search (`backend/app/services/vector_store.py`)

Why this file exists:
    Stores chunk embedding vectors paired with their original chunk metadata (`chunk_id`,
    `source_filename`, `page_number`, `text`) and performs fast cosine similarity search
    for user questions.

Why pure-Python + compact base64 `float32` is used:
    1. Pure Python (`array` + `math`) adds 0 MB of binary dependencies, keeping the backend
       far below Vercel's 250 MB serverless bundle limit.
    2. Because embeddings are L2-normalized (`norm = 1.0`), the dot product between a
       question vector and a chunk vector equals exact Cosine Similarity.
    3. `export_session()` / `load_session()` pack vectors into compact base64 `float32`
       strings (~1.5 KB per 384-dim chunk), so stateless Vercel serverless invocations can
       reconstruct the vector store on any request without an external paid database.
"""

from array import array
import base64
from typing import List, Tuple

from app.schemas import ChunkItem, DocumentSession


class VectorStoreError(RuntimeError):
    """Raised when vector indexing or similarity search cannot proceed."""


class VectorStore:
    """Lightweight in-memory + portable session vector store using exact Cosine Similarity."""

    def __init__(self) -> None:
        self.chunks: List[ChunkItem] = []
        self.vectors: List[List[float]] = []
        self.embedding_dimension: int = 0

    @property
    def is_ready(self) -> bool:
        """Return True when populated vectors and aligned chunks exist."""
        return len(self.chunks) > 0 and len(self.chunks) == len(self.vectors)

    def build_index(self, chunks: List[ChunkItem], embeddings: List[List[float]]) -> None:
        """
        Store chunk metadata aligned with normalized embedding vectors.
        """
        if not chunks:
            raise VectorStoreError("Cannot build a vector index with zero chunks.")
        if len(embeddings) != len(chunks):
            raise VectorStoreError(
                f"Embedding count ({len(embeddings)}) does not match chunk count ({len(chunks)})."
            )

        dimension = len(embeddings[0])
        if dimension == 0:
            raise VectorStoreError("Embedding vectors cannot be empty.")

        for idx, vec in enumerate(embeddings):
            if len(vec) != dimension:
                raise VectorStoreError(
                    f"Vector at position {idx} has dimension {len(vec)}, expected {dimension}."
                )

        self.chunks = list(chunks)
        self.vectors = [list(vec) for vec in embeddings]
        self.embedding_dimension = dimension

    def search(self, query_vector: List[float], top_k: int = 4) -> List[Tuple[ChunkItem, float]]:
        """
        Compute Cosine Similarity between `query_vector` and every stored chunk vector,
        returning the `top_k` highest-scoring matches.
        """
        if not self.is_ready:
            raise VectorStoreError("No PDF index is loaded. Please upload a PDF first.")

        if len(query_vector) != self.embedding_dimension:
            raise VectorStoreError(
                f"Query embedding dimension mismatch: expected {self.embedding_dimension}, "
                f"got {len(query_vector)}."
            )

        scored: List[Tuple[int, float]] = []
        for idx, doc_vec in enumerate(self.vectors):
            # Dot product of L2-normalized vectors == Cosine Similarity
            similarity = sum(q * d for q, d in zip(query_vector, doc_vec))
            scored.append((idx, similarity))

        scored.sort(key=lambda pair: pair[1], reverse=True)
        k = max(1, min(top_k, len(self.chunks)))

        return [
            (self.chunks[idx], round(float(score), 4))
            for idx, score in scored[:k]
        ]

    def export_session(self) -> DocumentSession:
        """Serialize chunks and `float32` vectors into a compact portable `DocumentSession`."""
        if not self.is_ready:
            raise VectorStoreError("Cannot export an empty vector store.")

        flat = array("f")
        for vec in self.vectors:
            flat.extend(vec)
        encoded = base64.b64encode(flat.tobytes()).decode("ascii")

        return DocumentSession(
            chunks=list(self.chunks),
            embeddings_b64=encoded,
            embedding_dimension=self.embedding_dimension,
        )

    @classmethod
    def from_session(cls, session: DocumentSession) -> "VectorStore":
        """Reconstruct a `VectorStore` from a `DocumentSession` sent by the frontend."""
        if not session.chunks:
            raise VectorStoreError("Document session contains zero chunks.")
        if session.embedding_dimension <= 0:
            raise VectorStoreError("Invalid embedding dimension in document session.")

        raw_bytes = base64.b64decode(session.embeddings_b64.encode("ascii"))
        flat = array("f")
        flat.frombytes(raw_bytes)

        expected_len = len(session.chunks) * session.embedding_dimension
        if len(flat) != expected_len:
            raise VectorStoreError(
                f"Corrupted document session: expected {expected_len} floats, got {len(flat)}."
            )

        dim = session.embedding_dimension
        vectors = [
            list(flat[i * dim : (i + 1) * dim])
            for i in range(len(session.chunks))
        ]

        store = cls()
        store.build_index(session.chunks, vectors)
        return store

    def clear(self) -> None:
        """Reset in-memory chunks and vectors."""
        self.chunks = []
        self.vectors = []
        self.embedding_dimension = 0
