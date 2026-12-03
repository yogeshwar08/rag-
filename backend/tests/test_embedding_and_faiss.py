"""
Unit tests for Gemini Embeddings (mocked), L2-normalization, and FAISS vector similarity search.
"""

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.schemas import ChunkItem
from app.services import embedding_service
from app.services.vector_store import FaissVectorStore, VectorStoreError


def _fake_vector_for_text(text: str, dim: int = 8) -> list[float]:
    """Deterministic toy embedding so FAISS similarity tests run offline without an API key."""
    lower = text.lower()
    vec = [0.05] * dim
    if "python" in lower or "machine learning" in lower:
        vec[0] = 0.9
    if "banana" in lower or "fruit" in lower:
        vec[1] = 0.9
    if "faiss" in lower or "vector" in lower or "embedding" in lower:
        vec[2] = 0.9
    return vec


def test_embeddings_and_faiss_similarity_search(tmp_path: Path, monkeypatch):
    class FakeModels:
        def embed_content(self, model, contents, config):
            return SimpleNamespace(
                embeddings=[SimpleNamespace(values=_fake_vector_for_text(t)) for t in contents]
            )

    class FakeClient:
        def __init__(self, api_key: str):
            self.models = FakeModels()

    monkeypatch.setattr(embedding_service.genai, "Client", FakeClient)
    monkeypatch.setattr(embedding_service.settings, "gemini_api_key", "test-fake-key")
    monkeypatch.setattr(embedding_service.settings, "embedding_dimension", 8)

    chunks = [
        ChunkItem(
            chunk_id="chunk_1",
            chunk_index=0,
            text="Python is a popular programming language used in machine learning.",
            page_number=1,
            source_filename="guide.pdf",
            chunk_size=65,
        ),
        ChunkItem(
            chunk_id="chunk_2",
            chunk_index=1,
            text="Bananas and apples are healthy fruits rich in vitamins.",
            page_number=2,
            source_filename="guide.pdf",
            chunk_size=55,
        ),
        ChunkItem(
            chunk_id="chunk_3",
            chunk_index=2,
            text="FAISS stores dense embedding vectors for fast nearest-neighbor retrieval.",
            page_number=3,
            source_filename="guide.pdf",
            chunk_size=73,
        ),
    ]

    embeddings = embedding_service.embed_texts([c.text for c in chunks])
    assert embeddings.dtype == np.float32
    assert embeddings.shape == (3, 8)

    # Confirm L2 normalization (norm ~= 1.0)
    norms = np.linalg.norm(embeddings, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-4)

    store = FaissVectorStore(index_dir=tmp_path / "indexes")
    store.build_index(chunks, embeddings)
    assert store.is_ready
    assert (tmp_path / "indexes" / "index.faiss").exists()
    assert (tmp_path / "indexes" / "chunks.json").exists()

    query_vec = embedding_service.embed_query("How does vector search work with embeddings?")
    results = store.search(query_vec, top_k=2)

    assert len(results) == 2
    top_chunk, top_score = results[0]
    assert top_chunk.chunk_id == "chunk_3"
    assert top_chunk.page_number == 3
    assert top_chunk.source_filename == "guide.pdf"
    assert top_score > 0.9


def test_embedding_requires_api_key_and_empty_store_raises(tmp_path: Path):
    with pytest.raises(embedding_service.EmbeddingError, match="GEMINI_API_KEY"):
        embedding_service.embed_texts(["hello"], api_key="")

    store = FaissVectorStore(index_dir=tmp_path)
    with pytest.raises(VectorStoreError, match="No PDF index is loaded"):
        store.search(np.zeros((1, 8), dtype=np.float32), top_k=2)
