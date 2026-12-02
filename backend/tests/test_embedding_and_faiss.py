"""
Unit tests for Sentence Transformers embedding generation and FAISS vector similarity search.
"""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.schemas import ChunkItem
from app.services.embedding_service import embed_query, embed_texts, get_embedding_model
from app.services.vector_store import FaissVectorStore, VectorStoreError


def test_real_embeddings_and_faiss_similarity_search(tmp_path: Path):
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

    # Confirm model loads and is reused from cache
    model_a = get_embedding_model()
    model_b = get_embedding_model()
    assert model_a is model_b

    embeddings = embed_texts([c.text for c in chunks])
    assert embeddings.dtype == np.float32
    assert embeddings.shape == (3, 384)

    # Confirm L2 normalization (norm ~= 1.0)
    norms = np.linalg.norm(embeddings, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-4)

    store = FaissVectorStore(index_dir=tmp_path / "indexes")
    store.build_index(chunks, embeddings)
    assert store.is_ready
    assert (tmp_path / "indexes" / "index.faiss").exists()
    assert (tmp_path / "indexes" / "chunks.json").exists()

    query_vec = embed_query("How does vector search work with embeddings?")
    results = store.search(query_vec, top_k=2)

    assert len(results) == 2
    top_chunk, top_score = results[0]
    assert top_chunk.chunk_id == "chunk_3"
    assert top_chunk.page_number == 3
    assert top_chunk.source_filename == "guide.pdf"
    assert top_score > 0.3


def test_vector_store_raises_when_empty(tmp_path: Path):
    store = FaissVectorStore(index_dir=tmp_path)
    with pytest.raises(VectorStoreError, match="No PDF index is loaded"):
        store.search(np.zeros((1, 384), dtype=np.float32), top_k=2)
