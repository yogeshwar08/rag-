"""
End-to-end tests for the RAG pipeline, Gemini error handling (mocked), and FastAPI endpoints.
These tests run without requiring a real Gemini API key.
"""

from pathlib import Path
import sys
from types import SimpleNamespace

import fitz
from fastapi.testclient import TestClient
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.main import app
from app.schemas import RetrievedChunk
from app.services import gemini_service
from app.services.rag_pipeline import rag_pipeline


def _build_pdf_bytes(page_texts: list[str]) -> bytes:
    """Create a real PDF in memory using PyMuPDF and return its bytes."""
    doc = fitz.open()
    for text in page_texts:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


@pytest.fixture(autouse=True)
def reset_pipeline_between_tests():
    rag_pipeline.reset_state()
    yield
    rag_pipeline.reset_state()


def test_health_and_missing_document_query():
    client = TestClient(app)

    health_res = client.get("/health")
    assert health_res.status_code == 200
    assert health_res.json()["status"] == "ok"
    assert health_res.json()["document_loaded"] is False

    query_res = client.post("/query", json={"question": "When was the company founded?"})
    assert query_res.status_code == 400
    assert "upload a PDF" in query_res.json()["detail"]


def test_upload_and_query_with_mocked_gemini(monkeypatch):
    client = TestClient(app)

    pdf_bytes = _build_pdf_bytes(
        [
            "Acme Robotics was established in 1995 in Bengaluru.",
            "The flagship product is the Atlas Warehouse Assistant.",
        ]
    )

    upload_res = client.post(
        "/documents/upload",
        files={"file": ("company_report.pdf", pdf_bytes, "application/pdf")},
    )
    assert upload_res.status_code == 200
    body = upload_res.json()
    assert body["has_document"] is True
    assert body["analysis"]["filename"] == "company_report.pdf"
    assert body["analysis"]["total_pages"] == 2
    assert body["total_chunks"] >= 2
    assert body["embedding"]["embedding_dimension"] == 384

    # Mock Gemini SDK client so no real API call or key is needed
    class FakeModels:
        def generate_content(self, model, contents, config):
            assert "Acme Robotics" in contents
            return SimpleNamespace(text="Acme Robotics was established in 1995.")

    class FakeClient:
        def __init__(self, api_key: str):
            self.models = FakeModels()

    monkeypatch.setattr(gemini_service.genai, "Client", FakeClient)
    monkeypatch.setattr(gemini_service.settings, "gemini_api_key", "test-fake-key")

    query_res = client.post(
        "/query",
        json={"question": "When was Acme Robotics established?", "top_k": 2},
    )
    assert query_res.status_code == 200
    q_data = query_res.json()
    assert q_data["answer"] == "Acme Robotics was established in 1995."
    assert len(q_data["sources"]) == 2
    assert q_data["sources"][0]["source_filename"] == "company_report.pdf"
    assert q_data["sources"][0]["page_number"] in (1, 2)


def test_gemini_error_handling(monkeypatch):
    sample_chunks = [
        RetrievedChunk(
            chunk_id="chunk_1",
            source_filename="doc.pdf",
            page_number=1,
            similarity_score=0.85,
            text="Sample context text.",
        )
    ]

    # 1. Missing API key
    with pytest.raises(gemini_service.GeminiServiceError, match="GEMINI_API_KEY"):
        gemini_service.generate_grounded_answer(
            question="What is this?",
            retrieved_chunks=sample_chunks,
            api_key="",
        )

    # 2. Empty response from Gemini
    class EmptyModels:
        def generate_content(self, model, contents, config):
            return SimpleNamespace(text="   ")

    class EmptyClient:
        def __init__(self, api_key: str):
            self.models = EmptyModels()

    monkeypatch.setattr(gemini_service.genai, "Client", EmptyClient)
    with pytest.raises(gemini_service.GeminiServiceError, match="empty response"):
        gemini_service.generate_grounded_answer(
            question="What is this?",
            retrieved_chunks=sample_chunks,
            api_key="test-fake-key",
        )
