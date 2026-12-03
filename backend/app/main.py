"""
FastAPI Application Entry Point (`backend/app/main.py`)

Why this file exists:
    Creates and configures the FastAPI application, registers CORS middleware so the
    React frontend can talk to the backend, mounts the document and query routers,
    and exposes `/health`.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.chat_routes import router as chat_router
from app.api.document_routes import router as document_router
from app.config import settings
from app.schemas import HealthResponse
from app.services.rag_pipeline import rag_pipeline


app = FastAPI(
    title=settings.app_name,
    description=(
        "Beginner-friendly PDF Question Answering chatbot using PyMuPDF, "
        "LangChain RecursiveCharacterTextSplitter, Sentence Transformers, FAISS, and Gemini."
    ),
    version="1.0.0",
)

# Allow the React frontend (local Vite dev server or deployed Render Static Site) to call FastAPI.
allow_all_origins = "*" in settings.cors_origin_list
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if allow_all_origins else settings.cors_origin_list,
    allow_credentials=not allow_all_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(document_router)
app.include_router(chat_router)


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    """
    Verify that the backend server is running and report whether GEMINI_API_KEY is configured.
    """
    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        gemini_configured=settings.is_gemini_configured,
        gemini_model=settings.gemini_model,
        embedding_model=settings.embedding_model,
        document_loaded=rag_pipeline.vector_store.is_ready,
    )
