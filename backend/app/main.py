"""
FastAPI Application Entry Point (`backend/app/main.py`)

Why this file exists:
    Creates and configures the FastAPI application, registers CORS middleware, mounts
    document and query routes at both `/` (for local `uvicorn` + Vite proxy) and `/api`
    (for unified Vercel Serverless deployment), and exposes `/health`.
"""

from fastapi import APIRouter, FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.chat_routes import router as chat_router
from app.api.document_routes import router as document_router
from app.config import settings
from app.schemas import HealthResponse
from app.services.rag_pipeline import rag_pipeline


app = FastAPI(
    title=settings.app_name,
    description=(
        "Beginner-friendly PDF Question Answering chatbot using pypdf, "
        "LangChain RecursiveCharacterTextSplitter, Gemini Embeddings, cosine similarity, and Gemini."
    ),
    version="1.0.0",
)

allow_all_origins = "*" in settings.cors_origin_list
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if allow_all_origins else settings.cors_origin_list,
    allow_credentials=not allow_all_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)

system_router = APIRouter(tags=["System"])


@system_router.get("/health", response_model=HealthResponse)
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
        max_file_size_mb=settings.max_file_size_mb,
        document_loaded=rag_pipeline.vector_store.is_ready,
    )


# Mount at root (local Vite proxy strips `/api`) AND at `/api` (Vercel Serverless preserves `/api/*`)
for prefix in ("", "/api"):
    app.include_router(system_router, prefix=prefix)
    app.include_router(document_router, prefix=prefix)
    app.include_router(chat_router, prefix=prefix)
