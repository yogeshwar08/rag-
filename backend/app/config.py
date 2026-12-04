"""
Application Configuration Module (`backend/app/config.py`)

Why this file exists:
    Centralizes all configurable settings (API keys, model names, chunking parameters,
    file size limits, and storage folders) in one place.

Serverless-safe storage:
    On Vercel Serverless Functions, the project code directory is read-only (`/var/task`).
    When `VERCEL` is set in the environment, temporary data directories automatically use
    `/tmp/pdf-chat-rag` instead of writing inside `backend/data/`.
"""

import os
from pathlib import Path
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict


BACKEND_DIR = Path(__file__).resolve().parent.parent
ENV_FILE_PATH = BACKEND_DIR / ".env"
IS_SERVERLESS = bool(os.environ.get("VERCEL") or os.environ.get("AWS_LAMBDA_FUNCTION_NAME"))

DATA_DIR = Path("/tmp/pdf-chat-rag") if IS_SERVERLESS else (BACKEND_DIR / "data")
UPLOADS_DIR = DATA_DIR / "uploads"
INDEXES_DIR = DATA_DIR / "indexes"


class Settings(BaseSettings):
    """Typed configuration loaded from environment variables and `backend/.env`."""

    app_name: str = "PDF Chat - RAG Question Answering Assistant"

    # Gemini API settings (kept strictly on the backend, never exposed to the browser)
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"

    # Gemini embedding model (API-based so the backend fits inside Vercel Serverless limits)
    embedding_model: str = "gemini-embedding-001"
    embedding_dimension: int = 384

    # Chunking defaults: understandable starting values, not universally optimal
    chunk_size: int = 800
    chunk_overlap: int = 120

    # Default number of similar chunks to retrieve per question
    top_k: int = 4

    # Maximum allowed PDF size in MB (4 MB on Vercel Serverless; 25 MB on Render / local)
    max_file_size_mb: int = 4 if IS_SERVERLESS else 25

    # Comma-separated list of frontend URLs allowed by CORS (or "*" for open CORS)
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    model_config = SettingsConfigDict(
        env_file=str(ENV_FILE_PATH),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def cors_origin_list(self) -> List[str]:
        """Convert comma-separated CORS origins string into a clean Python list."""
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def max_file_size_bytes(self) -> int:
        """Convert the megabyte limit into bytes for exact file-size validation."""
        return self.max_file_size_mb * 1024 * 1024

    @property
    def is_gemini_configured(self) -> bool:
        """Check whether a real Gemini API key has been provided."""
        key = self.gemini_api_key.strip()
        return bool(key) and key != "your_gemini_api_key_here"


def ensure_data_directories() -> None:
    """Create upload and index storage folders safely when writable."""
    try:
        UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        INDEXES_DIR.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass


settings = Settings()
ensure_data_directories()
