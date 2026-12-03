"""
Application Configuration Module (`backend/app/config.py`)

Why this file exists:
    Centralizes all configurable settings (API keys, model names, chunking parameters,
    file size limits, and storage folders) in one place instead of hardcoding them
    across multiple files.

How it works:
    Uses Pydantic Settings to automatically load environment variables from `backend/.env`
    (if present) or the system environment, falling back to safe beginner defaults.
"""

from pathlib import Path
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict


# Resolve paths relative to the `backend/` folder so commands work from any directory.
BACKEND_DIR = Path(__file__).resolve().parent.parent
ENV_FILE_PATH = BACKEND_DIR / ".env"
DATA_DIR = BACKEND_DIR / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
INDEXES_DIR = DATA_DIR / "indexes"


class Settings(BaseSettings):
    """Typed configuration loaded from environment variables and `backend/.env`."""

    app_name: str = "PDF Chat - RAG Question Answering Assistant"

    # Gemini API settings (kept strictly on the backend, never sent to the browser)
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"

    # Gemini embedding model (API-based so the backend stays lightweight for 512 MB RAM)
    embedding_model: str = "gemini-embedding-001"
    embedding_dimension: int = 768

    # Chunking defaults: understandable starting values, not universally optimal
    chunk_size: int = 800
    chunk_overlap: int = 120

    # Default number of similar chunks to retrieve per question
    top_k: int = 4

    # Maximum allowed PDF size in megabytes
    max_file_size_mb: int = 25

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
    """Create upload and FAISS index storage folders if they do not exist yet."""
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    INDEXES_DIR.mkdir(parents=True, exist_ok=True)


settings = Settings()
ensure_data_directories()
