"""
Vercel Serverless Entrypoint (`api/index.py`)

Why this file exists:
    Vercel automatically runs Python ASGI applications exported from `api/index.py`.
    We add `backend/` to `sys.path` and re-export the FastAPI `app` instance so every
    `/api/*` request is handled by the exact same FastAPI backend used locally.
"""

from pathlib import Path
import sys

BACKEND_DIR = Path(__file__).resolve().parent.parent / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.main import app  # noqa: E402, F401
