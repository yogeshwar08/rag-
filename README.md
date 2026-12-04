# PDF Chat – RAG Question Answering Assistant

A beginner-friendly, end-to-end **Retrieval-Augmented Generation (RAG)** web application built with **FastAPI**, **pypdf**, **LangChain (`RecursiveCharacterTextSplitter`)**, **Google Gemini Embeddings (`gemini-embedding-001`)**, **Pure-Python Cosine Similarity**, **Google Gemini (`google-genai`)**, and **React + TypeScript + Tailwind CSS**.

Designed to run **100% free on Vercel** (both the React frontend and FastAPI Python Serverless backend in a single project, under ~45 MB total dependencies) as well as locally.

---

## Features

- **Real PDF Upload & Validation**: Drag-and-drop or file picker supporting text-based `.pdf` files (up to `4 MB` by default for Vercel Free's 4.5 MB request limit; configurable in `.env`) with clear errors for empty, unsupported, corrupted, or scanned/OCR-needed PDFs.
- **Page-Preserving Extraction**: Uses `pypdf` to extract text page by page while keeping 1-based page numbers.
- **Document Analysis**: Displays real filename, file size, total pages, non-empty pages, character count, and word count.
- **Chunk Preview**: Uses LangChain `RecursiveCharacterTextSplitter` (`CHUNK_SIZE=800`, `CHUNK_OVERLAP=120`) and lets you inspect generated chunks.
- **Stateless Serverless Vector Search**: Embeds chunks with `gemini-embedding-001` (384 dimensions, L2-normalized), packs vectors into a compact base64 `DocumentSession` for stateless Vercel requests, and ranks top-`k` matches using exact Cosine Similarity.
- **Grounded Gemini Answers + Citations**: Retrieves top-`k` chunks (`TOP_K=4` default), prompts Gemini via `google-genai`, and displays source filenames, page numbers, similarity scores, and expandable passage text.

---

## Project Structure

```text
rag/
├── api/
│   └── index.py              # Vercel Serverless entrypoint wrapping FastAPI
├── backend/
│   ├── app/
│   │   ├── api/
│   │   │   ├── chat_routes.py
│   │   │   └── document_routes.py
│   │   ├── services/
│   │   │   ├── chunking_service.py
│   │   │   ├── document_analysis.py
│   │   │   ├── embedding_service.py
│   │   │   ├── gemini_service.py
│   │   │   ├── pdf_service.py
│   │   │   ├── rag_pipeline.py
│   │   │   ├── retrieval_service.py
│   │   │   └── vector_store.py
│   │   ├── utils/
│   │   │   └── file_utils.py
│   │   ├── config.py
│   │   ├── main.py
│   │   └── schemas.py
│   ├── tests/
│   ├── .env.example
│   ├── requirements.txt
│   └── requirements-dev.txt
├── frontend/
│   ├── src/
│   └── package.json
├── docs/
│   └── beginner_guide.md
├── requirements.txt          # Root dependencies read by Vercel Python runtime
├── vercel.json               # Unified frontend + FastAPI Vercel configuration
└── README.md
```

---

## Deploy Both Backend & Frontend Free on Render

1. **Backend — New Web Service** (must use a **US region** like **Oregon (US West)** or **Virginia (US East)** so Google Gemini API does not block requests by location):
   - **Root Directory**: `backend`
   - **Runtime**: `Python 3`
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
   - **Plan**: `Free` *(uses ~95–120 MB RAM, safely under 512 MB)*
   - **Environment Variables**:
     - `PYTHON_VERSION` = `3.11.9`
     - `GEMINI_API_KEY` = *(your Gemini API key)*
     - `GEMINI_MODEL` = `gemini-2.5-flash`
     - `EMBEDDING_MODEL` = `gemini-embedding-001`
     - `EMBEDDING_DIMENSION` = `384`
     - `MAX_FILE_SIZE_MB` = `25`
     - `CORS_ORIGINS` = `*`

2. **Frontend — New Static Site** (`dist` goes here):
   - **Root Directory**: `frontend`
   - **Build Command**: `npm install && npm run build`
   - **Publish Directory**: `dist`
   - **Environment Variable**:
     - `VITE_API_URL` = `https://<your-backend-service>.onrender.com`

---

## Deploy Both Frontend & Backend Free on Vercel

1. Import this repository into [Vercel](https://vercel.com/new) (leave **Root Directory** as `./`, the repo root!).
2. Vercel automatically reads [vercel.json](vercel.json) and [requirements.txt](requirements.txt) to build `frontend/dist` and deploy `api/index.py`.
3. Under **Settings → Environment Variables**, add:
   - `GEMINI_API_KEY` = *(your Gemini API key)*
   - `GEMINI_MODEL` = `gemini-2.5-flash`
4. Click **Deploy** (or **Redeploy** after adding env vars).

*(Note: Make sure your Vercel region or Google AI Studio account supports Gemini API access; Vercel's default `iad1` US East region works out of the box.)*

---

## Setup & Running Locally

### 1. Backend
```powershell
cd backend
copy .env.example .env
# Add GEMINI_API_KEY in backend/.env
venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8000
```

### 2. Frontend
```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`.

---

## Running Backend Tests

All tests run without needing a real Gemini API key:

```powershell
backend\venv\Scripts\python.exe -m pytest backend\tests -v
```

See [docs/beginner_guide.md](docs/beginner_guide.md) for a step-by-step explanation of every file and RAG stage.
