# PDF Chat – RAG Question Answering Assistant

A beginner-friendly, end-to-end **Retrieval-Augmented Generation (RAG)** web application built with **FastAPI**, **PyMuPDF**, **LangChain (`RecursiveCharacterTextSplitter`)**, **Google Gemini Embeddings (`gemini-embedding-001`)**, **FAISS**, **Google Gemini (`google-genai`)**, and **React + TypeScript + Tailwind CSS**.

Upload any text-based PDF, inspect real document statistics and text chunks, and ask questions answered strictly from your PDF with verifiable page citations.

---

## Features

- **Real PDF Upload & Validation**: Drag-and-drop or file picker supporting `.pdf` files up to `25 MB` with clear error messages for empty, unsupported, corrupted, or scanned/OCR-needed PDFs.
- **Page-Preserving Extraction**: Uses PyMuPDF (`fitz`) to extract text page by page while keeping 1-based page numbers.
- **Document Analysis**: Displays real filename, file size, total pages, non-empty pages, character count, and word count.
- **Chunk Preview**: Uses LangChain `RecursiveCharacterTextSplitter` (`CHUNK_SIZE=800`, `CHUNK_OVERLAP=120` configurable in `.env`) and lets you inspect generated chunks.
- **Lightweight Embeddings + FAISS**: Embeds chunks with `gemini-embedding-001` (768 dimensions, L2-normalized) and indexes vectors in FAISS `IndexFlatIP` for cosine similarity search—keeping backend memory under ~150 MB so it runs on **Render Free (512 MB RAM)**.
- **Grounded Gemini Answers + Citations**: Retrieves top-`k` chunks (`TOP_K=4` default), prompts Gemini via the official `google-genai` SDK, and displays source filenames, page numbers, similarity scores, and expandable passage text.

---

## Project Structure

```text
rag/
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
│   ├── data/
│   │   ├── uploads/
│   │   └── indexes/
│   ├── tests/
│   ├── .env.example
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   ├── pages/
│   │   ├── services/
│   │   ├── types/
│   │   ├── App.tsx
│   │   └── main.tsx
│   └── package.json
├── docs/
│   └── beginner_guide.md
├── .gitignore
└── README.md
```

---

## Setup & Running Locally

### 1. Configure Backend Environment

```bash
cd backend
copy .env.example .env
```

Open `backend/.env` and set your Gemini API key:

```env
GEMINI_API_KEY=your_actual_gemini_api_key
GEMINI_MODEL=gemini-2.5-flash
```

> **Note:** If `gemini-3.6-flash` becomes unavailable in your region/account, change `GEMINI_MODEL` in `backend/.env` (for example to `gemini-2.5-pro` or `gemini-2.0-flash`) and restart the backend.

### 2. Start the FastAPI Backend

```bash
cd backend
venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8000
```

Backend API docs will be available at `http://localhost:8000/docs`.

### 3. Start the React Frontend

In a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173` in your browser.

---

## API Endpoints

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/health` | Check backend health & Gemini API key status |
| `POST` | `/documents/upload` | Upload, extract, chunk, embed, and index a PDF |
| `GET` | `/documents/status` | Get active PDF analysis, chunk previews, and FAISS status |
| `POST` | `/query` | Ask a question and get a grounded Gemini answer + citations |

---

## Running Backend Tests

All unit and API tests run without needing a real Gemini API key (Gemini is mocked in `test_rag_and_api.py`):

```bash
backend\venv\Scripts\python.exe -m pytest backend\tests -v
```

For a complete beginner walkthrough of every RAG stage and file, see [docs/beginner_guide.md](docs/beginner_guide.md).
