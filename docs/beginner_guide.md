# Beginner's Guide to **PDF Chat – RAG Question Answering Assistant**

This guide explains every step of our Retrieval-Augmented Generation (RAG) pipeline in plain language, matching the exact code in `backend/app/` and `api/index.py`.

---

## End-to-End RAG Workflow

```text
PDF Upload
  → Text Extraction (pypdf)
  → Document Analysis
  → Text Chunking (LangChain RecursiveCharacterTextSplitter)
  → Embedding Generation (gemini-embedding-001, 384 dims)
  → Vector Store + Portable DocumentSession (base64 float32)
  → User Question
  → Question Embedding (RETRIEVAL_QUERY)
  → Cosine Similarity Search (Top-K)
  → Retrieved Context + Grounded Prompt
  → Google Gemini API (google-genai)
  → Final Answer + Source Page Citations
```

---

## Step-by-Step Explanation

### 1. PDF Upload & Validation (`backend/app/utils/file_utils.py`)
- **What it is:** The user selects or drags a `.pdf` file in the React UI (`UploadPage.tsx`), which sends it to `POST /api/documents/upload`.
- **How it works:** `validate_pdf_upload()` checks the `.pdf` extension, non-empty bytes, and the configured upload limit (`MAX_FILE_SIZE_MB=4` default to stay within Vercel Hobby's 4.5 MB serverless body limit).

### 2. Text Extraction (`backend/app/services/pdf_service.py`)
- **What it is:** Reading selectable text from each page of the PDF.
- **How it works:** `extract_text_from_pdf_bytes()` parses PDF bytes directly in memory using **`pypdf`** (`PdfReader`), loops over pages with 1-based numbering, cleans extra blank lines, and skips blank pages. Corrupted, encrypted, or scanned image-only PDFs raise `PDFExtractionError` (clearly stating OCR is required without faking text).

### 3. Document Analysis (`backend/app/services/document_analysis.py`)
- **What it is:** Computing real summary statistics (`total_pages`, `non_empty_pages`, `total_characters`, `total_words`, `file_size_display`) directly from extracted pages.

### 4. Text Chunking (`backend/app/services/chunking_service.py`)
- **What it is:** Splitting each page into smaller overlapping passages (`CHUNK_SIZE=800`, `CHUNK_OVERLAP=120`) using LangChain's `RecursiveCharacterTextSplitter`.
- **Why:** Small, focused chunks prevent unrelated topics from diluting vector similarity, while overlap prevents boundary sentences from losing context. Every chunk preserves its exact `page_number` and `source_filename`.

### 5. Embedding Generation (`backend/app/services/embedding_service.py`)
- **What it is:** Converting text chunks into 384-dimensional numerical vectors using Google's `gemini-embedding-001` via `google-genai` and L2-normalizing each vector in pure Python.
- **Why:** Keeps the entire backend under ~45 MB (far below Vercel's 250 MB serverless limit) with zero heavy PyTorch or C++ dependencies.

### 6. Vector Store & Stateless Serverless Session (`backend/app/services/vector_store.py`)
- **What it is:** `VectorStore` pairs chunk metadata with normalized vectors and computes exact Cosine Similarity via dot product.
- **Why `DocumentSession` exists:** Vercel Serverless Functions do not share memory across requests. `export_session()` packs vectors into compact base64 `float32` bytes sent back to the frontend, and `from_session()` rebuilds the vector store in milliseconds when `/api/query` runs.

### 7. Question Retrieval (`backend/app/services/retrieval_service.py`)
- **What it is:** Embeds the user's question with `task_type="RETRIEVAL_QUERY"` and ranks all chunks by Cosine Similarity to return the `top_k` (default `4`) closest passages.

### 8. Grounded Gemini Q&A & Citations (`backend/app/services/gemini_service.py`)
- **What it is:** Sends the retrieved PDF passages and question to Gemini (`gemini-2.5-flash` by default). The system instruction forbids outside knowledge, treats PDF text strictly as untrusted data, and responds `"I could not find this information in the uploaded PDF."` if evidence is missing.

---

## Backend File Reference (For Interviews)

| File | Responsibility | Key Functions / Classes | Called By |
| :--- | :--- | :--- | :--- |
| `api/index.py` | Vercel ASGI entrypoint | `app` | Vercel Python runtime |
| `backend/app/config.py` | Env settings + `/tmp` serverless path safety | `Settings`, `ensure_data_directories` | Services & `main.py` |
| `backend/app/schemas.py` | Pydantic validation & `DocumentSession` | `DocumentStatusResponse`, `QueryRequest`, `QueryResponse` | Routes & services |
| `backend/app/utils/file_utils.py` | Upload validation & size formatting | `validate_pdf_upload`, `format_file_size` | `rag_pipeline.py` |
| `backend/app/services/pdf_service.py` | `pypdf` page-by-page extraction | `extract_text_from_pdf_bytes` | `rag_pipeline.py` |
| `backend/app/services/document_analysis.py` | Real word/char/page stats | `analyze_document` | `rag_pipeline.py` |
| `backend/app/services/chunking_service.py` | LangChain recursive chunking | `chunk_extracted_pages` | `rag_pipeline.py` |
| `backend/app/services/embedding_service.py` | Gemini Embeddings + L2 normalization | `embed_texts`, `embed_query`, `normalize_vector` | `rag_pipeline.py`, `retrieval_service.py` |
| `backend/app/services/vector_store.py` | Cosine search + base64 `DocumentSession` | `VectorStore` (`build_index`, `search`, `export_session`, `from_session`) | `rag_pipeline.py`, `retrieval_service.py` |
| `backend/app/services/retrieval_service.py` | Top-K semantic search | `retrieve_relevant_chunks` | `rag_pipeline.py` |
| `backend/app/services/gemini_service.py` | Grounded Gemini Q&A | `build_context_prompt`, `generate_grounded_answer` | `rag_pipeline.py` |
| `backend/app/services/rag_pipeline.py` | End-to-end orchestrator | `RAGPipeline` (`process_pdf_upload`, `ask_question`) | `document_routes.py`, `chat_routes.py` |
| `backend/app/main.py` | FastAPI app mounted at `/` and `/api` | `health_check` | `api/index.py`, Uvicorn |
