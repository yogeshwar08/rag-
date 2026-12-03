# Beginner's Guide to **PDF Chat – RAG Question Answering Assistant**

This guide explains every step of our Retrieval-Augmented Generation (RAG) pipeline in plain language, matching the exact code in `backend/app/`.

---

## End-to-End RAG Workflow

```text
PDF Upload
  → Text Extraction (PyMuPDF)
  → Document Analysis
  → Text Chunking (LangChain RecursiveCharacterTextSplitter)
  → Embedding Generation (sentence-transformers/all-MiniLM-L6-v2)
  → FAISS Vector Indexing (IndexFlatIP)
  → User Question
  → Question Embedding (same model)
  → Similarity Search (FAISS Top-K)
  → Retrieved Context + Grounded Prompt
  → Google Gemini API (google-genai)
  → Final Answer + Source Page Citations
```

---

## Step-by-Step Explanation

### 1. PDF Upload & Validation
- **What it is:** The user selects or drags a `.pdf` file in the React UI (`UploadPage.tsx`), which sends it to `POST /documents/upload`.
- **Why we use it:** Prevents invalid, empty, or oversized files from crashing downstream steps.
- **How it works:** `validate_pdf_upload()` in `backend/app/utils/file_utils.py` checks the `.pdf` extension, non-empty bytes, and the `25 MB` limit, then saves a sanitized copy into `backend/data/uploads/`.
- **Input:** Uploaded filename and raw file bytes.
- **Output:** Sanitized filename and saved PDF file on disk.
- **Example:** `Annual_Report.pdf` (1.8 MB) passes validation and is saved.
- **If it fails:** Returns HTTP `400` with a clear message (e.g., `"Only '.pdf' files are supported."` or `"The uploaded file is empty (0 bytes)."`).

### 2. Text Extraction (`backend/app/services/pdf_service.py`)
- **What it is:** Reading selectable text from each page of the PDF.
- **Why we use it:** PDFs store visual drawing commands, not plain `.txt` strings. An embedding model needs clean text.
- **How it works:** `extract_text_from_pdf()` opens the PDF with **PyMuPDF (`fitz`)**, loops over `enumerate(doc, start=1)` to preserve 1-based page numbers, extracts text with `page.get_text("text")`, cleans extra blank lines, and skips blank pages.
- **Input:** Saved PDF file path, original filename, file size in bytes.
- **Output:** `PDFExtractionResult` containing `total_pages`, `non_empty_pages`, and a list of `ExtractedPage` objects (`page_number`, `text`, `filename`).
- **Example:** A 10-page PDF with 1 blank page produces 9 `ExtractedPage` items.
- **If it fails:** Corrupted PDFs, password-protected PDFs, or scanned image-only PDFs raise `PDFExtractionError` (clearly stating that scanned PDFs require OCR, without faking text).

### 3. Document Analysis (`backend/app/services/document_analysis.py`)
- **What it is:** Calculating real summary statistics from the extracted pages.
- **Why we use it:** Helps users verify that their PDF was actually read before asking questions.
- **How it works:** `analyze_document()` sums characters and whitespace-split words across all extracted pages.
- **Input:** `PDFExtractionResult`.
- **Output:** `DocumentAnalysis` (filename, file size, total pages, non-empty pages, total characters, total words).

### 4. Text Chunking (`backend/app/services/chunking_service.py`)
- **What it is:** Splitting each page's text into smaller passages.
- **Why we use it:**
  - Whole pages are too long and mix unrelated topics into one vector.
  - **Chunk size (`800` chars):** Target maximum length per chunk. Too small loses context; too large blurs embeddings.
  - **Chunk overlap (`120` chars):** Repeats trailing characters between consecutive chunks so ideas crossing a split boundary are not cut off.
- **How it works:** `chunk_extracted_pages()` uses LangChain's `RecursiveCharacterTextSplitter` with separators `["\n\n", "\n", ". ", " ", ""]` page by page, so every chunk keeps one exact `page_number` and `source_filename`.
- **Input:** `PDFExtractionResult`, `chunk_size`, `chunk_overlap`.
- **Output:** List of `ChunkItem` objects (`chunk_id`, `chunk_index`, `text`, `page_number`, `source_filename`, `chunk_size`).
- **If it fails:** Invalid overlap/size raises `ValueError` with a clear explanation.

### 5. Embedding Generation (`backend/app/services/embedding_service.py`)
- **What it is:** Converting text chunks into 768-dimensional numerical vectors.
- **Why we use it:** Vectors capture semantic meaning, so `"founded in 1995"` and `"established in 1995"` have vectors pointing in nearly the same direction. Using `gemini-embedding-001` via the `google-genai` API avoids loading PyTorch (~500+ MB RAM), keeping the backend lightweight enough for Render Free (512 MB).
- **How it works:** `embed_texts()` sends chunk batches to `client.models.embed_content(..., task_type="RETRIEVAL_DOCUMENT", output_dimensionality=768)` and L2-normalizes each vector with NumPy (`float32`), so FAISS `IndexFlatIP` computes exact Cosine Similarity.
- **Input:** List of chunk text strings.
- **Output:** `np.ndarray` of shape `(N, 768)`.
- **If it fails:** Raises `EmbeddingError` if `GEMINI_API_KEY` is missing/invalid, rate-limited, or input is empty.

### 6. FAISS Indexing (`backend/app/services/vector_store.py`)
- **What it is:** Storing chunk vectors in a fast vector search index.
- **Why we use it:** FAISS searches thousands of vectors in milliseconds, and keeping the `chunks` list aligned by index position preserves metadata (`filename`, `page_number`, `chunk_id`).
- **How it works:** `FaissVectorStore.build_index()` creates `faiss.IndexFlatIP(384)` (Inner Product on L2-normalized vectors = Cosine Similarity), adds the vectors, and saves `index.faiss` + `chunks.json` to `backend/data/indexes/`.
- **If it fails:** Raises `VectorStoreError` on empty chunks or dimension mismatch.

### 7. Question Embedding & Similarity Search (`backend/app/services/retrieval_service.py`)
- **What it is:** Finding the `top_k` (default `4`) chunks most relevant to the user's question.
- **How it works:** `retrieve_relevant_chunks()` embeds the question using `embed_query()` (the **exact same** model), searches `vector_store.search(query_vector, top_k=4)`, and returns `RetrievedChunk` items with similarity scores.
- **If it fails:** If no PDF is loaded, `rag_pipeline.ask_question()` raises `NoDocumentLoadedError` (HTTP `400`).

### 8. Gemini API & Source Citations (`backend/app/services/gemini_service.py`)
- **What it is:** Generating a natural-language answer grounded strictly in the retrieved PDF chunks.
- **How it works:** `generate_grounded_answer()` builds a prompt containing the retrieved passages (with filenames and page numbers) and calls `client.models.generate_content(...)` via the official `google-genai` SDK. The system instruction forbids outside knowledge, treats PDF text as untrusted data, and returns `"I could not find this information in the uploaded PDF."` if the answer is missing.
- **If it fails:** Handles missing/invalid `GEMINI_API_KEY`, rate limits (`429`), unavailable `GEMINI_MODEL`, network errors, and empty responses with clear HTTP `502` messages.

---

## Backend File Reference (For Interviews)

| File | Responsibility | Key Functions / Classes | Called By |
| :--- | :--- | :--- | :--- |
| `backend/app/config.py` | Loads `backend/.env` settings | `Settings`, `ensure_data_directories` | All services & `main.py` |
| `backend/app/schemas.py` | Pydantic request/response models | `DocumentAnalysis`, `ChunkItem`, `QueryRequest`, `QueryResponse` | Routes & services |
| `backend/app/utils/file_utils.py` | Upload validation & filename cleanup | `validate_pdf_upload`, `format_file_size` | `rag_pipeline.py` |
| `backend/app/services/pdf_service.py` | PyMuPDF page-by-page extraction | `extract_text_from_pdf` | `rag_pipeline.py` |
| `backend/app/services/document_analysis.py` | Real word/char/page stats | `analyze_document` | `rag_pipeline.py` |
| `backend/app/services/chunking_service.py` | LangChain recursive chunking | `chunk_extracted_pages` | `rag_pipeline.py` |
| `backend/app/services/embedding_service.py` | Cached Sentence Transformers vectors | `get_embedding_model`, `embed_texts`, `embed_query` | `rag_pipeline.py`, `retrieval_service.py` |
| `backend/app/services/vector_store.py` | FAISS `IndexFlatIP` + metadata | `FaissVectorStore` (`build_index`, `search`, `clear`) | `rag_pipeline.py`, `retrieval_service.py` |
| `backend/app/services/retrieval_service.py` | Top-K semantic search | `retrieve_relevant_chunks` | `rag_pipeline.py` |
| `backend/app/services/gemini_service.py` | Grounded Gemini Q&A | `build_context_prompt`, `generate_grounded_answer` | `rag_pipeline.py` |
| `backend/app/services/rag_pipeline.py` | End-to-end orchestrator | `RAGPipeline` (`process_pdf_upload`, `ask_question`) | `document_routes.py`, `chat_routes.py` |
| `backend/app/api/document_routes.py` | `/documents/upload`, `/documents/status` | `upload_document`, `get_document_status` | `main.py` |
| `backend/app/api/chat_routes.py` | `/query` endpoint | `query_document` | `main.py` |
| `backend/app/main.py` | FastAPI app, CORS, `/health` | `health_check` | Uvicorn |
