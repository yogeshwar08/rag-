"""
RAG Pipeline Coordinator (`backend/app/services/rag_pipeline.py`)

Why this file exists:
    Connects all individual RAG building blocks into two easy-to-follow workflows:
      1. Ingestion (`process_pdf_upload`):
         PDF Upload -> Validation -> PyMuPDF Extraction -> Document Analysis
         -> LangChain Chunking -> Sentence Transformers Embeddings -> FAISS Index
      2. Question Answering (`ask_question`):
         User Question -> Question Embedding -> FAISS Similarity Search
         -> Retrieved Context -> Gemini API -> Grounded Answer + Source Citations
"""

from pathlib import Path
from typing import List, Optional

from app.config import UPLOADS_DIR, settings
from app.schemas import (
    ChunkItem,
    DocumentAnalysis,
    DocumentStatusResponse,
    EmbeddingSummary,
    QueryResponse,
    SourceCitation,
)
from app.services.chunking_service import chunk_extracted_pages
from app.services.document_analysis import analyze_document
from app.services.embedding_service import EmbeddingError, embed_texts
from app.services.gemini_service import (
    NOT_FOUND_FALLBACK,
    GeminiServiceError,
    generate_grounded_answer,
)
from app.services.pdf_service import PDFExtractionError, extract_text_from_pdf
from app.services.retrieval_service import retrieve_relevant_chunks
from app.services.vector_store import FaissVectorStore, VectorStoreError
from app.utils.file_utils import PDFValidationError, validate_pdf_upload


class NoDocumentLoadedError(RuntimeError):
    """Raised when a user asks a question before uploading a valid PDF."""


class RAGPipeline:
    """Manages the active PDF document, chunks, and FAISS index for the session."""

    def __init__(self, uploads_dir: Path = UPLOADS_DIR, vector_store: Optional[FaissVectorStore] = None) -> None:
        self.uploads_dir = uploads_dir
        self.vector_store = vector_store or FaissVectorStore()
        self.reset_state()

    def reset_state(self) -> None:
        """Clear active document metadata and FAISS index before loading a replacement PDF."""
        self.status: str = "idle"
        self.error_message: Optional[str] = None
        self.analysis: Optional[DocumentAnalysis] = None
        self.chunks: List[ChunkItem] = []
        self.embedding_summary: Optional[EmbeddingSummary] = None
        self.vector_store.clear()

    def process_pdf_upload(self, filename: str, file_bytes: bytes) -> DocumentStatusResponse:
        """
        Execute the full indexing pipeline on a user-uploaded PDF.

        Input:
            filename: Uploaded file's original name.
            file_bytes: Raw binary content of the uploaded PDF.

        Output:
            DocumentStatusResponse containing analysis, chunk previews, and embedding summary.
        """
        # Step 1: Validate extension, non-empty content, and max upload size
        try:
            safe_name = validate_pdf_upload(
                filename=filename,
                file_bytes=file_bytes,
                max_size_bytes=settings.max_file_size_bytes,
            )
        except PDFValidationError as exc:
            self.status = "error"
            self.error_message = str(exc)
            raise

        # Reset previous document so replacing a PDF never mixes chunks from two files
        self.reset_state()
        self.status = "processing"

        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        saved_path = self.uploads_dir / safe_name

        try:
            # Remove older uploaded PDFs in uploads/ to keep workspace tidy
            for old_file in self.uploads_dir.glob("*.pdf"):
                old_file.unlink(missing_ok=True)

            saved_path.write_bytes(file_bytes)

            # Step 2: Extract text page-by-page using PyMuPDF
            extraction = extract_text_from_pdf(
                file_path=saved_path,
                original_filename=filename,
                file_size_bytes=len(file_bytes),
            )

            # Step 3: Compute real document statistics
            self.analysis = analyze_document(extraction)

            # Step 4: Split pages into overlapping chunks while preserving page numbers
            self.chunks = chunk_extracted_pages(extraction)
            if not self.chunks:
                raise PDFExtractionError("No non-empty text chunks could be created from this PDF.")

            # Step 5: Generate numerical embeddings using Sentence Transformers
            embeddings = embed_texts([chunk.text for chunk in self.chunks])
            dimension = int(embeddings.shape[1])

            # Step 6: Store vectors and chunk metadata inside FAISS
            self.vector_store.build_index(self.chunks, embeddings)

            self.embedding_summary = EmbeddingSummary(
                model_name=settings.embedding_model,
                embedded_chunks=len(self.chunks),
                embedding_dimension=dimension,
                status="ready",
            )
            self.status = "ready"
            self.error_message = None
            return self.get_status()

        except (PDFExtractionError, EmbeddingError, VectorStoreError, ValueError) as exc:
            self.status = "error"
            self.error_message = str(exc)
            self.analysis = None
            self.chunks = []
            self.embedding_summary = None
            self.vector_store.clear()
            raise

    def get_status(self, preview_limit: int = 20) -> DocumentStatusResponse:
        """Return current document status, stats, chunk previews, and embedding details."""
        return DocumentStatusResponse(
            has_document=self.vector_store.is_ready and self.analysis is not None,
            status=self.status,
            error_message=self.error_message,
            analysis=self.analysis,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            total_chunks=len(self.chunks),
            chunks_preview=self.chunks[:preview_limit],
            embedding=self.embedding_summary,
        )

    def ask_question(self, question: str, top_k: Optional[int] = None) -> QueryResponse:
        """
        Retrieve relevant chunks from FAISS and generate a grounded answer via Gemini.

        Input:
            question: Natural-language question from the user.
            top_k: Optional override for how many chunks to retrieve (default 4).

        Output:
            QueryResponse containing the answer, citations, and retrieved chunks.
        """
        if not self.vector_store.is_ready:
            raise NoDocumentLoadedError(
                "No PDF has been uploaded yet. Please upload a PDF document first."
            )

        # Step 1 & 2: Embed the question and search FAISS for top_k similar chunks
        retrieved_chunks = retrieve_relevant_chunks(
            question=question,
            vector_store=self.vector_store,
            top_k=top_k,
        )

        if not retrieved_chunks:
            return QueryResponse(
                question=question.strip(),
                answer=NOT_FOUND_FALLBACK,
                sources=[],
                retrieved_chunks=[],
                model_used=settings.gemini_model,
            )

        # Step 3: Send retrieved chunks + question to Gemini
        answer_text, model_used = generate_grounded_answer(
            question=question,
            retrieved_chunks=retrieved_chunks,
        )

        # Only attach citations if Gemini actually found an answer in the passages
        sources: List[SourceCitation] = []
        if answer_text.strip() != NOT_FOUND_FALLBACK:
            sources = [
                SourceCitation(
                    source_filename=chunk.source_filename,
                    page_number=chunk.page_number,
                    chunk_id=chunk.chunk_id,
                    similarity_score=chunk.similarity_score,
                    text=chunk.text,
                )
                for chunk in retrieved_chunks
            ]

        return QueryResponse(
            question=question.strip(),
            answer=answer_text,
            sources=sources,
            retrieved_chunks=retrieved_chunks,
            model_used=model_used,
        )


# Single shared pipeline instance used by FastAPI routes
rag_pipeline = RAGPipeline()
