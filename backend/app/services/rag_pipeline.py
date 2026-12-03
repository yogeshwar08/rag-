"""
RAG Pipeline Coordinator (`backend/app/services/rag_pipeline.py`)

Why this file exists:
    Connects all individual RAG building blocks into two easy-to-follow workflows:
      1. Ingestion (`process_pdf_upload`):
         PDF Upload -> Validation -> pypdf Extraction -> Document Analysis
         -> LangChain Chunking -> Gemini Embeddings -> Vector Store + Portable Session
      2. Question Answering (`ask_question`):
         User Question -> Question Embedding -> Cosine Similarity Search
         -> Retrieved Context -> Gemini API -> Grounded Answer + Source Citations
"""

from pathlib import Path
from typing import List, Optional

from app.config import UPLOADS_DIR, settings
from app.schemas import (
    ChunkItem,
    DocumentAnalysis,
    DocumentSession,
    DocumentStatusResponse,
    EmbeddingSummary,
    QueryResponse,
    SourceCitation,
)
from app.services.chunking_service import chunk_extracted_pages
from app.services.document_analysis import analyze_document
from app.services.embedding_service import EmbeddingError, embed_texts
from app.services.gemini_service import NOT_FOUND_FALLBACK, generate_grounded_answer
from app.services.pdf_service import PDFExtractionError, extract_text_from_pdf_bytes
from app.services.retrieval_service import retrieve_relevant_chunks
from app.services.vector_store import VectorStore, VectorStoreError
from app.utils.file_utils import PDFValidationError, validate_pdf_upload


class NoDocumentLoadedError(RuntimeError):
    """Raised when a user asks a question before uploading a valid PDF."""


class RAGPipeline:
    """Manages document indexing locally and statelessly across serverless requests."""

    def __init__(self, uploads_dir: Path = UPLOADS_DIR, vector_store: Optional[VectorStore] = None) -> None:
        self.uploads_dir = uploads_dir
        self.vector_store = vector_store or VectorStore()
        self.reset_state()

    def reset_state(self) -> None:
        """Clear active document metadata and vector store before loading a replacement PDF."""
        self.status: str = "idle"
        self.error_message: Optional[str] = None
        self.analysis: Optional[DocumentAnalysis] = None
        self.chunks: List[ChunkItem] = []
        self.embedding_summary: Optional[EmbeddingSummary] = None
        self.document_session: Optional[DocumentSession] = None
        self.vector_store.clear()

    def process_pdf_upload(self, filename: str, file_bytes: bytes) -> DocumentStatusResponse:
        """
        Execute the full indexing pipeline on a user-uploaded PDF.
        Works completely in memory (and best-effort saves to `/tmp` or `uploads/`),
        so it succeeds on read-only Vercel Serverless containers.
        """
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

        self.reset_state()
        self.status = "processing"

        # Best-effort local archival for inspection; never fail if running on read-only FS
        try:
            self.uploads_dir.mkdir(parents=True, exist_ok=True)
            for old_file in self.uploads_dir.glob("*.pdf"):
                old_file.unlink(missing_ok=True)
            (self.uploads_dir / safe_name).write_bytes(file_bytes)
        except OSError:
            pass

        try:
            # Step 1: Extract text page-by-page using pypdf
            extraction = extract_text_from_pdf_bytes(
                file_bytes=file_bytes,
                original_filename=filename,
            )

            # Step 2: Compute real document statistics
            self.analysis = analyze_document(extraction)

            # Step 3: Split pages into overlapping chunks while preserving page numbers
            self.chunks = chunk_extracted_pages(extraction)
            if not self.chunks:
                raise PDFExtractionError("No non-empty text chunks could be created from this PDF.")

            # Step 4: Generate numerical embeddings using Gemini Embeddings
            embeddings = embed_texts([chunk.text for chunk in self.chunks])
            dimension = len(embeddings[0])

            # Step 5: Store vectors and export portable session for stateless Vercel queries
            self.vector_store.build_index(self.chunks, embeddings)
            self.document_session = self.vector_store.export_session()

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
            self.document_session = None
            self.vector_store.clear()
            raise

    def get_status(self, preview_limit: int = 30) -> DocumentStatusResponse:
        """Return current document status, stats, chunk previews, embedding details, and session."""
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
            document_session=self.document_session,
        )

    def ask_question(
        self,
        question: str,
        top_k: Optional[int] = None,
        document_session: Optional[DocumentSession] = None,
    ) -> QueryResponse:
        """
        Retrieve relevant chunks and generate a grounded answer via Gemini.

        If `document_session` is supplied (standard on Vercel Serverless), reconstructs
        a fresh `VectorStore` from that session so queries never depend on shared RAM.
        """
        if document_session is not None:
            active_store = VectorStore.from_session(document_session)
        elif self.vector_store.is_ready:
            active_store = self.vector_store
        else:
            raise NoDocumentLoadedError(
                "No PDF has been uploaded yet. Please upload a PDF document first."
            )

        retrieved_chunks = retrieve_relevant_chunks(
            question=question,
            vector_store=active_store,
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

        answer_text, model_used = generate_grounded_answer(
            question=question,
            retrieved_chunks=retrieved_chunks,
        )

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


rag_pipeline = RAGPipeline()
