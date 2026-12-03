"""
Pydantic Data Schemas (`backend/app/schemas.py`)

Why this file exists:
    Defines the exact shape of inputs and outputs across every stage of the RAG pipeline
    and FastAPI HTTP endpoints. Using Pydantic ensures automatic request validation
    and predictable JSON responses for the React frontend.
"""

from typing import List, Optional

from pydantic import BaseModel, Field


class ExtractedPage(BaseModel):
    """Represents selectable text extracted from one single PDF page."""

    page_number: int = Field(..., ge=1, description="1-based page number from the PDF.")
    text: str = Field(..., description="Cleaned text extracted from this page.")
    filename: str = Field(..., description="Original uploaded PDF filename.")


class PDFExtractionResult(BaseModel):
    """Output returned by the PDF extraction service."""

    filename: str
    file_size_bytes: int
    total_pages: int
    non_empty_pages: int
    pages: List[ExtractedPage]


class DocumentAnalysis(BaseModel):
    """Basic real statistics calculated from the uploaded PDF."""

    filename: str
    file_size_bytes: int
    file_size_display: str
    total_pages: int
    non_empty_pages: int
    total_characters: int
    total_words: int


class ChunkItem(BaseModel):
    """One text chunk along with metadata linking it back to its source page."""

    chunk_id: str
    chunk_index: int
    text: str
    page_number: int
    source_filename: str
    chunk_size: int


class EmbeddingSummary(BaseModel):
    """Metadata describing the generated embedding vectors and vector index status."""

    model_name: str
    embedded_chunks: int
    embedding_dimension: int
    status: str


class DocumentSession(BaseModel):
    """
    Portable, stateless index snapshot returned on PDF upload and sent back on /query.

    Why this exists:
        Vercel Serverless Functions do not share RAM or `/tmp` across separate requests.
        Packing the chunks and compact base64 float32 embeddings into `DocumentSession`
        allows `/api/query` to reconstruct the vector store in milliseconds on any
        serverless instance with zero external database required.
    """

    chunks: List[ChunkItem]
    embeddings_b64: str
    embedding_dimension: int


class DocumentStatusResponse(BaseModel):
    """Current state of the uploaded PDF and indexing pipeline."""

    has_document: bool
    status: str  # e.g., "idle", "processing", "ready", "error"
    error_message: Optional[str] = None
    analysis: Optional[DocumentAnalysis] = None
    chunk_size: int
    chunk_overlap: int
    total_chunks: int = 0
    chunks_preview: List[ChunkItem] = Field(default_factory=list)
    embedding: Optional[EmbeddingSummary] = None
    document_session: Optional[DocumentSession] = None


class QueryRequest(BaseModel):
    """Request body sent by the frontend when the user asks a question."""

    question: str = Field(..., min_length=1, max_length=2000, description="User question about the PDF.")
    top_k: Optional[int] = Field(default=None, ge=1, le=10, description="How many chunks to retrieve.")
    document_session: Optional[DocumentSession] = Field(
        default=None,
        description="Portable index snapshot for stateless serverless deployments like Vercel.",
    )


class RetrievedChunk(BaseModel):
    """One retrieved chunk along with its cosine similarity score."""

    chunk_id: str
    source_filename: str
    page_number: int
    similarity_score: float
    text: str


class SourceCitation(BaseModel):
    """Citation shown below the AI answer so users can verify the source page and text."""

    source_filename: str
    page_number: int
    chunk_id: str
    similarity_score: float
    text: str


class QueryResponse(BaseModel):
    """Response returned by POST /query containing the grounded answer and sources."""

    question: str
    answer: str
    sources: List[SourceCitation]
    retrieved_chunks: List[RetrievedChunk]
    model_used: str


class HealthResponse(BaseModel):
    """Response returned by GET /health to verify backend and Gemini configuration."""

    status: str
    app_name: str
    gemini_configured: bool
    gemini_model: str
    embedding_model: str
    max_file_size_mb: int
    document_loaded: bool
