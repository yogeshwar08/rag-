export type AppSection = 'dashboard' | 'upload' | 'analysis' | 'chunks' | 'chat';

export interface DocumentAnalysis {
  filename: string;
  file_size_bytes: number;
  file_size_display: string;
  total_pages: number;
  non_empty_pages: number;
  total_characters: number;
  total_words: number;
}

export interface ChunkItem {
  chunk_id: string;
  chunk_index: number;
  text: string;
  page_number: number;
  source_filename: string;
  chunk_size: number;
}

export interface EmbeddingSummary {
  model_name: string;
  embedded_chunks: number;
  embedding_dimension: number;
  status: string;
}

export interface DocumentSession {
  chunks: ChunkItem[];
  embeddings_b64: string;
  embedding_dimension: number;
}

export interface DocumentStatusResponse {
  has_document: boolean;
  status: 'idle' | 'processing' | 'ready' | 'error' | string;
  error_message: string | null;
  analysis: DocumentAnalysis | null;
  chunk_size: number;
  chunk_overlap: number;
  total_chunks: number;
  chunks_preview: ChunkItem[];
  embedding: EmbeddingSummary | null;
  document_session?: DocumentSession | null;
}

export interface RetrievedChunk {
  chunk_id: string;
  source_filename: string;
  page_number: number;
  similarity_score: number;
  text: string;
}

export interface SourceCitation {
  source_filename: string;
  page_number: number;
  chunk_id: string;
  similarity_score: number;
  text: string;
}

export interface QueryResponse {
  question: string;
  answer: string;
  sources: SourceCitation[];
  retrieved_chunks: RetrievedChunk[];
  model_used: string;
}

export interface HealthResponse {
  status: string;
  app_name: string;
  gemini_configured: boolean;
  gemini_model: string;
  embedding_model: string;
  max_file_size_mb: number;
  document_loaded: boolean;
}

export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant' | 'error';
  content: string;
  sources?: SourceCitation[];
  retrievedChunks?: RetrievedChunk[];
  modelUsed?: string;
  timestamp: string;
}
