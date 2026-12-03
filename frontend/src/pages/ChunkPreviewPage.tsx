import { Layers, UploadCloud } from 'lucide-react';
import { AppSection, DocumentStatusResponse } from '../types';

interface ChunkPreviewPageProps {
  docStatus: DocumentStatusResponse | null;
  onNavigate: (section: AppSection) => void;
}

export default function ChunkPreviewPage({ docStatus, onNavigate }: ChunkPreviewPageProps) {
  const chunks =
    docStatus?.document_session?.chunks && docStatus.document_session.chunks.length > 0
      ? docStatus.document_session.chunks.slice(0, 30)
      : docStatus?.chunks_preview || [];

  if (!docStatus?.has_document || chunks.length === 0) {
    return (
      <div className="bg-white rounded-2xl border border-slate-200 p-10 text-center max-w-xl">
        <Layers className="w-10 h-10 text-slate-400 mx-auto mb-3" />
        <h3 className="text-base font-semibold text-slate-900">No chunks generated yet</h3>
        <p className="text-sm text-slate-600 mt-1">
          Upload a PDF to split its extracted pages into overlapping chunks using LangChain
          RecursiveCharacterTextSplitter.
        </p>
        <button
          type="button"
          onClick={() => onNavigate('upload')}
          className="mt-5 inline-flex items-center gap-2 px-4 py-2.5 rounded-xl bg-indigo-600 text-white text-sm font-semibold hover:bg-indigo-700"
        >
          <UploadCloud className="w-4 h-4" />
          Upload a PDF
        </button>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-3">
        <div>
          <h2 className="text-2xl font-bold text-slate-900">Chunk Preview</h2>
          <p className="mt-1 text-sm text-slate-600">
            Showing {chunks.length} of {docStatus.total_chunks} generated chunks. Each chunk keeps
            its exact source page number.
          </p>
        </div>

        <div className="flex flex-wrap gap-2 text-xs">
          <span className="px-3 py-1.5 rounded-lg bg-white border border-slate-200 font-medium text-slate-700">
            Total Chunks: <strong>{docStatus.total_chunks}</strong>
          </span>
          <span className="px-3 py-1.5 rounded-lg bg-white border border-slate-200 font-medium text-slate-700">
            Chunk Size: <strong>{docStatus.chunk_size}</strong> chars
          </span>
          <span className="px-3 py-1.5 rounded-lg bg-white border border-slate-200 font-medium text-slate-700">
            Overlap: <strong>{docStatus.chunk_overlap}</strong> chars
          </span>
        </div>
      </div>

      {/* Beginner Tip */}
      <div className="rounded-xl bg-indigo-50/70 border border-indigo-100 px-4 py-3 text-xs text-indigo-900 leading-relaxed">
        <strong>Why chunking matters:</strong> Splitting long PDF pages into smaller passages lets
        embeddings capture focused topics, and overlap ({docStatus.chunk_overlap} chars) prevents
        sentences split at boundaries from losing context.
      </div>

      {/* Chunk Cards */}
      <div className="space-y-3">
        {chunks.map((chunk) => (
          <div
            key={chunk.chunk_id}
            className="bg-white rounded-2xl border border-slate-200 shadow-sm p-5"
          >
            <div className="flex flex-wrap items-center justify-between gap-2 mb-2.5">
              <div className="flex items-center gap-2">
                <span className="px-2.5 py-0.5 rounded-md bg-indigo-50 text-indigo-700 font-mono text-xs font-semibold">
                  {chunk.chunk_id}
                </span>
                <span className="text-xs font-medium text-slate-600">
                  {chunk.source_filename} · Page {chunk.page_number}
                </span>
              </div>
              <span className="text-xs text-slate-500 font-medium">
                {chunk.chunk_size} characters
              </span>
            </div>
            <p className="text-sm text-slate-700 whitespace-pre-wrap leading-relaxed">
              {chunk.text}
            </p>
          </div>
        ))}
      </div>
    </div>
  );
}
