import {
  ArrowRight,
  CheckCircle2,
  Cpu,
  Database,
  FileSearch,
  FileText,
  Layers,
  MessageSquare,
  Sparkles,
  UploadCloud,
} from 'lucide-react';
import StatusBanner from '../components/StatusBanner';
import { AppSection, DocumentStatusResponse, HealthResponse } from '../types';

interface DashboardPageProps {
  docStatus: DocumentStatusResponse | null;
  health: HealthResponse | null;
  onNavigate: (section: AppSection) => void;
}

const PIPELINE_STEPS = [
  { title: '1. PDF Upload', detail: 'Validate & save PDF (up to 25 MB)', icon: UploadCloud },
  { title: '2. Text Extraction', detail: 'PyMuPDF reads selectable page text', icon: FileSearch },
  { title: '3. Text Chunking', detail: 'LangChain splits text with overlap', icon: Layers },
  { title: '4. Embeddings & FAISS', detail: 'all-MiniLM-L6-v2 + IndexFlatIP', icon: Database },
  { title: '5. Grounded Gemini Q&A', detail: 'Top-k passages sent to Gemini', icon: Sparkles },
];

export default function DashboardPage({ docStatus, health, onNavigate }: DashboardPageProps) {
  const hasDoc = Boolean(docStatus?.has_document && docStatus.analysis);

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold text-slate-900">
          PDF Chat – RAG Question Answering Assistant
        </h2>
        <p className="mt-1 text-sm text-slate-600">
          Upload your own PDF document, inspect every fundamental RAG stage, and ask questions
          with verifiable page citations.
        </p>
      </div>

      {health && !health.gemini_configured && (
        <StatusBanner
          variant="warning"
          title="Gemini API key not configured yet"
          message="You can upload PDFs, inspect chunks, and test FAISS embeddings right now. To generate answers in RAG Chat, copy backend/.env.example to backend/.env, set GEMINI_API_KEY, and restart the backend."
        />
      )}

      {/* Active Document Status Card */}
      <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-6">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
          <div className="flex items-start gap-4">
            <div
              className={`w-12 h-12 rounded-xl flex items-center justify-center shrink-0 ${
                hasDoc ? 'bg-emerald-50 text-emerald-600' : 'bg-indigo-50 text-indigo-600'
              }`}
            >
              <FileText className="w-6 h-6" />
            </div>
            <div>
              <h3 className="text-base font-semibold text-slate-900">
                {hasDoc && docStatus?.analysis
                  ? docStatus.analysis.filename
                  : 'No PDF uploaded yet'}
              </h3>
              <p className="text-sm text-slate-600 mt-0.5">
                {hasDoc && docStatus?.analysis
                  ? `${docStatus.analysis.file_size_display} · ${docStatus.analysis.total_pages} pages (${docStatus.analysis.non_empty_pages} with text) · ${docStatus.total_chunks} chunks indexed in FAISS`
                  : 'Start by uploading a text-based PDF document (up to 25 MB).'}
              </p>
            </div>
          </div>

          <div className="flex flex-wrap gap-2.5">
            <button
              type="button"
              onClick={() => onNavigate('upload')}
              className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl bg-indigo-600 text-white text-sm font-semibold hover:bg-indigo-700 transition-colors shadow-sm"
            >
              <UploadCloud className="w-4 h-4" />
              {hasDoc ? 'Replace PDF' : 'Upload PDF'}
            </button>
            {hasDoc && (
              <button
                type="button"
                onClick={() => onNavigate('chat')}
                className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl bg-slate-900 text-white text-sm font-semibold hover:bg-slate-800 transition-colors"
              >
                <MessageSquare className="w-4 h-4" />
                Ask Questions
                <ArrowRight className="w-4 h-4" />
              </button>
            )}
          </div>
        </div>
      </div>

      {/* Pipeline Overview */}
      <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-6">
        <div className="flex items-center justify-between mb-4">
          <h3 className="text-base font-semibold text-slate-900">Fundamental RAG Pipeline</h3>
          <span className="text-xs font-medium text-slate-500 flex items-center gap-1.5">
            <Cpu className="w-3.5 h-3.5" />
            {health?.embedding_model || 'sentence-transformers/all-MiniLM-L6-v2'}
          </span>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-5 gap-3">
          {PIPELINE_STEPS.map((step) => {
            const Icon = step.icon;
            return (
              <div
                key={step.title}
                className="rounded-xl border border-slate-200 bg-slate-50/70 p-4 flex flex-col justify-between"
              >
                <div>
                  <div className="flex items-center justify-between mb-2.5">
                    <div className="w-8 h-8 rounded-lg bg-white border border-slate-200 flex items-center justify-center text-indigo-600">
                      <Icon className="w-4 h-4" />
                    </div>
                    {hasDoc && <CheckCircle2 className="w-4 h-4 text-emerald-500" />}
                  </div>
                  <p className="text-sm font-semibold text-slate-900">{step.title}</p>
                  <p className="text-xs text-slate-600 mt-1 leading-relaxed">{step.detail}</p>
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Quick Navigation Cards */}
      {hasDoc && docStatus && (
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          <button
            type="button"
            onClick={() => onNavigate('analysis')}
            className="text-left bg-white rounded-2xl border border-slate-200 p-5 hover:border-indigo-300 hover:shadow-sm transition-all"
          >
            <p className="text-xs font-semibold text-indigo-600 uppercase tracking-wide">
              Document Analysis
            </p>
            <p className="text-xl font-bold text-slate-900 mt-1">
              {docStatus.analysis?.total_words.toLocaleString()} words
            </p>
            <p className="text-xs text-slate-500 mt-1">
              View character counts, page coverage & FAISS embedding dimension.
            </p>
          </button>

          <button
            type="button"
            onClick={() => onNavigate('chunks')}
            className="text-left bg-white rounded-2xl border border-slate-200 p-5 hover:border-indigo-300 hover:shadow-sm transition-all"
          >
            <p className="text-xs font-semibold text-indigo-600 uppercase tracking-wide">
              Chunk Preview
            </p>
            <p className="text-xl font-bold text-slate-900 mt-1">
              {docStatus.total_chunks} chunks
            </p>
            <p className="text-xs text-slate-500 mt-1">
              Chunk size {docStatus.chunk_size} · Overlap {docStatus.chunk_overlap} characters.
            </p>
          </button>

          <button
            type="button"
            onClick={() => onNavigate('chat')}
            className="text-left bg-white rounded-2xl border border-slate-200 p-5 hover:border-indigo-300 hover:shadow-sm transition-all"
          >
            <p className="text-xs font-semibold text-indigo-600 uppercase tracking-wide">
              RAG Chat
            </p>
            <p className="text-xl font-bold text-slate-900 mt-1">Ready for Q&A</p>
            <p className="text-xs text-slate-500 mt-1">
              Ask questions grounded strictly in retrieved PDF passages.
            </p>
          </button>
        </div>
      )}
    </div>
  );
}
