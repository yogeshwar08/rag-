import { Cpu, Database, FileText, Hash, Type, UploadCloud } from 'lucide-react';
import { AppSection, DocumentStatusResponse } from '../types';

interface AnalysisPageProps {
  docStatus: DocumentStatusResponse | null;
  onNavigate: (section: AppSection) => void;
}

export default function AnalysisPage({ docStatus, onNavigate }: AnalysisPageProps) {
  if (!docStatus?.has_document || !docStatus.analysis) {
    return (
      <div className="bg-white rounded-2xl border border-slate-200 p-10 text-center max-w-xl">
        <FileText className="w-10 h-10 text-slate-400 mx-auto mb-3" />
        <h3 className="text-base font-semibold text-slate-900">No document analyzed yet</h3>
        <p className="text-sm text-slate-600 mt-1">
          Upload a PDF first to inspect its real page count, character count, word count, and
          FAISS embedding statistics.
        </p>
        <button
          type="button"
          onClick={() => onNavigate('upload')}
          className="mt-5 inline-flex items-center gap-2 px-4 py-2.5 rounded-xl bg-indigo-600 text-white text-sm font-semibold hover:bg-indigo-700"
        >
          <UploadCloud className="w-4 h-4" />
          Go to Document Upload
        </button>
      </div>
    );
  }

  const { analysis, embedding } = docStatus;

  const stats = [
    { label: 'Filename', value: analysis.filename, icon: FileText },
    { label: 'File Size', value: analysis.file_size_display, icon: Database },
    { label: 'Total Pages', value: String(analysis.total_pages), icon: Hash },
    { label: 'Non-Empty Pages', value: String(analysis.non_empty_pages), icon: Hash },
    {
      label: 'Extracted Characters',
      value: analysis.total_characters.toLocaleString(),
      icon: Type,
    },
    { label: 'Extracted Words', value: analysis.total_words.toLocaleString(), icon: Type },
  ];

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold text-slate-900">Document Analysis</h2>
        <p className="mt-1 text-sm text-slate-600">
          Real statistics computed directly from the extracted text of your uploaded PDF and its
          FAISS vector index.
        </p>
      </div>

      {/* Document Statistics Grid */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
        {stats.map((item) => {
          const Icon = item.icon;
          return (
            <div
              key={item.label}
              className="bg-white rounded-2xl border border-slate-200 shadow-sm p-5"
            >
              <div className="flex items-center justify-between text-xs font-medium text-slate-500">
                <span>{item.label}</span>
                <Icon className="w-4 h-4 text-indigo-600" />
              </div>
              <p className="mt-2 text-lg font-bold text-slate-900 break-words">{item.value}</p>
            </div>
          );
        })}
      </div>

      {/* Embedding & FAISS Card */}
      {embedding && (
        <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-6">
          <div className="flex items-center gap-2.5 mb-4">
            <Cpu className="w-5 h-5 text-indigo-600" />
            <h3 className="text-base font-semibold text-slate-900">
              Embedding &amp; FAISS Vector Index Summary
            </h3>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
            <div className="rounded-xl bg-slate-50 border border-slate-200 p-4">
              <p className="text-xs text-slate-500">Embedding Model</p>
              <p className="text-sm font-semibold text-slate-900 mt-1 break-all">
                {embedding.model_name}
              </p>
            </div>
            <div className="rounded-xl bg-slate-50 border border-slate-200 p-4">
              <p className="text-xs text-slate-500">Embedded Chunks</p>
              <p className="text-sm font-semibold text-slate-900 mt-1">
                {embedding.embedded_chunks} vectors
              </p>
            </div>
            <div className="rounded-xl bg-slate-50 border border-slate-200 p-4">
              <p className="text-xs text-slate-500">Embedding Dimension</p>
              <p className="text-sm font-semibold text-slate-900 mt-1">
                {embedding.embedding_dimension} dimensions
              </p>
            </div>
            <div className="rounded-xl bg-slate-50 border border-slate-200 p-4">
              <p className="text-xs text-slate-500">FAISS Index Status</p>
              <p className="text-sm font-semibold text-emerald-700 mt-1 capitalize">
                {embedding.status} (IndexFlatIP)
              </p>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
