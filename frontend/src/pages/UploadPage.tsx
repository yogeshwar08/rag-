import { ChangeEvent, DragEvent, useRef, useState } from 'react';
import { ArrowRight, CheckCircle2, FileText, Loader2, RefreshCw, UploadCloud } from 'lucide-react';
import StatusBanner from '../components/StatusBanner';
import { DocumentStatusResponse } from '../types';

interface UploadPageProps {
  docStatus: DocumentStatusResponse | null;
  maxFileSizeMb: number;
  isUploading: boolean;
  uploadError: string | null;
  onUploadFile: (file: File) => Promise<boolean>;
  onGoToChat: () => void;
  onGoToAnalysis: () => void;
}

export default function UploadPage({
  docStatus,
  maxFileSizeMb,
  isUploading,
  uploadError,
  onUploadFile,
  onGoToChat,
  onGoToAnalysis,
}: UploadPageProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [localError, setLocalError] = useState<string | null>(null);

  const handleFileChosen = async (file: File | undefined) => {
    if (!file) return;
    setLocalError(null);

    if (!file.name.toLowerCase().endsWith('.pdf')) {
      setLocalError('Unsupported file format. Please select a valid .pdf file.');
      return;
    }
    if (file.size === 0) {
      setLocalError('The selected file is empty (0 bytes).');
      return;
    }
    if (file.size > maxFileSizeMb * 1024 * 1024) {
      setLocalError(
        `File exceeds the ${maxFileSizeMb} MB upload limit (Vercel Free Serverless limit is 4.5 MB).`
      );
      return;
    }

    setSelectedFile(file);
    await onUploadFile(file);
  };

  const handleInputChange = async (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    await handleFileChosen(file);
    event.target.value = '';
  };

  const handleDrop = async (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setIsDragging(false);
    const file = event.dataTransfer.files?.[0];
    await handleFileChosen(file);
  };

  const activeError = localError || uploadError;
  const hasDoc = Boolean(docStatus?.has_document && docStatus.analysis);

  return (
    <div className="space-y-6 max-w-3xl">
      <div>
        <h2 className="text-2xl font-bold text-slate-900">Document Upload</h2>
        <p className="mt-1 text-sm text-slate-600">
          Upload a PDF document to extract text, generate chunks, compute Gemini embeddings, and
          build a cosine similarity vector index.
        </p>
      </div>

      {isUploading && (
        <StatusBanner
          variant="loading"
          title="Processing uploaded PDF..."
          message="Extracting pages with pypdf, splitting into chunks, and generating Gemini embeddings."
        />
      )}

      {!isUploading && activeError && (
        <StatusBanner variant="error" title="PDF upload failed" message={activeError} />
      )}

      {!isUploading && !activeError && hasDoc && docStatus?.analysis && (
        <StatusBanner
          variant="success"
          title="PDF processed and indexed"
          message={`"${docStatus.analysis.filename}" (${docStatus.analysis.file_size_display}) produced ${docStatus.total_chunks} chunks across ${docStatus.analysis.non_empty_pages} non-empty pages.`}
        />
      )}

      {/* Drag and Drop Upload Card */}
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setIsDragging(true);
        }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={handleDrop}
        className={`rounded-2xl border-2 border-dashed p-10 text-center transition-all bg-white ${
          isDragging
            ? 'border-indigo-500 bg-indigo-50/40'
            : 'border-slate-300 hover:border-indigo-400'
        }`}
      >
        <input
          ref={fileInputRef}
          type="file"
          accept=".pdf,application/pdf"
          onChange={handleInputChange}
          className="hidden"
          disabled={isUploading}
        />

        <div className="mx-auto w-14 h-14 rounded-2xl bg-indigo-50 text-indigo-600 flex items-center justify-center mb-4">
          {isUploading ? (
            <Loader2 className="w-7 h-7 animate-spin" />
          ) : (
            <UploadCloud className="w-7 h-7" />
          )}
        </div>

        <h3 className="text-base font-semibold text-slate-900">
          {hasDoc ? 'Drag and drop a new PDF to replace the current one' : 'Drag and drop your PDF here'}
        </h3>
        <p className="text-sm text-slate-500 mt-1">
          Text-based PDFs up to {maxFileSizeMb} MB. Scanned image-only PDFs require OCR and will be flagged honestly.
        </p>

        <div className="mt-5 flex justify-center">
          <button
            type="button"
            disabled={isUploading}
            onClick={() => fileInputRef.current?.click()}
            className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl bg-indigo-600 text-white text-sm font-semibold hover:bg-indigo-700 disabled:opacity-60 transition-colors shadow-sm"
          >
            {hasDoc ? <RefreshCw className="w-4 h-4" /> : <UploadCloud className="w-4 h-4" />}
            {isUploading ? 'Processing...' : hasDoc ? 'Replace Uploaded PDF' : 'Select PDF File'}
          </button>
        </div>

        {selectedFile && (
          <p className="mt-4 text-xs text-slate-500">
            Last selected: <span className="font-medium text-slate-700">{selectedFile.name}</span> (
            {(selectedFile.size / 1024).toFixed(1)} KB)
          </p>
        )}
      </div>

      {/* Uploaded Document Summary */}
      {hasDoc && docStatus?.analysis && (
        <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-6">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
            <div className="flex items-start gap-3">
              <div className="w-10 h-10 rounded-xl bg-emerald-50 text-emerald-600 flex items-center justify-center shrink-0">
                <FileText className="w-5 h-5" />
              </div>
              <div>
                <div className="flex items-center gap-2">
                  <h4 className="text-sm font-semibold text-slate-900">
                    {docStatus.analysis.filename}
                  </h4>
                  <span className="inline-flex items-center gap-1 text-[11px] font-semibold text-emerald-700 bg-emerald-50 px-2 py-0.5 rounded-full">
                    <CheckCircle2 className="w-3 h-3" />
                    Indexed
                  </span>
                </div>
                <p className="text-xs text-slate-500 mt-1">
                  Size: {docStatus.analysis.file_size_display} · Pages: {docStatus.analysis.total_pages} · Chunks:{' '}
                  {docStatus.total_chunks}
                </p>
              </div>
            </div>

            <div className="flex gap-2">
              <button
                type="button"
                onClick={onGoToAnalysis}
                className="px-3.5 py-2 rounded-xl border border-slate-200 text-xs font-semibold text-slate-700 hover:bg-slate-50"
              >
                View Analysis
              </button>
              <button
                type="button"
                onClick={onGoToChat}
                className="inline-flex items-center gap-1.5 px-4 py-2 rounded-xl bg-slate-900 text-white text-xs font-semibold hover:bg-slate-800"
              >
                Open RAG Chat
                <ArrowRight className="w-3.5 h-3.5" />
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
