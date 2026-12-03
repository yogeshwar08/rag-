import { useState } from 'react';
import { ChevronDown, ChevronUp, FileText } from 'lucide-react';
import { RetrievedChunk, SourceCitation } from '../types';

interface SourceCitationsProps {
  sources: SourceCitation[];
  retrievedChunks?: RetrievedChunk[];
}

export default function SourceCitations({ sources, retrievedChunks = [] }: SourceCitationsProps) {
  const [expandedIds, setExpandedIds] = useState<Record<string, boolean>>({});
  const [showAllRetrieved, setShowAllRetrieved] = useState(false);

  const itemsToShow = sources.length > 0 ? sources : [];

  const toggleChunk = (chunkId: string) => {
    setExpandedIds((prev) => ({ ...prev, [chunkId]: !prev[chunkId] }));
  };

  if (itemsToShow.length === 0 && retrievedChunks.length === 0) {
    return null;
  }

  return (
    <div className="mt-3 pt-3 border-t border-slate-100 space-y-2">
      {itemsToShow.length > 0 && (
        <div>
          <p className="text-xs font-semibold text-slate-600 uppercase tracking-wide mb-2">
            Sources ({itemsToShow.length})
          </p>
          <div className="space-y-2">
            {itemsToShow.map((src) => {
              const isOpen = Boolean(expandedIds[src.chunk_id]);
              return (
                <div
                  key={src.chunk_id}
                  className="rounded-lg border border-slate-200 bg-slate-50/70 overflow-hidden"
                >
                  <button
                    type="button"
                    onClick={() => toggleChunk(src.chunk_id)}
                    className="w-full px-3 py-2 flex items-center justify-between gap-2 text-left hover:bg-slate-100/70 transition-colors"
                  >
                    <div className="flex items-center gap-2 min-w-0">
                      <FileText className="w-3.5 h-3.5 text-indigo-600 shrink-0" />
                      <span className="text-xs font-semibold text-slate-800 truncate">
                        {src.source_filename} – Page {src.page_number}
                      </span>
                      <span className="text-[11px] font-mono text-slate-500 shrink-0">
                        ({src.chunk_id})
                      </span>
                    </div>
                    <div className="flex items-center gap-2 shrink-0">
                      <span className="text-[11px] font-medium text-indigo-700 bg-indigo-50 px-2 py-0.5 rounded-full">
                        Score: {src.similarity_score.toFixed(3)}
                      </span>
                      {isOpen ? (
                        <ChevronUp className="w-4 h-4 text-slate-400" />
                      ) : (
                        <ChevronDown className="w-4 h-4 text-slate-400" />
                      )}
                    </div>
                  </button>
                  {isOpen && (
                    <div className="px-3 pb-3 pt-1 border-t border-slate-200/70 bg-white">
                      <p className="text-xs text-slate-700 whitespace-pre-wrap leading-relaxed">
                        {src.text}
                      </p>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      )}

      {itemsToShow.length === 0 && retrievedChunks.length > 0 && (
        <div>
          <button
            type="button"
            onClick={() => setShowAllRetrieved((prev) => !prev)}
            className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-600 hover:text-indigo-700"
          >
            {showAllRetrieved ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
            {showAllRetrieved
              ? 'Hide searched PDF passages'
              : `Inspect ${retrievedChunks.length} retrieved PDF passages checked by similarity search`}
          </button>

          {showAllRetrieved && (
            <div className="mt-2 space-y-2">
              {retrievedChunks.map((chunk) => (
                <div
                  key={chunk.chunk_id}
                  className="rounded-lg border border-slate-200 bg-slate-50 p-3 text-xs"
                >
                  <div className="flex items-center justify-between font-semibold text-slate-700 mb-1">
                    <span>
                      {chunk.source_filename} – Page {chunk.page_number} ({chunk.chunk_id})
                    </span>
                    <span className="text-slate-500">Score: {chunk.similarity_score.toFixed(3)}</span>
                  </div>
                  <p className="text-slate-600 whitespace-pre-wrap leading-relaxed">{chunk.text}</p>
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
