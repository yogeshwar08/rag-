import {
  BarChart3,
  BookOpen,
  CheckCircle2,
  FileText,
  Layers,
  LayoutDashboard,
  MessageSquare,
  UploadCloud,
} from 'lucide-react';
import { AppSection, DocumentStatusResponse, HealthResponse } from '../types';

interface SidebarProps {
  activeSection: AppSection;
  onSelectSection: (section: AppSection) => void;
  docStatus: DocumentStatusResponse | null;
  health: HealthResponse | null;
}

const NAV_ITEMS: Array<{
  id: AppSection;
  label: string;
  description: string;
  icon: typeof LayoutDashboard;
}> = [
  { id: 'dashboard', label: 'Dashboard', description: 'Pipeline overview', icon: LayoutDashboard },
  { id: 'upload', label: 'Document Upload', description: 'Upload or replace PDF', icon: UploadCloud },
  { id: 'analysis', label: 'Document Analysis', description: 'Pages & vector stats', icon: BarChart3 },
  { id: 'chunks', label: 'Chunk Preview', description: 'Inspect text splits', icon: Layers },
  { id: 'chat', label: 'RAG Chat', description: 'Ask PDF questions', icon: MessageSquare },
];

export default function Sidebar({
  activeSection,
  onSelectSection,
  docStatus,
  health,
}: SidebarProps) {
  const hasDoc = Boolean(docStatus?.has_document && docStatus.analysis);

  return (
    <aside className="w-full lg:w-72 shrink-0 bg-white border-b lg:border-b-0 lg:border-r border-slate-200 flex flex-col justify-between">
      <div>
        {/* Brand Header */}
        <div className="px-6 py-5 border-b border-slate-100">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-xl bg-indigo-600 text-white flex items-center justify-center shadow-sm">
              <BookOpen className="w-5 h-5" />
            </div>
            <div>
              <h1 className="text-base font-bold text-slate-900 leading-tight">PDF Chat</h1>
              <p className="text-xs text-slate-500">RAG Question Answering Assistant</p>
            </div>
          </div>
        </div>

        {/* Navigation Links */}
        <nav className="p-4 space-y-1.5" aria-label="Main sections">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const isActive = activeSection === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => onSelectSection(item.id)}
                className={`w-full flex items-center gap-3 px-3.5 py-2.5 rounded-xl text-left transition-all ${
                  isActive
                    ? 'bg-indigo-50 text-indigo-700 ring-1 ring-indigo-200 shadow-sm'
                    : 'text-slate-700 hover:bg-slate-50 hover:text-slate-900'
                }`}
              >
                <Icon
                  className={`w-4.5 h-4.5 shrink-0 ${
                    isActive ? 'text-indigo-600' : 'text-slate-400'
                  }`}
                />
                <div className="min-w-0">
                  <div className="text-sm font-semibold truncate">{item.label}</div>
                  <div className="text-[11px] text-slate-500 truncate">{item.description}</div>
                </div>
              </button>
            );
          })}
        </nav>
      </div>

      {/* Bottom Active Document & Backend Status Card */}
      <div className="p-4 border-t border-slate-100 space-y-3 bg-slate-50/60">
        <div className="rounded-xl bg-white border border-slate-200 p-3.5">
          <div className="flex items-center justify-between text-xs font-medium text-slate-500 mb-1.5">
            <span>Active PDF</span>
            {hasDoc ? (
              <span className="inline-flex items-center gap-1 text-emerald-700 bg-emerald-50 px-2 py-0.5 rounded-full font-semibold">
                <CheckCircle2 className="w-3 h-3" />
                Ready
              </span>
            ) : (
              <span className="text-slate-500 bg-slate-100 px-2 py-0.5 rounded-full">
                None
              </span>
            )}
          </div>
          {hasDoc && docStatus?.analysis ? (
            <div className="flex items-start gap-2">
              <FileText className="w-4 h-4 text-indigo-600 shrink-0 mt-0.5" />
              <div className="min-w-0">
                <p className="text-xs font-semibold text-slate-800 truncate" title={docStatus.analysis.filename}>
                  {docStatus.analysis.filename}
                </p>
                <p className="text-[11px] text-slate-500 mt-0.5">
                  {docStatus.analysis.total_pages} pages · {docStatus.total_chunks} chunks
                </p>
              </div>
            </div>
          ) : (
            <p className="text-xs text-slate-500">Upload a PDF to start asking questions.</p>
          )}
        </div>

        <div className="flex items-center justify-between px-1 text-[11px] text-slate-500">
          <span>Gemini API</span>
          <span
            className={`font-semibold ${
              health?.gemini_configured ? 'text-emerald-600' : 'text-amber-600'
            }`}
          >
            {health ? (health.gemini_configured ? health.gemini_model : 'Key not set') : 'Checking...'}
          </span>
        </div>
      </div>
    </aside>
  );
}
