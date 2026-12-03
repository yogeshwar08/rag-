import { FormEvent, useState } from 'react';
import { Bot, Loader2, MessageSquare, Send, UploadCloud, User } from 'lucide-react';
import SourceCitations from '../components/SourceCitations';
import StatusBanner from '../components/StatusBanner';
import { askPdfQuestion } from '../services/api';
import { AppSection, ChatMessage, DocumentStatusResponse, HealthResponse } from '../types';

interface ChatPageProps {
  docStatus: DocumentStatusResponse | null;
  health: HealthResponse | null;
  messages: ChatMessage[];
  onAddMessage: (msg: ChatMessage) => void;
  onNavigate: (section: AppSection) => void;
}

export default function ChatPage({
  docStatus,
  health,
  messages,
  onAddMessage,
  onNavigate,
}: ChatPageProps) {
  const [question, setQuestion] = useState('');
  const [topK, setTopK] = useState(4);
  const [isAsking, setIsAsking] = useState(false);

  const hasDoc = Boolean(docStatus?.has_document && docStatus.analysis);

  const handleSubmit = async (event: FormEvent) => {
    event.preventDefault();
    const trimmed = question.trim();
    if (!trimmed || isAsking) return;

    const userMsg: ChatMessage = {
      id: `user-${Date.now()}`,
      role: 'user',
      content: trimmed,
      timestamp: new Date().toLocaleTimeString(),
    };
    onAddMessage(userMsg);
    setQuestion('');
    setIsAsking(true);

    try {
      const result = await askPdfQuestion(trimmed, topK, docStatus?.document_session);
      onAddMessage({
        id: `assistant-${Date.now()}`,
        role: 'assistant',
        content: result.answer,
        sources: result.sources,
        retrievedChunks: result.retrieved_chunks,
        modelUsed: result.model_used,
        timestamp: new Date().toLocaleTimeString(),
      });
    } catch (err) {
      const errorMessage = err instanceof Error ? err.message : 'Failed to answer question.';
      onAddMessage({
        id: `error-${Date.now()}`,
        role: 'error',
        content: errorMessage,
        timestamp: new Date().toLocaleTimeString(),
      });
    } finally {
      setIsAsking(false);
    }
  };

  if (!hasDoc) {
    return (
      <div className="bg-white rounded-2xl border border-slate-200 p-10 text-center max-w-xl">
        <MessageSquare className="w-10 h-10 text-slate-400 mx-auto mb-3" />
        <h3 className="text-base font-semibold text-slate-900">Upload a PDF to start chatting</h3>
        <p className="text-sm text-slate-600 mt-1">
          The chatbot retrieves answers directly from your uploaded PDF using cosine similarity
          search and Google Gemini.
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
    <div className="flex flex-col h-[calc(100vh-5rem)] max-w-4xl">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 mb-4">
        <div>
          <h2 className="text-2xl font-bold text-slate-900">RAG Chat</h2>
          <p className="text-xs text-slate-600 mt-0.5">
            Asking questions about <strong>{docStatus?.analysis?.filename}</strong> (
            {docStatus?.total_chunks} indexed chunks)
          </p>
        </div>

        <label className="inline-flex items-center gap-2 text-xs font-medium text-slate-700 bg-white border border-slate-200 rounded-xl px-3 py-2">
          <span>Top-K Chunks:</span>
          <select
            value={topK}
            onChange={(e) => setTopK(Number(e.target.value))}
            className="bg-transparent font-semibold text-indigo-700 focus:outline-none"
          >
            {[2, 3, 4, 5, 6].map((val) => (
              <option key={val} value={val}>
                {val}
              </option>
            ))}
          </select>
        </label>
      </div>

      {health && !health.gemini_configured && (
        <div className="mb-4">
          <StatusBanner
            variant="warning"
            title="GEMINI_API_KEY is not configured"
            message="Set GEMINI_API_KEY in Vercel Environment Variables (or backend/.env locally) before sending a question."
          />
        </div>
      )}

      {/* Conversation Feed */}
      <div className="flex-1 overflow-y-auto bg-white rounded-2xl border border-slate-200 shadow-sm p-5 space-y-5">
        {messages.length === 0 ? (
          <div className="h-full flex flex-col items-center justify-center text-center px-4 py-12">
            <div className="w-12 h-12 rounded-2xl bg-indigo-50 text-indigo-600 flex items-center justify-center mb-3">
              <Bot className="w-6 h-6" />
            </div>
            <h3 className="text-sm font-semibold text-slate-900">
              Ask a question about {docStatus?.analysis?.filename}
            </h3>
            <p className="text-xs text-slate-500 max-w-md mt-1 leading-relaxed">
              Your question is embedded with Gemini Embeddings, matched against your document chunks
              via cosine similarity, and answered by Gemini using only the retrieved PDF passages.
            </p>
          </div>
        ) : (
          messages.map((msg) => (
            <div key={msg.id} className="flex items-start gap-3">
              <div
                className={`w-8 h-8 rounded-lg flex items-center justify-center shrink-0 mt-0.5 ${
                  msg.role === 'user'
                    ? 'bg-slate-900 text-white'
                    : msg.role === 'error'
                      ? 'bg-rose-100 text-rose-700'
                      : 'bg-indigo-600 text-white'
                }`}
              >
                {msg.role === 'user' ? <User className="w-4 h-4" /> : <Bot className="w-4 h-4" />}
              </div>

              <div
                className={`flex-1 rounded-2xl px-4 py-3 text-sm ${
                  msg.role === 'user'
                    ? 'bg-slate-100 text-slate-900'
                    : msg.role === 'error'
                      ? 'bg-rose-50 border border-rose-200 text-rose-900'
                      : 'bg-white border border-slate-200 text-slate-800'
                }`}
              >
                <div className="flex items-center justify-between gap-2 mb-1">
                  <span className="text-xs font-semibold text-slate-700">
                    {msg.role === 'user'
                      ? 'You'
                      : msg.role === 'error'
                        ? 'Error'
                        : `Assistant (${msg.modelUsed || 'Gemini'})`}
                  </span>
                  <span className="text-[11px] text-slate-400">{msg.timestamp}</span>
                </div>

                <p className="whitespace-pre-wrap leading-relaxed">{msg.content}</p>

                {msg.role === 'assistant' && (
                  <SourceCitations
                    sources={msg.sources || []}
                    retrievedChunks={msg.retrievedChunks || []}
                  />
                )}
              </div>
            </div>
          ))
        )}

        {isAsking && (
          <div className="flex items-center gap-2.5 text-xs text-indigo-700 bg-indigo-50 border border-indigo-100 rounded-xl px-4 py-3">
            <Loader2 className="w-4 h-4 animate-spin" />
            <span>Searching vector index for relevant chunks and generating grounded answer with Gemini...</span>
          </div>
        )}
      </div>

      {/* Question Input Form */}
      <form onSubmit={handleSubmit} className="mt-4 flex gap-2.5">
        <input
          type="text"
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          placeholder="Ask a question based on the uploaded PDF..."
          disabled={isAsking}
          className="flex-1 rounded-xl border border-slate-300 bg-white px-4 py-3 text-sm text-slate-900 placeholder:text-slate-400 focus:outline-none focus:ring-2 focus:ring-indigo-500 focus:border-indigo-500"
        />
        <button
          type="submit"
          disabled={isAsking || !question.trim()}
          className="inline-flex items-center gap-2 px-5 py-3 rounded-xl bg-indigo-600 text-white text-sm font-semibold hover:bg-indigo-700 disabled:opacity-50 transition-colors shadow-sm"
        >
          {isAsking ? <Loader2 className="w-4 h-4 animate-spin" /> : <Send className="w-4 h-4" />}
          Send
        </button>
      </form>
    </div>
  );
}
