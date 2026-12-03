import { useCallback, useEffect, useState } from 'react';
import Sidebar from './components/Sidebar';
import StatusBanner from './components/StatusBanner';
import AnalysisPage from './pages/AnalysisPage';
import ChatPage from './pages/ChatPage';
import ChunkPreviewPage from './pages/ChunkPreviewPage';
import DashboardPage from './pages/DashboardPage';
import UploadPage from './pages/UploadPage';
import { fetchDocumentStatus, fetchHealth, uploadPdf } from './services/api';
import { AppSection, ChatMessage, DocumentStatusResponse, HealthResponse } from './types';

const SESSION_STORAGE_KEY = 'pdf_chat_rag_doc_status_v1';

function loadSavedDocStatus(): DocumentStatusResponse | null {
  try {
    const raw = sessionStorage.getItem(SESSION_STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as DocumentStatusResponse;
    return parsed?.has_document ? parsed : null;
  } catch {
    return null;
  }
}

export default function App() {
  const [activeSection, setActiveSection] = useState<AppSection>('dashboard');
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [docStatus, setDocStatus] = useState<DocumentStatusResponse | null>(loadSavedDocStatus);
  const [backendError, setBackendError] = useState<string | null>(null);

  const [isUploading, setIsUploading] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);

  const loadInitialState = useCallback(async () => {
    try {
      const [healthData, statusData] = await Promise.all([
        fetchHealth(),
        fetchDocumentStatus(30),
      ]);
      setHealth(healthData);
      // Prefer backend status if a document is loaded in memory; otherwise keep browser session
      setDocStatus((prev) => (statusData.has_document ? statusData : prev || statusData));
      setBackendError(null);
    } catch (err) {
      setBackendError(
        err instanceof Error
          ? `Cannot reach FastAPI backend: ${err.message}.`
          : 'Cannot reach FastAPI backend.'
      );
    }
  }, []);

  useEffect(() => {
    loadInitialState();
  }, [loadInitialState]);

  const handleUploadFile = async (file: File): Promise<boolean> => {
    setIsUploading(true);
    setUploadError(null);
    try {
      const updatedStatus = await uploadPdf(file);
      setDocStatus(updatedStatus);
      try {
        sessionStorage.setItem(SESSION_STORAGE_KEY, JSON.stringify(updatedStatus));
      } catch {
        // Ignore sessionStorage quota issues for very large documents
      }
      setMessages([]);
      const healthData = await fetchHealth();
      setHealth(healthData);
      return true;
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Upload failed.';
      setUploadError(msg);
      return false;
    } finally {
      setIsUploading(false);
    }
  };

  const handleAddMessage = (msg: ChatMessage) => {
    setMessages((prev) => [...prev, msg]);
  };

  const maxFileSizeMb = health?.max_file_size_mb ?? 4;

  return (
    <div className="min-h-screen bg-slate-50 flex flex-col lg:flex-row">
      <Sidebar
        activeSection={activeSection}
        onSelectSection={setActiveSection}
        docStatus={docStatus}
        health={health}
      />

      <main className="flex-1 p-6 lg:p-10 overflow-y-auto">
        {backendError && (
          <div className="mb-6 max-w-3xl">
            <StatusBanner
              variant="error"
              title="Backend connection error"
              message={backendError}
            />
          </div>
        )}

        {activeSection === 'dashboard' && (
          <DashboardPage
            docStatus={docStatus}
            health={health}
            onNavigate={setActiveSection}
          />
        )}

        {activeSection === 'upload' && (
          <UploadPage
            docStatus={docStatus}
            maxFileSizeMb={maxFileSizeMb}
            isUploading={isUploading}
            uploadError={uploadError}
            onUploadFile={handleUploadFile}
            onGoToChat={() => setActiveSection('chat')}
            onGoToAnalysis={() => setActiveSection('analysis')}
          />
        )}

        {activeSection === 'analysis' && (
          <AnalysisPage docStatus={docStatus} onNavigate={setActiveSection} />
        )}

        {activeSection === 'chunks' && (
          <ChunkPreviewPage docStatus={docStatus} onNavigate={setActiveSection} />
        )}

        {activeSection === 'chat' && (
          <ChatPage
            docStatus={docStatus}
            health={health}
            messages={messages}
            onAddMessage={handleAddMessage}
            onNavigate={setActiveSection}
          />
        )}
      </main>
    </div>
  );
}
