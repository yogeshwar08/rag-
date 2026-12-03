import { DocumentSession, DocumentStatusResponse, HealthResponse, QueryResponse } from '../types';

const API_BASE = (import.meta.env.VITE_API_URL || '/api').replace(/\/+$/, '');

async function parseErrorMessage(response: Response): Promise<string> {
  if (response.status === 413) {
    return 'PDF exceeds Vercel Serverless 4.5 MB request size limit. Please upload a smaller PDF (under 4 MB).';
  }
  try {
    const data = await response.json();
    if (typeof data?.detail === 'string') {
      return data.detail;
    }
    if (Array.isArray(data?.detail) && data.detail[0]?.msg) {
      return data.detail[0].msg;
    }
  } catch {
    // Fall back to HTTP status text if response is not JSON
  }
  return `Request failed (${response.status} ${response.statusText})`;
}

export async function fetchHealth(): Promise<HealthResponse> {
  const response = await fetch(`${API_BASE}/health`);
  if (!response.ok) {
    throw new Error(await parseErrorMessage(response));
  }
  return response.json();
}

export async function fetchDocumentStatus(previewLimit = 30): Promise<DocumentStatusResponse> {
  const response = await fetch(`${API_BASE}/documents/status?preview_limit=${previewLimit}`);
  if (!response.ok) {
    throw new Error(await parseErrorMessage(response));
  }
  return response.json();
}

export async function uploadPdf(file: File): Promise<DocumentStatusResponse> {
  const formData = new FormData();
  formData.append('file', file);

  const response = await fetch(`${API_BASE}/documents/upload`, {
    method: 'POST',
    body: formData,
  });

  if (!response.ok) {
    throw new Error(await parseErrorMessage(response));
  }
  return response.json();
}

export async function askPdfQuestion(
  question: string,
  topK = 4,
  documentSession?: DocumentSession | null
): Promise<QueryResponse> {
  const response = await fetch(`${API_BASE}/query`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      question,
      top_k: topK,
      document_session: documentSession || undefined,
    }),
  });

  if (!response.ok) {
    throw new Error(await parseErrorMessage(response));
  }
  return response.json();
}
