import axios, { type AxiosProgressEvent } from 'axios';
import type {
  AskResponse,
  ChatTurn,
  DocumentInfo,
  HealthResponse,
  SourceChunk,
  UploadResponse,
} from '../types';
import type { RetrievalMode } from '../types/rag';

const configuredBaseURL =
  import.meta.env.VITE_API_URL ||
  (import.meta.env.PROD
    ? 'https://lang-rag.onrender.com'
    : 'http://127.0.0.1:8000');
const baseURL = configuredBaseURL.replace(/\/+$/, '');
const client = axios.create({
  baseURL,
  timeout: 180000,
});

export type { HealthResponse };

function isTransientWakeError(error: unknown): boolean {
  if (!axios.isAxiosError(error)) return false;
  if (error.code === 'ERR_CANCELED') return false;
  const status = error.response?.status;
  return status === undefined || status === 502 || status === 503 || status === 504;
}

async function withColdStartRetry<T>(
  operation: () => Promise<T>,
  onWakeUp?: () => void,
): Promise<T> {
  try {
    return await operation();
  } catch (error) {
    if (!isTransientWakeError(error)) {
      throw error;
    }
    onWakeUp?.();
    await client.get<HealthResponse>('/health', { timeout: 65000 }).catch(() => undefined);
    return operation();
  }
}

interface StreamCallbacks {
  onSources?: (sources: SourceChunk[]) => void;
  onToken?: (content: string) => void;
  onDone?: () => void;
  onError?: (error: Error) => void;
}

type StreamPayload =
  | { type: 'sources'; sources: SourceChunk[] }
  | { type: 'token'; content: string }
  | { type: 'error'; detail: string }
  | { type: 'done' };

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null;
}

function isSourceChunk(value: unknown): value is SourceChunk {
  return (
    isRecord(value) &&
    typeof value.content === 'string' &&
    typeof value.filename === 'string' &&
    (typeof value.page === 'number' || value.page === null) &&
    typeof value.score === 'number' &&
    isRecord(value.metadata)
  );
}

function parseStreamPayload(raw: string): StreamPayload {
  let value: unknown;
  try {
    value = JSON.parse(raw);
  } catch {
    throw new Error('The server returned an invalid answer response');
  }

  if (!isRecord(value) || typeof value.type !== 'string') {
    throw new Error('The server returned an invalid answer response');
  }

  if (
    value.type === 'sources' &&
    Array.isArray(value.sources) &&
    value.sources.every(isSourceChunk)
  ) {
    return { type: 'sources', sources: value.sources };
  }
  if (value.type === 'token' && typeof value.content === 'string') {
    return { type: 'token', content: value.content };
  }
  if (value.type === 'error' && typeof value.detail === 'string') {
    return { type: 'error', detail: value.detail };
  }
  if (value.type === 'done') {
    return { type: 'done' };
  }

  throw new Error('The server returned an invalid answer response');
}

export async function checkHealth(): Promise<HealthResponse> {
  const { data } = await client.get<HealthResponse>('/health');
  return data;
}

export async function uploadFiles(
  files: File[],
  onProgress?: (progress: number) => void,
  onWakeUp?: () => void,
): Promise<UploadResponse> {
  return withColdStartRetry(async () => {
    const form = new FormData();
    files.forEach((file) => form.append('files', file, file.name));

    const { data } = await client.post<UploadResponse>('/upload', form, {
      onUploadProgress: (event: AxiosProgressEvent) => {
        if (onProgress && event.total) {
          onProgress(Math.round((event.loaded * 100) / event.total));
        }
      },
    });
    return data;
  }, onWakeUp);
}

export async function listDocuments(
  includeChunks = false,
  onWakeUp?: () => void,
): Promise<DocumentInfo[]> {
  return withColdStartRetry(async () => {
    const { data } = await client.get<{ documents: DocumentInfo[] }>('/documents', {
      params: includeChunks ? { include_chunks: true } : undefined,
    });
    return data.documents;
  }, onWakeUp);
}

export async function deleteDocument(id: string): Promise<void> {
  await client.delete(`/documents/${id}`);
}

export async function askQuestion(
  question: string,
  history: ChatTurn[] = [],
  documentIds?: string[],
  retrievalMode: RetrievalMode = 'balanced',
): Promise<AskResponse> {
  const payload: {
    question: string;
    history: ChatTurn[];
    retrieval_mode: RetrievalMode;
    stream: boolean;
    document_ids?: string[];
  } = {
    question,
    history,
    retrieval_mode: retrievalMode,
    stream: false,
  };
  if (documentIds && documentIds.length > 0) {
    payload.document_ids = documentIds;
  }
  const { data } = await client.post<AskResponse>('/ask', payload);
  return data;
}

export function askQuestionStream(
  question: string,
  history: ChatTurn[],
  callbacks: StreamCallbacks,
  documentIds?: string[],
  retrievalMode: RetrievalMode = 'balanced',
): () => void {
  const { onSources, onToken, onDone, onError } = callbacks;
  const controller = new AbortController();
  const payload: {
    question: string;
    history: ChatTurn[];
    retrieval_mode: RetrievalMode;
    stream: boolean;
    document_ids?: string[];
  } = {
    question,
    history,
    retrieval_mode: retrievalMode,
    stream: true,
  };
  if (documentIds && documentIds.length > 0) {
    payload.document_ids = documentIds;
  }

  fetch(`${baseURL}/ask/stream`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
    signal: controller.signal,
  })
    .then(async (response) => {
      if (!response.ok) {
        throw new Error(`Stream failed: ${response.status}`);
      }
      if (!response.body) {
        throw new Error('The server did not provide an answer stream');
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';
      let completed = false;

      const processEvent = (event: string) => {
        const raw = event
          .split(/\r?\n/)
          .filter((line) => line.startsWith('data:'))
          .map((line) => line.slice(5).trimStart())
          .join('\n');
        if (!raw) return;

        const payloadEvent = parseStreamPayload(raw);
        if (payloadEvent.type === 'sources') onSources?.(payloadEvent.sources);
        if (payloadEvent.type === 'token') onToken?.(payloadEvent.content);
        if (payloadEvent.type === 'error') throw new Error(payloadEvent.detail);
        if (payloadEvent.type === 'done') {
          completed = true;
          onDone?.();
        }
      };

      while (true) {
        const { done, value } = await reader.read();
        if (done) {
          buffer += decoder.decode();
          break;
        }
        buffer += decoder.decode(value, { stream: true });
        const events = buffer.split(/\r?\n\r?\n/);
        buffer = events.pop() || '';
        events.forEach(processEvent);
      }

      buffer.split(/\r?\n\r?\n/).forEach(processEvent);
      if (!completed) throw new Error('The answer stream ended unexpectedly');
    })
    .catch((cause: unknown) => {
      if (cause instanceof Error && cause.name === 'AbortError') return;
      onError?.(
        cause instanceof Error ? cause : new Error('Could not generate an answer'),
      );
    });

  return () => controller.abort();
}

export default client;
