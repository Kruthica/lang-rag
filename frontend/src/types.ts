export type ChatRole = 'user' | 'assistant';

export interface ChatTurn {
  role: ChatRole;
  content: string;
}

export interface SourceChunk {
  content: string;
  filename: string;
  page: number | null;
  score: number;
  metadata: Record<string, unknown>;
}

export interface ChatMessage extends ChatTurn {
  id: string;
  sources?: SourceChunk[];
  isError?: boolean;
}

export interface DocumentChunkInfo {
  chunk_id: string;
  content: string;
  metadata: Record<string, unknown>;
}

export interface DocumentInfo {
  id: string;
  filename: string;
  chunk_count: number;
  uploaded_at: string;
  chunks?: DocumentChunkInfo[];
}

export interface UploadResultItem {
  document_id: string;
  filename: string;
  chunk_count: number;
  message: string;
}

export interface UploadResponse {
  uploaded: UploadResultItem[];
  skipped: string[];
}

export interface AskResponse {
  answer: string;
  sources: SourceChunk[];
  session_id?: string | null;
}

export interface HealthResponse {
  status: string;
  version: string;
  hf_configured: boolean;
  hf_model: string;
  hf_fallback_model: string;
  groq_configured?: boolean;
  llm_provider?: string;
  llm_model?: string;
  embedding_provider?: string;
}
