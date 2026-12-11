export type DocumentStatus = 'indexing' | 'indexed' | 'error';

export type RetrievalMode = 'balanced' | 'strict' | 'synthesis';

export interface DocumentChunk {
  id: string;
  documentId: string;
  documentName: string;
  section: string;
  page: number;
  text: string;
  tokenCount: number;
}

export interface DocumentItem {
  id: string;
  name: string;
  extension: string;
  sizeBytes: number;
  uploadedAt: string;
  status: DocumentStatus;
  progress: number;
  enabled: boolean;
  summary: string;
  chunks: DocumentChunk[];
}

export interface RetrievedChunk {
  citationIndex: number;
  chunk: DocumentChunk;
  score: number;
  matchedTerms: string[];
}

export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  timestamp: string;
  retrievalMode?: RetrievalMode;
  searchedDocCount?: number;
  searchedChunkCount?: number;
  latencyMs?: number;
  citations?: RetrievedChunk[];
  isStreaming?: boolean;
}
