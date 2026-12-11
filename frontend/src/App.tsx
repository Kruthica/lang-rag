import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { isAxiosError } from 'axios';
import {
  FileText,
  Loader2,
  PanelLeft,
  RotateCcw,
  Settings,
  Sparkles,
  Trash2,
  UploadCloud,
  X,
} from 'lucide-react';
import toast from 'react-hot-toast';
import ChatThread from './components/ChatThread';
import CitationDrawer, { type InspectorPayload } from './components/CitationDrawer';
import LunaOrb, { type OrbState } from './components/LunaOrb';
import SearchBar from './components/SearchBar';
import {
  askQuestionStream,
  deleteDocument,
  listDocuments,
  uploadFiles,
} from './services/api';
import type { ChatTurn, DocumentInfo, SourceChunk } from './types';
import type {
  ChatMessage,
  DocumentChunk,
  DocumentItem,
  RetrievalMode,
  RetrievedChunk,
} from './types/rag';

const MAX_MB = 50;
const SUPPORTED_EXTENSIONS = [
  '.pdf',
  '.docx',
  '.txt',
  '.md',
  '.csv',
  '.json',
  '.png',
  '.jpg',
  '.jpeg',
  '.webp',
];
const ACCEPTED_FILE_TYPES =
  '.pdf,.docx,.txt,.md,.csv,.json,.png,.jpg,.jpeg,.webp,application/pdf,application/vnd.openxmlformats-officedocument.wordprocessingml.document,text/plain,text/markdown,text/csv,application/json,image/png,image/jpeg,image/webp';

function isSupportedDocument(file: File): boolean {
  const lower = file.name.toLowerCase();
  return SUPPORTED_EXTENSIONS.some((ext) => lower.endsWith(ext));
}

async function bufferBrowserFile(file: File): Promise<File> {
  const buffer = await file.arrayBuffer();
  return new File([buffer], file.name, {
    type: file.type || '',
    lastModified: file.lastModified,
  });
}

const MODE_OPTIONS: { value: RetrievalMode; label: string; desc: string }[] = [
  { value: 'balanced', label: 'Balanced', desc: 'Hybrid semantic + keyword retrieval' },
  { value: 'strict', label: 'Strict Citations', desc: 'High-confidence passages only' },
  { value: 'synthesis', label: 'Deep Synthesis', desc: 'Cross-document multi-chunk answers' },
];

const STOP_WORDS = new Set([
  'about', 'after', 'again', 'also', 'and', 'are', 'because', 'before',
  'being', 'between', 'could', 'does', 'from', 'have', 'into', 'just',
  'more', 'most', 'only', 'other', 'should', 'some', 'than', 'that',
  'their', 'there', 'these', 'they', 'this', 'those', 'through', 'under',
  'very', 'what', 'when', 'where', 'which', 'while', 'with', 'would',
  'your', 'you', 'the', 'for', 'was', 'were', 'will', 'who', 'why',
  'how', 'can', 'did', 'has', 'had', 'his', 'her', 'its', 'our',
  'not', 'but', 'all', 'any', 'out', 'too', 'use', 'using',
]);

function formatTimeNow(): string {
  return new Date().toLocaleTimeString([], {
    hour: '2-digit',
    minute: '2-digit',
  });
}

function formatUploadDate(isoString: string): string {
  if (!isoString) return 'Indexed';
  const parsed = new Date(isoString);
  if (Number.isNaN(parsed.getTime())) return isoString;
  return parsed.toLocaleDateString([], { month: 'short', day: 'numeric' });
}

function estimateTokens(text: string): number {
  const words = text.trim().split(/\s+/).filter(Boolean).length;
  return Math.max(1, Math.round(words * 1.3));
}

function extractMatchedTerms(query: string, passage: string): string[] {
  const lowerPassage = passage.toLowerCase();
  const terms = (query.toLowerCase().match(/\w+/g) || []).filter(
    (term) => term.length > 2 && !STOP_WORDS.has(term),
  );
  const unique = Array.from(new Set(terms));
  return unique.filter((term) => lowerPassage.includes(term)).slice(0, 6);
}

function mapBackendDocument(doc: DocumentInfo): DocumentItem {
  const chunks: DocumentChunk[] = (doc.chunks || []).map((chunk, idx) => {
    const pageRaw = chunk.metadata?.page;
    const page = typeof pageRaw === 'number' ? pageRaw : 1;
    return {
      id: chunk.chunk_id || `${doc.id}-chunk-${idx}`,
      documentId: doc.id,
      documentName: doc.filename,
      section: `Page ${page}`,
      page,
      text: chunk.content,
      tokenCount: estimateTokens(chunk.content),
    };
  });

  const previewText = chunks[0]?.text?.trim() || '';
  const summary = previewText
    ? previewText.slice(0, 220) + (previewText.length > 220 ? '…' : '')
    : `Indexed document (${doc.chunk_count} indexed passages).`;

  return {
    id: doc.id,
    name: doc.filename,
    extension: (doc.filename.split('.').pop() || 'PDF').toUpperCase(),
    sizeBytes: 0,
    uploadedAt: formatUploadDate(doc.uploaded_at),
    status: 'indexed',
    progress: 100,
    enabled: true,
    summary,
    chunks,
  };
}

function mapSourceToCitation(
  source: SourceChunk,
  index: number,
  query: string,
): RetrievedChunk {
  const docId =
    typeof source.metadata?.document_id === 'string'
      ? source.metadata.document_id
      : source.filename;
  const chunkId =
    typeof source.metadata?.chunk_id === 'string'
      ? source.metadata.chunk_id
      : `${docId}-${index}`;
  const page = source.page ?? 1;

  return {
    citationIndex: index + 1,
    score: source.score,
    matchedTerms: extractMatchedTerms(query, source.content),
    chunk: {
      id: chunkId,
      documentId: docId,
      documentName: source.filename,
      section: `Page ${page}`,
      page,
      text: source.content,
      tokenCount: estimateTokens(source.content),
    },
  };
}

function getRequestError(error: unknown, fallback: string): string {
  if (isAxiosError<{ detail?: string }>(error)) {
    return error.response?.data?.detail || fallback;
  }
  return error instanceof Error ? error.message : fallback;
}

export default function App() {
  const [documents, setDocuments] = useState<DocumentItem[]>([]);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [query, setQuery] = useState('');
  const [retrievalMode, setRetrievalMode] = useState<RetrievalMode>('balanced');
  const [isGenerating, setIsGenerating] = useState(false);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [inspector, setInspector] = useState<InspectorPayload>(null);
  const [dropzoneHover, setDropzoneHover] = useState(false);
  const [windowDragActive, setWindowDragActive] = useState(false);
  const [uploadNotice, setUploadNotice] = useState<string | null>(null);
  const [isWakingBackend, setIsWakingBackend] = useState(false);
  const [orbPulse, setOrbPulse] = useState(0);
  const [viewportWidth, setViewportWidth] = useState(() =>
    typeof window !== 'undefined' ? window.innerWidth : 1280,
  );

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const chatEndRef = useRef<HTMLDivElement | null>(null);
  const dragCounterRef = useRef(0);
  const abortStreamRef = useRef<(() => void) | null>(null);

  const refreshDocuments = useCallback(async (includeChunks = false) => {
    try {
      const apiDocs = await listDocuments(includeChunks, () =>
        setIsWakingBackend(true),
      );
      setIsWakingBackend(false);
      setDocuments((prev) => {
        const prevById = new Map(prev.map((d) => [d.id, d]));
        return apiDocs.map((apiDoc) => {
          const mapped = mapBackendDocument(apiDoc);
          const existing = prevById.get(apiDoc.id);
          if (!includeChunks && existing && existing.chunks.length > 0) {
            return { ...mapped, chunks: existing.chunks, summary: existing.summary };
          }
          return mapped;
        });
      });
    } catch {
      setIsWakingBackend(false);
      toast.error('Could not load documents');
    }
  }, []);

  useEffect(() => {
    void refreshDocuments(false);
  }, [refreshDocuments]);

  useEffect(() => {
    const clearDrag = () => {
      dragCounterRef.current = 0;
      setWindowDragActive(false);
    };
    window.addEventListener('dragend', clearDrag);
    window.addEventListener('blur', clearDrag);
    return () => {
      window.removeEventListener('dragend', clearDrag);
      window.removeEventListener('blur', clearDrag);
    };
  }, []);

  useEffect(() => {
    const onResize = () => setViewportWidth(window.innerWidth);
    window.addEventListener('resize', onResize, { passive: true });
    return () => window.removeEventListener('resize', onResize);
  }, []);

  useEffect(() => {
    return () => {
      abortStreamRef.current?.();
    };
  }, []);

  useEffect(() => {
    if (messages.length > 0) {
      chatEndRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' });
    }
  }, [messages]);

  const indexingDocs = useMemo(
    () => documents.filter((d) => d.status === 'indexing'),
    [documents],
  );

  const orbState: OrbState = isGenerating
    ? 'thinking'
    : indexingDocs.length > 0
      ? 'indexing'
      : 'idle';

  const heroOrbSize = viewportWidth < 640 ? 300 : viewportWidth < 1024 ? 370 : 430;

  const handleUploadFiles = useCallback(
    async (incoming: FileList | File[]) => {
      const selected = Array.from(incoming);
      const validFiles = selected.filter(
        (file) =>
          isSupportedDocument(file) && file.size <= MAX_MB * 1024 * 1024,
      );
      if (validFiles.length !== selected.length) {
        const msg = `Only PDF, DOCX, TXT, MD, CSV, or PNG/JPG files up to ${MAX_MB}MB are supported`;
        setUploadNotice(msg);
        toast.error(msg);
      } else {
        setUploadNotice(null);
      }
      if (validFiles.length === 0) {
        if (fileInputRef.current) fileInputRef.current.value = '';
        return;
      }

      setOrbPulse((p) => p + 1);
      const placeholders: DocumentItem[] = validFiles.map((file, idx) => ({
        id: `pending-${Date.now()}-${idx}`,
        name: file.name,
        extension: (file.name.split('.').pop() || 'PDF').toUpperCase(),
        sizeBytes: file.size,
        uploadedAt: 'Preparing…',
        status: 'indexing',
        progress: 15,
        enabled: true,
        summary: 'Preparing upload…',
        chunks: [],
      }));
      const placeholderIds = new Set(placeholders.map((p) => p.id));
      setDocuments((prev) => [...placeholders, ...prev]);

      try {
        // Materialize browser File handles before resetting input.value so CORS preflight cannot invalidate them in Chromium.
        const bufferedFiles = await Promise.all(validFiles.map(bufferBrowserFile));
        if (fileInputRef.current) {
          fileInputRef.current.value = '';
        }

        const result = await uploadFiles(
          bufferedFiles,
          (pct) => {
            setDocuments((prev) =>
              prev.map((doc) =>
                placeholderIds.has(doc.id)
                  ? {
                      ...doc,
                      progress: pct,
                      uploadedAt: pct >= 100 ? 'Indexing…' : `Uploading ${pct}%…`,
                    }
                  : doc,
              ),
            );
          },
          () => {
            setIsWakingBackend(true);
            setDocuments((prev) =>
              prev.map((doc) =>
                placeholderIds.has(doc.id)
                  ? { ...doc, uploadedAt: 'Waking server…' }
                  : doc,
              ),
            );
          },
        );
        setIsWakingBackend(false);
        if (result.uploaded.length > 0) {
          toast.success(`Ready: ${result.uploaded.length} file(s) indexed`);
        }
        if (result.skipped.length > 0) {
          setUploadNotice(result.skipped.join(' | '));
          result.skipped.forEach((msg) => toast.error(msg));
        }
      } catch (error: unknown) {
        setIsWakingBackend(false);
        if (fileInputRef.current) {
          fileInputRef.current.value = '';
        }
        const message = getRequestError(error, 'Upload failed');
        setUploadNotice(message);
        toast.error(message);
      } finally {
        setDocuments((prev) => prev.filter((doc) => !placeholderIds.has(doc.id)));
        await refreshDocuments(false);
      }
    },
    [refreshDocuments],
  );

  const handleInspectDocument = useCallback(async (doc: DocumentItem) => {
    if (doc.status === 'indexing') return;
    if (doc.chunks.length > 0) {
      setInspector({ type: 'document', document: doc });
      return;
    }
    try {
      const detailedDocs = await listDocuments(true);
      const mapped = detailedDocs.map(mapBackendDocument);
      setDocuments(mapped);
      const target = mapped.find((d) => d.id === doc.id);
      if (target) {
        setInspector({ type: 'document', document: target });
      }
    } catch {
      toast.error('Could not load document passages');
    }
  }, []);

  const runRagQuery = useCallback(
    (
      rawQuery: string,
      options: { regenerate?: boolean; overrideMessages?: ChatMessage[] } = {},
    ) => {
      const trimmed = rawQuery.trim();
      if (!trimmed || isGenerating) return;

      abortStreamRef.current?.();
      abortStreamRef.current = null;

      const baseMessages = options.overrideMessages ?? messages;
      const history: ChatTurn[] = baseMessages.map(({ role, content }) => ({
        role,
        content,
      }));

      setIsGenerating(true);
      if (!options.regenerate) {
        setQuery('');
      }
      setOrbPulse((p) => p + 1);

      const assistantId = `msg-a-${Date.now()}`;
      const timestamp = formatTimeNow();
      const startedAt = performance.now();

      const pendingAssistant: ChatMessage = {
        id: assistantId,
        role: 'assistant',
        content: '',
        timestamp,
        retrievalMode,
        isStreaming: true,
      };

      if (options.regenerate) {
        setMessages([...baseMessages, pendingAssistant]);
      } else {
        const userMessage: ChatMessage = {
          id: `msg-u-${Date.now()}`,
          role: 'user',
          content: trimmed,
          timestamp,
        };
        setMessages((prev) => [...prev, userMessage, pendingAssistant]);
      }

      let accumulated = '';
      abortStreamRef.current = askQuestionStream(
        trimmed,
        history,
        {
          onSources: (sources) => {
            const citations = sources.map((source, idx) =>
              mapSourceToCitation(source, idx, trimmed),
            );
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId
                  ? {
                      ...m,
                      citations,
                      searchedDocCount: new Set(sources.map((s) => s.filename)).size,
                      searchedChunkCount: sources.length,
                    }
                  : m,
              ),
            );
          },
          onToken: (token) => {
            accumulated += token;
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId
                  ? { ...m, content: accumulated, isStreaming: true }
                  : m,
              ),
            );
          },
          onDone: () => {
            const latencyMs = Math.max(1, Math.round(performance.now() - startedAt));
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId
                  ? { ...m, isStreaming: false, latencyMs }
                  : m,
              ),
            );
            setIsGenerating(false);
            abortStreamRef.current = null;
          },
          onError: (error) => {
            const detail = error.message || 'Could not generate an answer';
            toast.error(detail);
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId
                  ? { ...m, content: detail, isStreaming: false }
                  : m,
              ),
            );
            setIsGenerating(false);
            abortStreamRef.current = null;
          },
        },
        undefined,
        retrievalMode,
      );
    },
    [isGenerating, messages, retrievalMode],
  );

  const handleRegenerateLast = useCallback(() => {
    if (isGenerating || messages.length === 0) return;
    const lastMsg = messages[messages.length - 1];
    const trimmedMessages =
      lastMsg.role === 'assistant' ? messages.slice(0, -1) : messages;
    const lastUser = [...trimmedMessages]
      .reverse()
      .find((m) => m.role === 'user');
    if (!lastUser) return;
    runRagQuery(lastUser.content, {
      regenerate: true,
      overrideMessages: trimmedMessages,
    });
  }, [isGenerating, messages, runRagQuery]);

  const handleDeleteDocument = useCallback(
    async (id: string) => {
      try {
        await deleteDocument(id);
        setDocuments((prev) => prev.filter((doc) => doc.id !== id));
        if (inspector?.type === 'document' && inspector.document.id === id) {
          setInspector(null);
        }
        toast.success('Document removed');
      } catch {
        toast.error('Delete failed');
      }
    },
    [inspector],
  );

  const handleClearChat = () => {
    abortStreamRef.current?.();
    abortStreamRef.current = null;
    setIsGenerating(false);
    setMessages([]);
    setInspector(null);
  };

  const handleInspectCitation = (citation: RetrievedChunk) => {
    setInspector({ type: 'citation', citation });
  };

  // Window-wide drag & drop
  const handleDragEnter = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    dragCounterRef.current += 1;
    if (e.dataTransfer.types.includes('Files')) {
      setWindowDragActive(true);
    }
  };

  const handleDragLeave = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    dragCounterRef.current -= 1;
    if (dragCounterRef.current <= 0) {
      dragCounterRef.current = 0;
      setWindowDragActive(false);
    }
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    dragCounterRef.current = 0;
    setWindowDragActive(false);
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      void handleUploadFiles(e.dataTransfer.files);
    }
  };

  const hasConversation = messages.length > 0;
  const hasAssistantReply = messages.some((m) => m.role === 'assistant');

  const sidebarContent = (
    <div className="flex h-full flex-col bg-[#0E0B18]">
      {/* Brand Header */}
      <div className="flex h-14 items-center justify-between border-b border-white/[0.07] px-5">
        <div className="flex items-center gap-2.5">
          <div className="flex items-end gap-[2.5px]" aria-hidden="true">
            <span className="luna-pill-bar h-4 w-1 rounded-full" />
            <span className="luna-pill-bar h-3.5 w-1 -mb-0.5 rounded-full opacity-90" />
            <span className="luna-pill-bar h-2.5 w-1 -mb-0.5 rounded-full opacity-80" />
          </div>
          <span className="bg-gradient-to-r from-[#C84BFF] via-[#E584FF] to-[#FF9BFF] bg-clip-text text-base font-semibold tracking-tight text-transparent">
            RAG Studio
          </span>
        </div>
        <button
          type="button"
          onClick={() => setSidebarOpen(false)}
          aria-label="Close sidebar"
          className="flex h-7 w-7 items-center justify-center rounded-lg text-[#9D8EB8] hover:bg-white/[0.06] hover:text-white lg:hidden cursor-pointer"
        >
          <X className="h-4 w-4" />
        </button>
      </div>

      {/* Minimal Dashed Upload Dropzone */}
      <div className="p-4">
        <div
          role="button"
          tabIndex={0}
          onClick={() => fileInputRef.current?.click()}
          onKeyDown={(e) => {
            if (e.key === 'Enter' || e.key === ' ') {
              e.preventDefault();
              fileInputRef.current?.click();
            }
          }}
          onDragOver={(e) => {
            e.preventDefault();
            setDropzoneHover(true);
          }}
          onDragLeave={() => setDropzoneHover(false)}
          onDrop={(e) => {
            e.preventDefault();
            e.stopPropagation();
            setDropzoneHover(false);
            if (e.dataTransfer.files?.length) {
              void handleUploadFiles(e.dataTransfer.files);
            }
          }}
          className={`flex flex-col items-center justify-center rounded-xl border border-dashed px-4 py-6 text-center transition-colors cursor-pointer ${
            dropzoneHover
              ? 'border-[#FF9BFF]/80 bg-[#5E23EB]/15'
              : 'border-white/[0.14] bg-white/[0.015] hover:border-[#C84BFF]/55 hover:bg-white/[0.03]'
          }`}
        >
          <UploadCloud className="mb-2.5 h-6 w-6 text-[#C84BFF]" />
          <p className="text-xs font-medium text-[#F2ECF9]">
            Drop documents or click to upload
          </p>
          <p className="mt-1 text-[11px] text-[#7D7096]">
            PDF, DOCX, TXT, PNG/JPG · max {MAX_MB}MB
          </p>
        </div>

        {isWakingBackend && (
          <p className="mt-2.5 flex items-center gap-1.5 px-1 text-[11px] text-[#FF9BFF]">
            <Loader2 className="h-3 w-3 animate-spin" />
            Waking server, please wait…
          </p>
        )}

        {uploadNotice && (
          <div className="mt-2.5 flex items-start justify-between gap-2 rounded-lg border border-rose-400/30 bg-rose-500/10 px-2.5 py-2 text-[11px] leading-snug text-rose-200">
            <span>{uploadNotice}</span>
            <button
              type="button"
              onClick={() => setUploadNotice(null)}
              aria-label="Dismiss upload error"
              className="shrink-0 text-rose-300/80 hover:text-white cursor-pointer"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
        )}
      </div>

      {/* Compact Documents List */}
      <div className="flex-1 overflow-y-auto px-4 pb-4">
        <div className="mb-2.5 px-0.5 text-[11px] font-medium uppercase tracking-[0.08em] text-[#7D7096]">
          Documents ({documents.length})
        </div>

        <div className="space-y-2">
          {documents.map((doc) => {
            const isIndexing = doc.status === 'indexing';
            return (
              <div
                key={doc.id}
                className="group flex items-center gap-2.5 rounded-xl border border-white/[0.07] bg-[#130F21]/85 px-3 py-2.5 transition-colors hover:border-[#C84BFF]/35 hover:bg-[#171229]"
              >
                <button
                  type="button"
                  onClick={() => void handleInspectDocument(doc)}
                  className="flex min-w-0 flex-1 items-center gap-2.5 text-left cursor-pointer"
                >
                  {isIndexing ? (
                    <Loader2 className="h-4 w-4 shrink-0 animate-spin text-[#FF9BFF]" />
                  ) : (
                    <FileText className="h-4 w-4 shrink-0 text-[#A855F7]" />
                  )}
                  <div className="min-w-0 flex-1">
                    <p
                      className="truncate text-xs font-medium text-[#EFE9FA]"
                      title={doc.name}
                    >
                      {doc.name}
                    </p>
                    {isIndexing && (
                      <p className="truncate text-[10px] text-[#FF9BFF]">
                        {doc.uploadedAt}
                      </p>
                    )}
                  </div>
                </button>

                <button
                  type="button"
                  disabled={isIndexing}
                  onClick={() => void handleDeleteDocument(doc.id)}
                  aria-label={`Delete ${doc.name}`}
                  className="flex h-7 w-7 shrink-0 items-center justify-center rounded-lg text-[#6D6087] transition-colors hover:bg-white/[0.06] hover:text-[#FF9BFF] disabled:opacity-40 cursor-pointer"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                </button>
              </div>
            );
          })}

          {documents.length === 0 && (
            <p className="px-1 py-4 text-center text-xs text-[#6D6087]">
              No documents uploaded yet
            </p>
          )}
        </div>
      </div>
    </div>
  );

  return (
    <div
      onDragEnter={handleDragEnter}
      onDragOver={(e) => e.preventDefault()}
      onDragLeave={handleDragLeave}
      onDrop={handleDrop}
      className="flex h-screen w-screen overflow-hidden bg-[#0A0812] text-[#F2ECF9]"
    >
      <input
        ref={fileInputRef}
        type="file"
        multiple
        accept={ACCEPTED_FILE_TYPES}
        onChange={(e) => {
          if (e.target.files && e.target.files.length > 0) {
            void handleUploadFiles(Array.from(e.target.files));
          }
        }}
        className="hidden"
      />
      {/* Desktop Persistent Minimal Left Sidebar */}
      <aside className="hidden w-[264px] shrink-0 border-r border-white/[0.07] lg:block">
        {sidebarContent}
      </aside>

      {/* Mobile Slide-Over Sidebar */}
      <div
        onClick={() => setSidebarOpen(false)}
        className={`fixed inset-0 z-40 bg-black/60 backdrop-blur-xs transition-opacity lg:hidden ${
          sidebarOpen
            ? 'opacity-100 pointer-events-auto'
            : 'opacity-0 pointer-events-none'
        }`}
      />
      <aside
        className={`fixed inset-y-0 left-0 z-50 w-[264px] border-r border-white/[0.08] transition-transform duration-200 lg:hidden ${
          sidebarOpen ? 'translate-x-0' : '-translate-x-full'
        }`}
      >
        {sidebarContent}
      </aside>

      {/* Right Main Chat Workspace */}
      <div className="luna-backdrop relative flex min-w-0 flex-1 flex-col">
        {/* Minimal Top Header */}
        <header className="relative z-20 flex h-14 shrink-0 items-center justify-between border-b border-white/[0.07] bg-[#0C0915]/80 px-4 sm:px-6 backdrop-blur-md">
          <div className="flex items-center gap-2.5">
            <button
              type="button"
              onClick={() => setSidebarOpen(true)}
              aria-label="Open documents sidebar"
              className="flex h-8 w-8 items-center justify-center rounded-lg text-[#9D8EB8] hover:bg-white/[0.06] hover:text-white lg:hidden cursor-pointer"
            >
              <PanelLeft className="h-4 w-4" />
            </button>
          </div>

          <div className="relative flex items-center gap-1">
            <button
              type="button"
              disabled={!hasAssistantReply || isGenerating}
              onClick={handleRegenerateLast}
              title="Regenerate response"
              aria-label="Regenerate response"
              className="flex h-8 w-8 items-center justify-center rounded-lg text-[#8D7FA8] transition-colors hover:bg-white/[0.06] hover:text-[#F2ECF9] disabled:opacity-35 disabled:cursor-not-allowed cursor-pointer"
            >
              <RotateCcw className="h-4 w-4" />
            </button>
            <button
              type="button"
              onClick={handleClearChat}
              title="Clear chat"
              aria-label="Clear chat"
              className="flex h-8 w-8 items-center justify-center rounded-lg text-[#8D7FA8] transition-colors hover:bg-white/[0.06] hover:text-[#F2ECF9] cursor-pointer"
            >
              <Trash2 className="h-4 w-4" />
            </button>
            <button
              type="button"
              onClick={() => setSettingsOpen((prev) => !prev)}
              title="Retrieval settings"
              aria-label="Retrieval settings"
              aria-expanded={settingsOpen}
              className={`flex h-8 w-8 items-center justify-center rounded-lg transition-colors cursor-pointer ${
                settingsOpen
                  ? 'bg-[#5E23EB]/25 text-[#FF9BFF]'
                  : 'text-[#8D7FA8] hover:bg-white/[0.06] hover:text-[#F2ECF9]'
              }`}
            >
              <Settings className="h-4 w-4" />
            </button>

            {settingsOpen && (
              <>
                <div
                  className="fixed inset-0 z-20"
                  onClick={() => setSettingsOpen(false)}
                />
                <div className="absolute right-0 top-10 z-30 w-64 rounded-xl border border-white/[0.1] bg-[#120E20]/96 p-1.5 shadow-2xl backdrop-blur-xl">
                  <div className="px-2.5 py-1.5 text-[10px] font-medium uppercase tracking-wider text-[#8D7FA8]">
                    Retrieval Mode
                  </div>
                  {MODE_OPTIONS.map((opt) => {
                    const active = opt.value === retrievalMode;
                    return (
                      <button
                        key={opt.value}
                        type="button"
                        onClick={() => {
                          setRetrievalMode(opt.value);
                          setSettingsOpen(false);
                        }}
                        className={`flex w-full flex-col items-start rounded-lg px-2.5 py-2 text-left transition-colors cursor-pointer ${
                          active
                            ? 'bg-[#5E23EB]/30 text-[#FF9BFF]'
                            : 'text-[#DDD3EE] hover:bg-white/[0.05]'
                        }`}
                      >
                        <span className="text-xs font-medium">{opt.label}</span>
                        <span className="text-[11px] text-[#8D7FA8]">{opt.desc}</span>
                      </button>
                    );
                  })}
                </div>
              </>
            )}
          </div>
        </header>

        {/* Center Viewport */}
        <main className="relative flex flex-1 flex-col overflow-hidden">
          {!hasConversation ? (
            /* Living Minimal Centerpiece: Flowing 3D WebGL2 Particle Orb + Quiet Prompts */
            <div className="flex flex-1 flex-col items-center justify-center px-4 pb-6">
              <div className="-my-6 flex items-center justify-center">
                <LunaOrb
                  state={orbState}
                  size={heroOrbSize}
                  interactionPulse={orbPulse}
                />
              </div>

              <h2 className="mt-1 bg-gradient-to-b from-white via-[#F3DEFF] to-[#C88AFF] bg-clip-text font-serif text-2xl sm:text-3xl font-medium tracking-wide text-transparent">
                Ask your documents
              </h2>

              <div className="mt-6 flex max-w-2xl flex-wrap items-center justify-center gap-2">
                <button
                  type="button"
                  onClick={() => runRagQuery('Summarize the main points')}
                  className="group inline-flex items-center gap-1.5 rounded-full border border-white/[0.08] bg-[#130E22]/80 px-3.5 py-1.5 text-xs text-[#CEC3E3] transition-all hover:border-[#C84BFF]/55 hover:bg-[#1A1230] hover:text-white hover:shadow-[0_0_20px_-6px_rgba(200,75,255,0.45)] cursor-pointer"
                >
                  <Sparkles className="h-3 w-3 text-[#C84BFF] transition-colors group-hover:text-[#FF9BFF]" />
                  <span>{'Try: "Summarize\u00A0\u00A0the main points"'}</span>
                </button>
              </div>
            </div>
          ) : (
            /* Active Conversation Thread with Subtle Ambient Orb */
            <>
              <div
                aria-hidden="true"
                className="pointer-events-none absolute inset-0 z-0 flex items-center justify-center opacity-70"
              >
                <LunaOrb
                  state={orbState}
                  size={Math.min(460, heroOrbSize + 20)}
                  ambient
                />
              </div>
              <div className="relative z-10 flex-1 overflow-y-auto px-4 sm:px-8">
                <ChatThread
                  messages={messages}
                  onInspectCitation={handleInspectCitation}
                />
                <div ref={chatEndRef} />
              </div>
            </>
          )}
        </main>

        {/* Minimal Bottom Search Bar */}
        <footer className="relative z-20 shrink-0 border-t border-white/[0.06] bg-[#0C0915]/85 px-4 py-4 sm:px-8 backdrop-blur-md">
          <div className="mx-auto w-full max-w-3xl">
            <SearchBar
              value={query}
              onChange={(val) => {
                setQuery(val);
                if (val.length % 4 === 1) {
                  setOrbPulse((p) => p + 1);
                }
              }}
              onSubmit={() => runRagQuery(query)}
              isBusy={isGenerating}
            />
          </div>
        </footer>
      </div>

      {/* Source Evidence / Chunk Inspector Drawer */}
      <CitationDrawer payload={inspector} onClose={() => setInspector(null)} />

      {/* Window-wide Drag & Drop Overlay */}
      {windowDragActive && (
        <div className="pointer-events-none fixed inset-0 z-50 flex items-center justify-center bg-[#0A0812]/85 p-6 backdrop-blur-sm">
          <div className="flex max-w-sm flex-col items-center rounded-2xl border border-dashed border-[#C84BFF] bg-[#140F24]/90 px-10 py-10 text-center">
            <UploadCloud className="mb-3 h-8 w-8 text-[#FF9BFF]" />
            <p className="text-sm font-medium text-[#F2ECF9]">
              Drop documents to upload
            </p>
            <p className="mt-1 text-xs text-[#8D7FA8]">
              PDF, DOCX, TXT, or images will be indexed for Document Chat
            </p>
          </div>
        </div>
      )}
    </div>
  );
}
