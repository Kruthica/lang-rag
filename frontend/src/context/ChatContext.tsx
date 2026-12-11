import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useState,
  type Dispatch,
  type PropsWithChildren,
  type SetStateAction,
} from 'react';
import { isAxiosError } from 'axios';
import toast from 'react-hot-toast';

import {
  askQuestion,
  askQuestionStream,
  deleteDocument,
  listDocuments,
  uploadFiles,
} from '../services/api';
import type { ChatMessage, ChatTurn, DocumentInfo, SourceChunk } from '../types';

interface ChatContextValue {
  messages: ChatMessage[];
  documents: DocumentInfo[];
  isLoading: boolean;
  uploadProgress: number;
  sidebarOpen: boolean;
  settingsOpen: boolean;
  useStreaming: boolean;
  setSidebarOpen: Dispatch<SetStateAction<boolean>>;
  setSettingsOpen: Dispatch<SetStateAction<boolean>>;
  setUseStreaming: Dispatch<SetStateAction<boolean>>;
  sendMessage: (
    question: string,
    options?: { regenerate?: boolean },
  ) => Promise<void>;
  regenerateLast: () => Promise<void>;
  clearChat: () => void;
  handleUpload: (files: File[]) => Promise<void>;
  handleDeleteDocument: (id: string) => Promise<void>;
  refreshDocuments: () => Promise<void>;
}

const ChatContext = createContext<ChatContextValue | null>(null);

function getRequestError(error: unknown, fallback: string): string {
  if (isAxiosError<{ detail?: string }>(error)) {
    return error.response?.data?.detail || fallback;
  }
  return error instanceof Error ? error.message : fallback;
}

export function ChatProvider({ children }: PropsWithChildren) {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [documents, setDocuments] = useState<DocumentInfo[]>([]);
  const [isLoading, setIsLoading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [useStreaming, setUseStreaming] = useState(true);

  const refreshDocuments = useCallback(async () => {
    try {
      setDocuments(await listDocuments());
    } catch {
      toast.error('Could not load documents');
    }
  }, []);

  useEffect(() => {
    void refreshDocuments();
  }, [refreshDocuments]);

  const handleUpload = async (files: File[]) => {
    if (!files.length) return;
    setUploadProgress(0);
    try {
      const result = await uploadFiles(files, setUploadProgress);
      if (result.uploaded.length) {
        toast.success(`Ready: ${result.uploaded.length} file(s) indexed`);
      }
      result.skipped.forEach((message) => toast.error(message));
      await refreshDocuments();
    } catch (error: unknown) {
      toast.error(getRequestError(error, 'Upload failed'));
    } finally {
      setUploadProgress(0);
    }
  };

  const handleDeleteDocument = async (id: string) => {
    try {
      await deleteDocument(id);
      toast.success('Document removed');
      await refreshDocuments();
    } catch {
      toast.error('Delete failed');
    }
  };

  const clearChat = () => setMessages([]);

  const sendMessage = async (
    question: string,
    { regenerate = false }: { regenerate?: boolean } = {},
  ) => {
    if (!question.trim() || isLoading) return;

    const history: ChatTurn[] = (regenerate ? messages.slice(0, -1) : messages).map(
      ({ role, content }) => ({ role, content }),
    );

    if (!regenerate) {
      setMessages((previous) => [
        ...previous,
        { role: 'user', content: question, id: crypto.randomUUID() },
      ]);
    }

    setIsLoading(true);
    const assistantId = crypto.randomUUID();

    const appendAssistant = (
      patch: Partial<Pick<ChatMessage, 'content' | 'sources' | 'isError'>>,
    ) => {
      setMessages((previous) => {
        const existing = previous.some((message) => message.id === assistantId);
        if (existing) {
          return previous.map((message) =>
            message.id === assistantId ? { ...message, ...patch } : message,
          );
        }
        return [
          ...previous,
          {
            role: 'assistant',
            id: assistantId,
            content: '',
            ...patch,
          },
        ];
      });
    };

    try {
      if (useStreaming) {
        let content = '';
        askQuestionStream(question, history, {
          onSources: (sources: SourceChunk[]) => appendAssistant({ sources }),
          onToken: (token) => {
            content += token;
            appendAssistant({ content });
          },
          onDone: () => setIsLoading(false),
          onError: (error) => {
            toast.error(error.message || 'Could not generate an answer');
            appendAssistant({ content: error.message, isError: true });
            setIsLoading(false);
          },
        });
        return;
      }

      const response = await askQuestion(question, history);
      appendAssistant({ content: response.answer, sources: response.sources });
    } catch (error: unknown) {
      const message = getRequestError(error, 'Request failed. Please try again.');
      toast.error(message);
      appendAssistant({ content: message, isError: true });
    } finally {
      if (!useStreaming) setIsLoading(false);
    }
  };

  const regenerateLast = async () => {
    if (isLoading || messages.at(-1)?.role !== 'assistant') return;
    const lastUserMessage = [...messages]
      .reverse()
      .find((message) => message.role === 'user');
    if (!lastUserMessage) return;

    setMessages((previous) => previous.slice(0, -1));
    await sendMessage(lastUserMessage.content, { regenerate: true });
  };

  return (
    <ChatContext.Provider
      value={{
        messages,
        documents,
        isLoading,
        uploadProgress,
        sidebarOpen,
        settingsOpen,
        useStreaming,
        setSidebarOpen,
        setSettingsOpen,
        setUseStreaming,
        sendMessage,
        regenerateLast,
        clearChat,
        handleUpload,
        handleDeleteDocument,
        refreshDocuments,
      }}
    >
      {children}
    </ChatContext.Provider>
  );
}

export function useChat(): ChatContextValue {
  const context = useContext(ChatContext);
  if (!context) throw new Error('useChat must be used within a ChatProvider');
  return context;
}
