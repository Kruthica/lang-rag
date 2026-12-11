import { BookOpen, FileText, Sparkles, X } from 'lucide-react';
import type { DocumentItem, RetrievedChunk } from '../types/rag';

export type InspectorPayload =
  | { type: 'citation'; citation: RetrievedChunk }
  | { type: 'document'; document: DocumentItem }
  | null;

interface CitationDrawerProps {
  payload: InspectorPayload;
  onClose: () => void;
}

function highlightTerms(text: string, terms: string[]) {
  if (!terms.length) return text;
  const escaped = terms
    .filter((t) => t.length > 2)
    .map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'));
  if (!escaped.length) return text;
  const regex = new RegExp(`(${escaped.join('|')})`, 'gi');
  const parts = text.split(regex);
  return parts.map((part, idx) => {
    const isMatch = escaped.some((t) => new RegExp(`^${t}$`, 'i').test(part));
    if (isMatch) {
      return (
        <mark
          key={idx}
          className="rounded bg-[#C84BFF]/35 px-1 py-0.5 text-[#FF9BFF]"
        >
          {part}
        </mark>
      );
    }
    return <span key={idx}>{part}</span>;
  });
}

export default function CitationDrawer({ payload, onClose }: CitationDrawerProps) {
  const open = payload !== null;

  return (
    <>
      <div
        onClick={onClose}
        className={`fixed inset-0 z-40 bg-[#05020C]/65 backdrop-blur-xs transition-opacity duration-300 ${
          open ? 'opacity-100 pointer-events-auto' : 'opacity-0 pointer-events-none'
        }`}
        aria-hidden="true"
      />

      <aside
        aria-label="Source Evidence Inspector"
        className={`fixed right-0 top-0 bottom-0 z-50 flex w-full max-w-[380px] flex-col border-l border-white/[0.08] bg-[#0E0B18]/96 shadow-[-16px_0_48px_rgba(0,0,0,0.85)] backdrop-blur-2xl transition-transform duration-300 ease-out ${
          open ? 'translate-x-0' : 'translate-x-full'
        }`}
      >
        <div className="flex items-center justify-between border-b border-white/[0.07] px-5 py-4">
          <div className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-xl border border-[#C84BFF]/40 bg-[#19093B]/90 text-[#FF9BFF]">
              <BookOpen className="h-4 w-4" />
            </div>
            <div>
              <h2 className="text-sm font-semibold tracking-wide text-[#FF9BFF]">
                {payload?.type === 'citation'
                  ? `Source Citation [${payload.citation.citationIndex}]`
                  : 'Indexed Document Chunks'}
              </h2>
              <p className="font-mono text-[11px] text-[#D884FF] truncate max-w-[230px]">
                {payload?.type === 'citation'
                  ? payload.citation.chunk.documentName
                  : payload?.document.name ?? ''}
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close Source Inspector"
            className="flex h-8 w-8 items-center justify-center rounded-full border border-[#5E23EB]/55 text-[#D884FF] transition-colors hover:border-[#FF9BFF]/65 hover:bg-[#19093B] hover:text-[#FF9BFF] cursor-pointer"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="flex-1 overflow-y-auto p-5 space-y-4">
          {payload?.type === 'citation' && (
            <>
              <div className="grid grid-cols-3 gap-2">
                <div className="rounded-xl border border-[#5E23EB]/45 bg-[#19093B]/65 p-3">
                  <div className="font-mono text-[10px] uppercase tracking-wider text-[#C84BFF]">
                    Similarity
                  </div>
                  <div className="mt-1 font-mono text-base font-semibold text-[#FF9BFF]">
                    {Math.round(payload.citation.score * 100)}%
                  </div>
                </div>
                <div className="rounded-xl border border-[#5E23EB]/45 bg-[#19093B]/65 p-3">
                  <div className="font-mono text-[10px] uppercase tracking-wider text-[#C84BFF]">
                    Page
                  </div>
                  <div className="mt-1 font-mono text-base font-semibold text-[#FF9BFF]">
                    p.{payload.citation.chunk.page}
                  </div>
                </div>
                <div className="rounded-xl border border-[#5E23EB]/45 bg-[#19093B]/65 p-3">
                  <div className="font-mono text-[10px] uppercase tracking-wider text-[#C84BFF]">
                    Tokens
                  </div>
                  <div className="mt-1 font-mono text-base font-semibold text-[#FF9BFF]">
                    {payload.citation.chunk.tokenCount}
                  </div>
                </div>
              </div>

              <div className="rounded-2xl border border-[#C84BFF]/40 bg-[#19093B]/70 p-4">
                <div className="mb-2 flex items-center gap-2 text-xs font-semibold text-[#FF9BFF]">
                  <FileText className="h-3.5 w-3.5 text-[#C84BFF]" />
                  <span>{payload.citation.chunk.section}</span>
                </div>
                <p className="text-sm leading-relaxed text-[#F6EBFF]">
                  {highlightTerms(
                    payload.citation.chunk.text,
                    payload.citation.matchedTerms
                  )}
                </p>
              </div>

              {payload.citation.matchedTerms.length > 0 && (
                <div className="rounded-2xl border border-[#5E23EB]/45 bg-[#19093B]/40 p-4">
                  <div className="mb-2 flex items-center gap-1.5 font-mono text-[10px] uppercase tracking-wider text-[#C84BFF]">
                    <Sparkles className="h-3 w-3" />
                    Matched Semantic Signals
                  </div>
                  <div className="flex flex-wrap gap-1.5">
                    {payload.citation.matchedTerms.map((term) => (
                      <span
                        key={term}
                        className="rounded-full border border-[#C84BFF]/40 bg-[#5E23EB]/35 px-2.5 py-0.5 font-mono text-[11px] text-[#FF9BFF]"
                      >
                        {term}
                      </span>
                    ))}
                  </div>
                </div>
              )}
            </>
          )}

          {payload?.type === 'document' && (
            <>
              <div className="rounded-2xl border border-[#5E23EB]/45 bg-[#19093B]/55 p-4">
                <p className="text-xs leading-relaxed text-[#F3D9FF]/90">
                  {payload.document.summary}
                </p>
                <div className="mt-3 flex items-center gap-3 font-mono text-[11px] text-[#D884FF]">
                  <span>{payload.document.chunks.length} semantic chunks</span>
                  <span>·</span>
                  <span>{payload.document.uploadedAt}</span>
                </div>
              </div>

              <div className="space-y-3">
                {payload.document.chunks.map((chunk, idx) => (
                  <div
                    key={chunk.id}
                    className="rounded-2xl border border-[#5E23EB]/45 bg-[#19093B]/60 p-4"
                  >
                    <div className="mb-2 flex items-center justify-between gap-2">
                      <span className="text-xs font-semibold text-[#FF9BFF]">
                        {chunk.section}
                      </span>
                      <span className="font-mono text-[10px] text-[#D884FF]">
                        #{idx + 1} · p.{chunk.page} · {chunk.tokenCount} tok
                      </span>
                    </div>
                    <p className="text-xs leading-relaxed text-[#F6EBFF]/90">
                      {chunk.text}
                    </p>
                  </div>
                ))}
              </div>
            </>
          )}
        </div>
      </aside>
    </>
  );
}
