import { Fragment, useRef, useState } from 'react';
import { ArrowUpRight, Bot, Check, Copy, FileText, Sparkles, User } from 'lucide-react';
import type { ChatMessage, RetrievedChunk } from '../types/rag';

interface ChatThreadProps {
  messages: ChatMessage[];
  onInspectCitation: (citation: RetrievedChunk) => void;
}

type MarkdownBlock =
  | { type: 'heading'; text: string }
  | { type: 'paragraph'; text: string }
  | { type: 'list'; ordered: boolean; items: string[] }
  | { type: 'callout'; lines: string[] }
  | { type: 'table'; headers: string[]; rows: string[][] }
  | { type: 'code'; language: string; code: string }
  | { type: 'divider' };

function isTableSeparator(line: string): boolean {
  const trimmed = line.trim();
  if (!trimmed.includes('|')) return false;
  const cells = trimmed
    .replace(/^\|/, '')
    .replace(/\|$/, '')
    .split('|')
    .map((c) => c.trim());
  return cells.length >= 2 && cells.every((c) => /^:?-{3,}:?$/.test(c));
}

function parseTableRow(line: string): string[] {
  return line
    .trim()
    .replace(/^\|/, '')
    .replace(/\|$/, '')
    .split('|')
    .map((c) => c.trim());
}

function parseMarkdownBlocks(content: string): MarkdownBlock[] {
  const lines = content.split('\n');
  const blocks: MarkdownBlock[] = [];
  let i = 0;

  while (i < lines.length) {
    const raw = lines[i];
    const trimmed = raw.trim();

    if (!trimmed) {
      i += 1;
      continue;
    }

    // Horizontal divider
    if (/^(-{3,}|\*{3,})$/.test(trimmed)) {
      blocks.push({ type: 'divider' });
      i += 1;
      continue;
    }

    // Fenced code block
    if (trimmed.startsWith('```')) {
      const language = trimmed.slice(3).trim();
      i += 1;
      const codeLines: string[] = [];
      while (i < lines.length && !lines[i].trim().startsWith('```')) {
        codeLines.push(lines[i]);
        i += 1;
      }
      if (i < lines.length && lines[i].trim().startsWith('```')) {
        i += 1;
      }
      blocks.push({ type: 'code', language, code: codeLines.join('\n') });
      continue;
    }

    // Heading (### or ##)
    if (/^#{1,3}\s+/.test(trimmed)) {
      blocks.push({
        type: 'heading',
        text: trimmed.replace(/^#{1,3}\s+/, ''),
      });
      i += 1;
      continue;
    }

    // Markdown table (header + separator + rows)
    if (
      trimmed.includes('|') &&
      i + 1 < lines.length &&
      isTableSeparator(lines[i + 1])
    ) {
      const headers = parseTableRow(trimmed);
      i += 2;
      const rows: string[][] = [];
      while (i < lines.length && lines[i].trim().includes('|')) {
        rows.push(parseTableRow(lines[i]));
        i += 1;
      }
      blocks.push({ type: 'table', headers, rows });
      continue;
    }

    // Study / Key-Takeaway Callout Block (> ...)
    if (trimmed.startsWith('>')) {
      const calloutLines: string[] = [];
      while (i < lines.length && lines[i].trim().startsWith('>')) {
        calloutLines.push(lines[i].trim().replace(/^>\s?/, ''));
        i += 1;
      }
      blocks.push({ type: 'callout', lines: calloutLines });
      continue;
    }

    // Unordered list
    if (/^[-*•]\s+/.test(trimmed)) {
      const items: string[] = [];
      while (i < lines.length && /^[-*•]\s+/.test(lines[i].trim())) {
        items.push(lines[i].trim().replace(/^[-*•]\s+/, ''));
        i += 1;
      }
      blocks.push({ type: 'list', ordered: false, items });
      continue;
    }

    // Ordered list
    if (/^\d+\.\s+/.test(trimmed)) {
      const items: string[] = [];
      while (i < lines.length && /^\d+\.\s+/.test(lines[i].trim())) {
        items.push(lines[i].trim().replace(/^\d+\.\s+/, ''));
        i += 1;
      }
      blocks.push({ type: 'list', ordered: true, items });
      continue;
    }

    // Regular paragraph
    const paraLines: string[] = [trimmed];
    i += 1;
    while (
      i < lines.length &&
      lines[i].trim() !== '' &&
      !/^(```|#{1,3}\s+|[-*•]\s+|\d+\.\s+|>|-{3,}$)/.test(lines[i].trim()) &&
      !(
        lines[i].trim().includes('|') &&
        i + 1 < lines.length &&
        isTableSeparator(lines[i + 1])
      )
    ) {
      paraLines.push(lines[i].trim());
      i += 1;
    }
    blocks.push({ type: 'paragraph', text: paraLines.join(' ') });
  }

  return blocks;
}

function highlightQuoteTerms(text: string, terms: string[]) {
  const clean = terms.filter((t) => t.length > 2);
  if (clean.length === 0) return text;
  const escaped = clean.map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'));
  const regex = new RegExp(`(${escaped.join('|')})`, 'gi');
  return text.split(regex).map((part, idx) => {
    const matched = escaped.some((t) => new RegExp(`^${t}$`, 'i').test(part));
    if (matched) {
      return (
        <mark
          key={idx}
          className="rounded bg-[#C84BFF]/28 px-0.5 text-[#FF9BFF]"
        >
          {part}
        </mark>
      );
    }
    return <Fragment key={idx}>{part}</Fragment>;
  });
}

function CitationBadge({
  citation,
  onInspect,
}: {
  citation: RetrievedChunk;
  onInspect: (c: RetrievedChunk) => void;
}) {
  const [open, setOpen] = useState(false);
  const [coords, setCoords] = useState<{ left: number; top: number; flipBelow: boolean }>({
    left: 0,
    top: 0,
    flipBelow: false,
  });
  const buttonRef = useRef<HTMLButtonElement | null>(null);
  const closeTimerRef = useRef<number | null>(null);

  const openPreview = () => {
    if (closeTimerRef.current) {
      window.clearTimeout(closeTimerRef.current);
      closeTimerRef.current = null;
    }
    const rect = buttonRef.current?.getBoundingClientRect();
    if (rect) {
      const cardWidth = Math.min(316, window.innerWidth - 24);
      const half = cardWidth / 2;
      const centerX = rect.left + rect.width / 2;
      const clampedLeft = Math.max(
        12,
        Math.min(window.innerWidth - cardWidth - 12, centerX - half)
      );
      const flipBelow = rect.top < 195;
      setCoords({
        left: clampedLeft,
        top: flipBelow ? rect.bottom + 8 : rect.top - 8,
        flipBelow,
      });
    }
    setOpen(true);
  };

  const scheduleClose = () => {
    closeTimerRef.current = window.setTimeout(() => {
      setOpen(false);
    }, 120);
  };

  return (
    <span
      className="relative inline-block align-baseline"
      onMouseEnter={openPreview}
      onMouseLeave={scheduleClose}
    >
      <button
        ref={buttonRef}
        type="button"
        onFocus={openPreview}
        onBlur={scheduleClose}
        onClick={() => onInspect(citation)}
        aria-label={`Inspect citation ${citation.citationIndex} from ${citation.chunk.documentName}`}
        className="mx-0.5 inline-flex h-[18px] min-w-[18px] items-center justify-center rounded-md border border-[#C84BFF]/45 bg-[#5E23EB]/30 px-1 font-mono text-[10px] font-medium text-[#FF9BFF] align-middle transition-all hover:border-[#FF9BFF] hover:bg-[#C84BFF]/40 hover:shadow-[0_0_12px_rgba(255,155,255,0.35)] cursor-pointer"
      >
        {citation.citationIndex}
      </button>

      {open && (
        <div
          role="tooltip"
          onMouseEnter={openPreview}
          onMouseLeave={scheduleClose}
          style={{
            position: 'fixed',
            left: coords.left,
            top: coords.top,
            width: Math.min(316, window.innerWidth - 24),
            transform: coords.flipBelow ? 'translateY(0)' : 'translateY(-100%)',
          }}
          className="z-50"
        >
          <div
            onClick={() => {
              setOpen(false);
              onInspect(citation);
            }}
            className="animate-luna-popover rounded-xl border border-[#C84BFF]/35 bg-[#110C1F]/96 p-3.5 text-left shadow-[0_18px_48px_rgba(0,0,0,0.88),0_0_24px_-8px_rgba(200,75,255,0.45)] backdrop-blur-xl cursor-pointer transition-colors hover:border-[#FF9BFF]/60"
          >
            <div className="flex items-center justify-between gap-2">
              <div className="flex min-w-0 items-center gap-1.5">
                <span className="inline-flex h-4 shrink-0 items-center rounded bg-[#5E23EB]/50 px-1.5 font-mono text-[10px] font-semibold text-[#FF9BFF]">
                  [{citation.citationIndex}]
                </span>
                <span className="truncate text-[11px] font-semibold text-[#F4ECFF]">
                  {citation.chunk.documentName}
                </span>
              </div>
              <span className="shrink-0 font-mono text-[10px] text-[#FF9BFF]">
                {Math.round(citation.score * 100)}%
              </span>
            </div>

            <div className="mt-1 flex items-center gap-1.5 font-mono text-[10px] text-[#9E8FBC]">
              <span className="truncate">{citation.chunk.section}</span>
              <span>·</span>
              <span className="shrink-0">p.{citation.chunk.page}</span>
            </div>

            <p className="mt-2 line-clamp-4 text-xs leading-relaxed text-[#E3DAF2]">
              &ldquo;
              {highlightQuoteTerms(citation.chunk.text, citation.matchedTerms)}
              &rdquo;
            </p>

            <div className="mt-2.5 flex items-center justify-between border-t border-white/[0.06] pt-2 text-[10px] text-[#C84BFF]">
              <span>Click to open Source Inspector</span>
              <ArrowUpRight className="h-3 w-3" />
            </div>
          </div>
        </div>
      )}
    </span>
  );
}

function normalizeCitationMarkers(text: string): string {
  return text.replace(/【(\d+)(?:†[^】]*)?】/g, '[$1]');
}

function renderRichInline(
  text: string,
  citations: RetrievedChunk[] | undefined,
  onInspectCitation: (c: RetrievedChunk) => void
) {
  const segments = normalizeCitationMarkers(text).split(/<br\s*\/?>/gi);

  return segments.map((segment, segIdx) => {
    const tokens = segment.split(/(\*\*[^*]+\*\*|`[^`]+`|\[\d+\])/g);
    return (
      <Fragment key={segIdx}>
        {segIdx > 0 && <br />}
        {tokens.map((token, idx) => {
          if (token.startsWith('**') && token.endsWith('**')) {
            return (
              <strong key={idx} className="font-semibold text-white">
                {token.slice(2, -2)}
              </strong>
            );
          }
          if (token.startsWith('`') && token.endsWith('`')) {
            return (
              <code
                key={idx}
                className="rounded border border-white/[0.08] bg-[#1A132D] px-1.5 py-0.5 font-mono text-[12px] text-[#FF9BFF]"
              >
                {token.slice(1, -1)}
              </code>
            );
          }
          const citeMatch = token.match(/^\[(\d+)\]$/);
          if (citeMatch) {
            const num = Number(citeMatch[1]);
            const found = citations?.find((c) => c.citationIndex === num);
            if (found) {
              return (
                <CitationBadge
                  key={idx}
                  citation={found}
                  onInspect={onInspectCitation}
                />
              );
            }
          }
          return <Fragment key={idx}>{token}</Fragment>;
        })}
      </Fragment>
    );
  });
}

export default function ChatThread({
  messages,
  onInspectCitation,
}: ChatThreadProps) {
  const [copiedId, setCopiedId] = useState<string | null>(null);

  const handleCopy = async (id: string, text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedId(id);
      window.setTimeout(() => {
        setCopiedId((curr) => (curr === id ? null : curr));
      }, 1800);
    } catch {
      // ignore clipboard error
    }
  };

  return (
    <div className="mx-auto w-full max-w-3xl space-y-6 pb-8 pt-4">
      {messages.map((msg) => {
        if (msg.role === 'user') {
          return (
            <div
              key={msg.id}
              className="animate-luna-fade-up flex items-start justify-end gap-3"
            >
              <div className="max-w-[78%] rounded-2xl border border-[#5E23EB]/40 bg-[#1F153B]/90 px-4 py-2.5 text-sm leading-relaxed text-[#F5EEFF]">
                {msg.content}
              </div>
              <div className="mt-0.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-xl border border-[#5E23EB]/35 bg-[#1B1234] text-[#D884FF]">
                <User className="h-4 w-4" />
              </div>
            </div>
          );
        }

        const blocks = parseMarkdownBlocks(msg.content);

        return (
          <div
            key={msg.id}
            className="animate-luna-fade-up flex items-start gap-3"
          >
            <div className="mt-0.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-xl border border-[#C84BFF]/30 bg-[#1B1234] text-[#C84BFF]">
              <Bot className="h-4 w-4" />
            </div>

            <div className="group/card relative min-w-0 flex-1 max-w-[88%] rounded-2xl border border-white/[0.08] bg-[#110D1D]/90 px-5 py-4 backdrop-blur-md">
              {/* Quiet hover-reveal Copy button */}
              {!msg.isStreaming && msg.content && (
                <button
                  type="button"
                  onClick={() => handleCopy(msg.id, msg.content)}
                  aria-label="Copy response"
                  className="absolute right-3 top-3 flex items-center gap-1 rounded-lg border border-white/[0.08] bg-[#181229]/95 px-2 py-1 text-[11px] text-[#A99BBF] opacity-0 transition-all group-hover/card:opacity-100 focus:opacity-100 hover:border-[#C84BFF]/45 hover:text-[#FF9BFF] cursor-pointer"
                >
                  {copiedId === msg.id ? (
                    <>
                      <Check className="h-3 w-3 text-[#FF9BFF]" />
                      <span className="text-[#FF9BFF]">Copied</span>
                    </>
                  ) : (
                    <>
                      <Copy className="h-3 w-3" />
                      <span>Copy</span>
                    </>
                  )}
                </button>
              )}

              {msg.isStreaming && !msg.content ? (
                <div className="flex items-center gap-2.5 py-1 text-xs text-[#A99BBF]">
                  <span className="h-1.5 w-1.5 rounded-full bg-[#FF9BFF] animate-pulse" />
                  <span>Searching documents...</span>
                </div>
              ) : (
                <div className="space-y-3.5 text-sm leading-relaxed text-[#E7DFF4]">
                  {blocks.map((block, bIdx) => {
                    if (block.type === 'divider') {
                      return (
                        <hr
                          key={bIdx}
                          className="border-0 border-t border-white/[0.07] my-2"
                        />
                      );
                    }

                    if (block.type === 'code') {
                      return (
                        <div
                          key={bIdx}
                          className="overflow-x-auto rounded-xl border border-white/[0.08] bg-[#0D0A18]/90"
                        >
                          {block.language && (
                            <div className="border-b border-white/[0.06] px-3.5 py-1.5 font-mono text-[10px] uppercase tracking-wider text-[#9E8FBC]">
                              {block.language}
                            </div>
                          )}
                          <pre className="p-3.5 font-mono text-xs leading-relaxed text-[#E7DFF4]">
                            <code>{block.code}</code>
                          </pre>
                        </div>
                      );
                    }

                    if (block.type === 'heading') {
                      return (
                        <h3
                          key={bIdx}
                          className="pt-1 text-[13px] font-semibold tracking-wide text-[#F5E8FF]"
                        >
                          {renderRichInline(
                            block.text,
                            msg.citations,
                            onInspectCitation
                          )}
                        </h3>
                      );
                    }

                    if (block.type === 'callout') {
                      return (
                        <div
                          key={bIdx}
                          className="rounded-r-xl border border-white/[0.06] border-l-2 border-l-[#C84BFF] bg-gradient-to-r from-[#231444]/65 via-[#17102B]/70 to-[#140F24]/55 px-4 py-3"
                        >
                          <div className="mb-1 flex items-center gap-1.5 font-mono text-[10px] uppercase tracking-[0.14em] text-[#D884FF]">
                            <Sparkles className="h-3 w-3 text-[#FF9BFF]" />
                            <span>Study Note</span>
                          </div>
                          <div className="space-y-1.5 text-[13px] leading-relaxed text-[#EFE6FB]">
                            {block.lines.map((line, lIdx) => (
                              <p key={lIdx}>
                                {renderRichInline(
                                  line,
                                  msg.citations,
                                  onInspectCitation
                                )}
                              </p>
                            ))}
                          </div>
                        </div>
                      );
                    }

                    if (block.type === 'table') {
                      return (
                        <div
                          key={bIdx}
                          className="overflow-x-auto rounded-xl border border-white/[0.08] bg-[#0D0A18]/80"
                        >
                          <table className="w-full border-collapse text-left text-[13px]">
                            <thead>
                              <tr className="border-b border-white/[0.08] bg-[#18122B]/85">
                                {block.headers.map((header, hIdx) => (
                                  <th
                                    key={hIdx}
                                    className="px-3.5 py-2.5 text-xs font-semibold tracking-wide text-[#F3E5FF]"
                                  >
                                    {renderRichInline(
                                      header,
                                      msg.citations,
                                      onInspectCitation
                                    )}
                                  </th>
                                ))}
                              </tr>
                            </thead>
                            <tbody className="divide-y divide-white/[0.06]">
                              {block.rows.map((row, rIdx) => (
                                <tr
                                  key={rIdx}
                                  className="transition-colors hover:bg-white/[0.02]"
                                >
                                  {block.headers.map((_, cIdx) => (
                                    <td
                                      key={cIdx}
                                      className={`align-top px-3.5 py-3 leading-relaxed ${
                                        cIdx === 0
                                          ? 'font-medium text-[#F2E9FF] whitespace-nowrap'
                                          : 'text-[#DCD2EE]'
                                      }`}
                                    >
                                      {renderRichInline(
                                        row[cIdx] ?? '',
                                        msg.citations,
                                        onInspectCitation
                                      )}
                                    </td>
                                  ))}
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      );
                    }

                    if (block.type === 'list') {
                      return (
                        <div key={bIdx} className="space-y-1.5 pl-1">
                          {block.items.map((item, iIdx) => (
                            <div key={iIdx} className="flex gap-2.5">
                              {block.ordered ? (
                                <span className="mt-0.5 font-mono text-xs text-[#C84BFF]">
                                  {iIdx + 1}.
                                </span>
                              ) : (
                                <span className="mt-2 h-1.5 w-1.5 shrink-0 rounded-full bg-[#C84BFF]" />
                              )}
                              <p className="flex-1">
                                {renderRichInline(
                                  item,
                                  msg.citations,
                                  onInspectCitation
                                )}
                              </p>
                            </div>
                          ))}
                        </div>
                      );
                    }

                    return (
                      <p key={bIdx}>
                        {renderRichInline(
                          block.text,
                          msg.citations,
                          onInspectCitation
                        )}
                      </p>
                    );
                  })}

                  {msg.isStreaming && (
                    <span className="inline-block h-3.5 w-1 animate-pulse rounded-xs bg-[#FF9BFF] align-middle" />
                  )}
                </div>
              )}

              {/* Quiet inline source chips */}
              {!msg.isStreaming && msg.citations && msg.citations.length > 0 && (
                <div className="mt-4 flex flex-wrap items-center gap-1.5 border-t border-white/[0.06] pt-3">
                  {msg.citations.map((item) => (
                    <button
                      key={item.chunk.id}
                      type="button"
                      onClick={() => onInspectCitation(item)}
                      className="inline-flex max-w-[230px] items-center gap-1.5 rounded-lg border border-white/[0.08] bg-[#171127] px-2.5 py-1 text-[11px] text-[#BFB3D6] transition-colors hover:border-[#C84BFF]/50 hover:text-[#FF9BFF] cursor-pointer"
                    >
                      <span className="font-mono text-[10px] text-[#C84BFF]">
                        [{item.citationIndex}]
                      </span>
                      <FileText className="h-3 w-3 shrink-0 text-[#8F7FB0]" />
                      <span className="truncate">{item.chunk.documentName}</span>
                    </button>
                  ))}
                </div>
              )}
            </div>
          </div>
        );
      })}
    </div>
  );
}
