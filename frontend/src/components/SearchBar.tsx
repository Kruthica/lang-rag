import { useRef, useState } from 'react';
import { Loader2, Send } from 'lucide-react';

interface SearchBarProps {
  value: string;
  onChange: (value: string) => void;
  onSubmit: () => void;
  isBusy: boolean;
  placeholder?: string;
}

export default function SearchBar({
  value,
  onChange,
  onSubmit,
  isBusy,
  placeholder = 'Ask a question about your documents...',
}: SearchBarProps) {
  const [focused, setFocused] = useState(false);
  const shellRef = useRef<HTMLDivElement | null>(null);

  const handleKeyDown = (e: React.KeyboardEvent<HTMLInputElement>) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      if (value.trim() && !isBusy) {
        onSubmit();
      }
    }
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    const el = shellRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    el.style.setProperty('--mx', `${x.toFixed(1)}px`);
    el.style.setProperty('--my', `${y.toFixed(1)}px`);
    el.style.setProperty('--spot-opacity', '1');
  };

  const handlePointerLeave = () => {
    const el = shellRef.current;
    if (!el) return;
    el.style.setProperty('--spot-opacity', focused ? '0.45' : '0');
  };

  return (
    <div className="flex w-full items-center gap-2.5">
      <div
        ref={shellRef}
        onPointerMove={handlePointerMove}
        onPointerEnter={handlePointerMove}
        onPointerLeave={handlePointerLeave}
        className="luna-search-shell flex-1"
        data-focused={focused ? 'true' : 'false'}
      >
        <div className="luna-search-inner flex items-center px-4 py-3">
          {/* Base subtle sheen */}
          <div
            aria-hidden="true"
            className="pointer-events-none absolute inset-x-10 top-0 h-[1px] bg-gradient-to-r from-transparent via-[#FF9BFF]/45 to-transparent"
          />
          {/* Cursor-tracking specular glass reflection & top-edge glint */}
          <div aria-hidden="true" className="luna-search-specular" />
          <div aria-hidden="true" className="luna-search-rim-glint" />

          <input
            type="text"
            value={value}
            onFocus={() => {
              setFocused(true);
              shellRef.current?.style.setProperty('--spot-opacity', '0.55');
            }}
            onBlur={() => {
              setFocused(false);
              shellRef.current?.style.setProperty('--spot-opacity', '0');
            }}
            onChange={(e) => onChange(e.target.value)}
            onKeyDown={handleKeyDown}
            disabled={isBusy}
            placeholder={placeholder}
            className="relative z-10 w-full bg-transparent text-sm text-[#F2ECF9] placeholder:text-[#A99BBF]/65 focus:outline-none disabled:opacity-55"
          />
        </div>
      </div>

      <button
        type="button"
        onClick={onSubmit}
        disabled={!value.trim() || isBusy}
        aria-label="Send message"
        className="luna-glow-pill flex h-[46px] w-[46px] shrink-0 items-center justify-center rounded-xl text-white transition-all active:scale-95 disabled:opacity-40 disabled:shadow-none disabled:cursor-not-allowed cursor-pointer"
      >
        {isBusy ? (
          <Loader2 className="h-4 w-4 animate-spin" />
        ) : (
          <Send className="h-4 w-4" />
        )}
      </button>
    </div>
  );
}
