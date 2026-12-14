import type { ReactNode } from "react";
import { splitBold } from "../format";
import type { Turn } from "../hooks/chatReducer";
import { ProductCard } from "./ProductCard";
import { SourceLinks } from "./SourceLinks";

const URL_RE = /(https?:\/\/[^\s)]+)/g;

function withLinks(text: string): ReactNode[] {
  return text.split(URL_RE).map((part, i) =>
    i % 2 === 1 ? (
      <a key={i} href={part} target="_blank" rel="noreferrer" className="break-all text-kp-600 underline">
        {part}
      </a>
    ) : (
      splitBold(part).map((b, j) =>
        b.bold ? (
          <strong key={`${i}-${j}`} className="font-semibold text-kp-800">
            {b.text}
          </strong>
        ) : (
          <span key={`${i}-${j}`}>{b.text}</span>
        ),
      )
    ),
  );
}

/** Round gift avatar for the concierge (no Kapruka logo). */
export function BotAvatar({ small = false, online = false }: { small?: boolean; online?: boolean }) {
  const size = small ? "h-5 w-5 text-[11px]" : "h-10 w-10 text-lg";
  return (
    <span className="relative inline-flex shrink-0">
      <span className={`flex items-center justify-center rounded-full bg-gold-400 ${size}`} aria-hidden="true">
        🎁
      </span>
      {online && (
        <span className="absolute bottom-0 right-0 h-2.5 w-2.5 rounded-full bg-emerald-400 ring-2 ring-kp-700" />
      )}
    </span>
  );
}

function Typing() {
  return (
    <span className="inline-flex items-center gap-1 rounded-2xl rounded-tl-sm bg-white px-4 py-3 shadow-sm" aria-label="typing">
      {[0, 1, 2].map((i) => (
        <span key={i} className="typing-dot h-2 w-2 rounded-full bg-kp-400" style={{ animationDelay: `${i * 0.15}s` }} />
      ))}
    </span>
  );
}

/** One customer turn as the customer sees it: their message, then the concierge's reply. Logs live in the dev panel. */
export function MessageBubble({
  turn,
  canRetry,
  onRetry,
}: {
  turn: Turn;
  canRetry: boolean;
  onRetry: (text: string) => void;
}) {
  const a = turn.answer;
  return (
    <div className="space-y-3">
      <div className="flex justify-end">
        <p className="max-w-[85%] whitespace-pre-wrap rounded-2xl rounded-tr-sm bg-kp-600 px-4 py-2.5 text-sm text-white shadow-sm">
          {turn.user}
        </p>
      </div>
      <div className="space-y-1.5">
        <div className="flex items-center gap-1.5 text-xs text-slate-500">
          <BotAvatar small /> Gift Concierge
        </div>
        {a && (
          <div className="space-y-3">
            <p className="w-fit max-w-[92%] whitespace-pre-wrap rounded-2xl rounded-tl-sm bg-white px-4 py-2.5 text-sm leading-relaxed text-slate-800 shadow-sm">
              {withLinks(a.answer)}
            </p>
            {a.products.length > 0 && (
              <div className="grid grid-cols-2 gap-3 md:grid-cols-3">
                {a.products.map((p) => (
                  <ProductCard key={p.id} card={p} />
                ))}
              </div>
            )}
            <SourceLinks faq={a.faq} />
          </div>
        )}
        {!a && !turn.error && <Typing />}
        {turn.error && (
          <div className="flex w-fit items-center gap-3 rounded-2xl rounded-tl-sm bg-rose-50 px-4 py-2.5 text-sm text-rose-700">
            <span>Sorry, something went wrong. Please try again.</span>
            {canRetry && (
              <button
                onClick={() => onRetry(turn.user)}
                className="rounded-full border border-rose-300 px-3 py-0.5 text-xs hover:bg-rose-100"
              >
                Try again
              </button>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
