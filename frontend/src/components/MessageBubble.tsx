import type { ReactNode } from "react";
import type { Turn } from "../hooks/chatReducer";
import { MemoryBadge } from "./MemoryBadge";
import { MemorySavedNote } from "./MemorySavedNote";
import { ProductCard } from "./ProductCard";
import { SourceLinks } from "./SourceLinks";

const URL_RE = /(https?:\/\/[^\s)]+)/g;

function withLinks(text: string): ReactNode[] {
  return text.split(URL_RE).map((part, i) =>
    i % 2 === 1 ? (
      <a key={i} href={part} target="_blank" rel="noreferrer" className="break-all text-teal-700 underline">
        {part}
      </a>
    ) : (
      part
    ),
  );
}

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
        <p className="max-w-[85%] whitespace-pre-wrap rounded-2xl rounded-br-sm bg-teal-700 px-4 py-2 text-sm text-white">
          {turn.user}
        </p>
      </div>
      {a && (
        <div className="max-w-full space-y-3 rounded-2xl rounded-bl-sm bg-white px-4 py-3 shadow-sm ring-1 ring-slate-200">
          <p className="whitespace-pre-wrap text-sm leading-relaxed text-slate-800">{withLinks(a.answer)}</p>
          {a.products.length > 0 && (
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-3">
              {a.products.map((p) => (
                <ProductCard key={p.id} card={p} />
              ))}
            </div>
          )}
          <SourceLinks faq={a.faq} />
          <MemoryBadge facts={a.used_facts} />
          <MemorySavedNote saved={turn.saved} />
        </div>
      )}
      {!a && !turn.error && (
        <div className="flex items-center gap-2 text-sm text-slate-500">
          <span className="h-3 w-3 animate-spin rounded-full border-2 border-teal-600 border-t-transparent" />
          Thinking… ({turn.steps.length} step{turn.steps.length === 1 ? "" : "s"})
        </div>
      )}
      {turn.error && (
        <div className="flex items-center gap-3 text-sm text-rose-700">
          <span>{turn.error}</span>
          {canRetry && (
            <button
              onClick={() => onRetry(turn.user)}
              className="rounded border border-rose-300 px-2 py-0.5 hover:bg-rose-50"
            >
              Try again
            </button>
          )}
        </div>
      )}
    </div>
  );
}
