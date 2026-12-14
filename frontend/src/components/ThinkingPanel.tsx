import { useEffect, useRef } from "react";
import type { StepEvent } from "../api/types";
import type { Turn } from "../hooks/chatReducer";

const NAMES: Record<string, string> = {
  recall: "Memory recall",
  route: "Router",
  constraints: "Turn constraints",
  catalog: "Catalog search",
  crag_retry: "CRAG retry",
  faq: "FAQ search",
  cache_hit: "Answer cache",
  web_search: "Live web search",
  logistics: "Delivery check",
  direct: "Memory answer",
  clarify: "Ask first",
  chat: "Chat reply",
  synthesise: "Draft answer",
  reflect: "Reflect (check)",
  revise: "Revise",
  save_memory: "Save chat",
  memory_saved: "Memory saved",
  distill: "Distill",
};

const DOT: Record<StepEvent["status"], string> = {
  ok: "bg-emerald-500",
  skipped: "bg-slate-300",
  error: "bg-rose-500",
};

function Step({ s }: { s: StepEvent }) {
  const hasData = s.data && Object.keys(s.data).length > 0;
  return (
    <li className="flex gap-2 text-xs">
      <span className={`mt-1 h-2 w-2 shrink-0 rounded-full ${DOT[s.status]}`} />
      <div className="min-w-0 flex-1">
        <div className="flex items-baseline justify-between gap-2">
          <span className="font-medium text-slate-800">{NAMES[s.step] ?? s.step}</span>
          <span className="shrink-0 font-mono text-[11px] text-slate-400">{(s.latency_ms / 1000).toFixed(2)} s</span>
        </div>
        <div className="break-words text-slate-600">{s.summary}</div>
        {hasData && (
          <details className="mt-0.5">
            <summary className="cursor-pointer text-[11px] text-kp-600">data</summary>
            <pre className="mt-1 max-h-48 overflow-auto rounded bg-slate-900 p-2 font-mono text-[10px] text-slate-100">
              {JSON.stringify(s.data, null, 2)}
            </pre>
          </details>
        )}
      </div>
    </li>
  );
}

/** Every step of every turn in this chat, newest at the bottom (developer log). */
export function StepLog({ turns, streaming }: { turns: Turn[]; streaming: boolean }) {
  const endRef = useRef<HTMLDivElement>(null);
  const count = turns.reduce((n, t) => n + t.steps.length, 0);
  useEffect(() => {
    endRef.current?.scrollIntoView({ block: "end" });
  }, [count, turns.length]);

  if (!turns.length) return <p className="text-xs text-slate-500">Each step of the agent shows here as it happens.</p>;
  return (
    <div className="space-y-4">
      {turns.map((t, i) => {
        const total = t.steps.reduce((n, s) => n + s.latency_ms, 0);
        const live = streaming && i === turns.length - 1 && !t.answer;
        return (
          <section key={t.id} className="rounded-lg border border-slate-200 bg-white p-3">
            <header className="mb-2 flex items-start justify-between gap-2 border-b border-slate-100 pb-2">
              <p className="min-w-0 text-xs text-slate-700">
                <span className="mr-1 font-mono text-[11px] text-kp-600">#{i + 1}</span>
                <span className="italic">“{t.user}”</span>
              </p>
              {live ? (
                <span className="mt-0.5 h-3 w-3 shrink-0 animate-spin rounded-full border-2 border-kp-500 border-t-transparent" />
              ) : (
                <span className="shrink-0 font-mono text-[11px] text-slate-400">{(total / 1000).toFixed(1)} s</span>
              )}
            </header>
            <ol className="space-y-2">
              {t.steps.map((s, j) => (
                <Step key={j} s={s} />
              ))}
            </ol>
            {t.error && <p className="mt-2 text-xs text-rose-700">✗ {t.error}</p>}
            {t.done && !t.error && <p className="mt-2 text-[11px] text-slate-400">✓ done</p>}
          </section>
        );
      })}
      <div ref={endRef} />
    </div>
  );
}
