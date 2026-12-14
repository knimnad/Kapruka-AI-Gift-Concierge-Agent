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

export function ThinkingPanel({ turn, streaming }: { turn: Turn | undefined; streaming: boolean }) {
  return (
    <aside className="flex h-full flex-col">
      <h2 className="flex items-center gap-2 border-b border-slate-200 px-4 py-3 text-sm font-semibold text-slate-800">
        Thinking…
        {streaming && <span className="h-3 w-3 animate-spin rounded-full border-2 border-teal-600 border-t-transparent" />}
      </h2>
      <ol className="min-h-0 flex-1 space-y-2 overflow-y-auto p-4">
        {!turn && <li className="text-xs text-slate-500">Each step of the agent shows here as it happens.</li>}
        {turn?.steps.map((s, i) => (
          <li key={i} className="flex gap-2 text-xs">
            <span className={`mt-1 h-2 w-2 shrink-0 rounded-full ${DOT[s.status]}`} />
            <div className="min-w-0">
              <div className="flex gap-2">
                <span className="font-medium text-slate-800">{NAMES[s.step] ?? s.step}</span>
                <span className="text-slate-400">{(s.latency_ms / 1000).toFixed(1)} s</span>
              </div>
              <div className="break-words text-slate-600">{s.summary}</div>
            </div>
          </li>
        ))}
        {turn?.done && <li className="pt-1 text-xs text-slate-400">✓ done</li>}
      </ol>
    </aside>
  );
}
