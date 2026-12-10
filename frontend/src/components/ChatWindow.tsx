import { type FormEvent, useEffect, useRef, useState } from "react";
import { type ChatState, canRetry } from "../hooks/chatReducer";
import { MessageBubble } from "./MessageBubble";

const EXAMPLES = [
  "I need a cake for my wife's birthday this Sunday. Same as last year.",
  "Can I pay cash on delivery?",
  "Flowers for my mother in Kandy, delivered by Friday",
];

export function ChatWindow({ state, onSend }: { state: ChatState; onSend: (text: string) => void }) {
  const [text, setText] = useState("");
  const endRef = useRef<HTMLDivElement>(null);
  const busy = state.status === "streaming";

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [state.turns]);

  function submit(e: FormEvent) {
    e.preventDefault();
    if (!text.trim() || busy) return;
    onSend(text);
    setText("");
  }

  return (
    <section className="flex min-h-0 flex-1 flex-col">
      <div className="min-h-0 flex-1 space-y-6 overflow-y-auto p-4">
        {state.turns.length === 0 && (
          <div className="mx-auto max-w-md pt-10 text-center text-sm text-slate-500">
            <p className="mb-3">Ask for a gift, a delivery date or a question about ordering.</p>
            <div className="space-y-2">
              {EXAMPLES.map((ex) => (
                <button
                  key={ex}
                  onClick={() => onSend(ex)}
                  className="block w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-left hover:border-teal-400"
                >
                  {ex}
                </button>
              ))}
            </div>
          </div>
        )}
        {state.turns.map((t) => (
          <MessageBubble key={t.id} turn={t} canRetry={canRetry(state, t)} onRetry={onSend} />
        ))}
        <div ref={endRef} />
      </div>
      <form onSubmit={submit} className="flex gap-2 border-t border-slate-200 bg-white p-3">
        <input
          value={text}
          onChange={(e) => setText(e.target.value)}
          maxLength={2000}
          placeholder="Type a message…"
          className="flex-1 rounded-lg border border-slate-300 px-3 py-2 text-sm outline-none focus:border-teal-500"
        />
        <button
          type="submit"
          disabled={busy || !text.trim()}
          className="rounded-lg bg-teal-700 px-4 py-2 text-sm font-medium text-white disabled:opacity-40"
        >
          {busy ? "…" : "Send"}
        </button>
      </form>
    </section>
  );
}
