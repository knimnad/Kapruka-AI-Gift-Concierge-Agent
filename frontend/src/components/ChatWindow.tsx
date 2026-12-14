import { type FormEvent, useEffect, useRef, useState } from "react";
import { type ChatState, canRetry } from "../hooks/chatReducer";
import { BotAvatar, MessageBubble } from "./MessageBubble";

// Quick replies: each one sends a normal message, so the agent handles it like typed text.
const QUICK = [
  { label: "🎂 Find a birthday gift", text: "I need a birthday gift" },
  { label: "🚚 Delivery details", text: "How does delivery work? Which areas do you deliver to and how long does it take?" },
  { label: "💳 Payment & returns", text: "What payment methods can I use, and what is your return policy?" },
  { label: "👋 Hi", text: "Hi" },
];

function SendIcon() {
  return (
    <svg viewBox="0 0 24 24" className="h-5 w-5" fill="currentColor" aria-hidden="true">
      <path d="M3.4 20.4 21.85 12.5a.55.55 0 0 0 0-1L3.4 3.6a.5.5 0 0 0-.7.6L5.3 11 15 12 5.3 13l-2.6 6.8a.5.5 0 0 0 .7.6Z" />
    </svg>
  );
}

function Welcome({ name, onSend, busy }: { name: string | null; onSend: (t: string) => void; busy: boolean }) {
  return (
    <div className="space-y-2">
      <div className="flex items-center gap-1.5 text-xs text-slate-500">
        <BotAvatar small /> Gift Concierge
      </div>
      <p className="w-fit max-w-[85%] rounded-2xl rounded-tl-sm bg-white px-4 py-2.5 text-sm text-slate-800 shadow-sm">
        Hello{name ? ` ${name}` : " there"}! 👋 It's nice to meet you!
      </p>
      <p className="w-fit max-w-[85%] rounded-2xl rounded-tl-sm bg-white px-4 py-2.5 text-sm text-slate-800 shadow-sm">
        I can find a gift from Kapruka, check delivery to any district in Sri Lanka, or answer questions about
        ordering. What brings you here today? 🎁
      </p>
      <div className="flex flex-col items-center gap-2 pt-2">
        {QUICK.map((q) => (
          <button
            key={q.label}
            disabled={busy}
            onClick={() => onSend(q.text)}
            className="rounded-full border border-kp-500 bg-white px-4 py-1.5 text-sm font-medium text-kp-700 transition hover:bg-kp-600 hover:text-white disabled:opacity-40"
          >
            {q.label}
          </button>
        ))}
      </div>
    </div>
  );
}

export function ChatWindow({
  state,
  onSend,
  onNewChat,
  customerName,
  ready,
  apiDown,
}: {
  state: ChatState;
  onSend: (text: string) => void;
  onNewChat: () => void;
  customerName: string | null;
  ready: boolean; // the demo customers are loaded, so a message can be sent
  apiDown: boolean;
}) {
  const [text, setText] = useState("");
  const endRef = useRef<HTMLDivElement>(null);
  const busy = state.status === "streaming" || !ready;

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
    <section className="flex h-full min-h-0 w-full flex-col overflow-hidden bg-white sm:rounded-2xl sm:shadow-xl sm:ring-1 sm:ring-kp-900/10">
      <header className="flex items-center gap-3 bg-gradient-to-r from-kp-700 to-kp-600 px-4 py-3 text-white">
        <BotAvatar online />
        <div className="min-w-0 flex-1">
          <h1 className="truncate text-base font-semibold">Kapruka Gift Concierge</h1>
          <p className="flex items-center gap-1.5 text-xs text-kp-100">
            <span className="h-2 w-2 rounded-full bg-emerald-400" /> Online
          </p>
        </div>
        <button
          onClick={onNewChat}
          title="Start a new chat"
          className="rounded-full px-3 py-1 text-xs font-medium text-white/90 ring-1 ring-white/40 hover:bg-white/10"
        >
          New chat
        </button>
      </header>

      <div className="min-h-0 flex-1 space-y-5 overflow-y-auto bg-kp-50 px-4 py-5">
        <Welcome name={customerName} onSend={onSend} busy={busy} />
        {!ready && (
          <p className="mx-auto w-fit rounded-full bg-white px-4 py-1.5 text-xs text-slate-500 shadow-sm">
            {apiDown ? "Can't reach the concierge yet. Retrying every few seconds…" : "Connecting to the concierge…"}
          </p>
        )}
        {state.turns.map((t) => (
          <MessageBubble key={t.id} turn={t} canRetry={canRetry(state, t)} onRetry={onSend} />
        ))}
        <div ref={endRef} />
      </div>

      <form onSubmit={submit} className="flex items-center gap-2 border-t border-slate-200 bg-white px-4 py-3">
        <input
          value={text}
          onChange={(e) => setText(e.target.value)}
          maxLength={2000}
          placeholder="Type your message here"
          className="min-w-0 flex-1 bg-transparent text-sm text-slate-800 outline-none placeholder:text-slate-400"
        />
        <button
          type="submit"
          aria-label="Send"
          disabled={busy || !text.trim()}
          className="rounded-full p-2 text-kp-600 transition hover:bg-kp-50 disabled:text-slate-300"
        >
          <SendIcon />
        </button>
      </form>
      <p className="bg-slate-50 py-1.5 text-center text-[11px] text-slate-400">
        Powered by <span className="font-medium text-kp-600">Gift Concierge</span> · student prototype, not an
        official Kapruka service
      </p>
    </section>
  );
}
