import { type ReactNode, useState } from "react";
import type { ProfileView, UserSummary } from "../api/types";
import type { ChatState, Turn } from "../hooks/chatReducer";
import { MemoryBadge } from "./MemoryBadge";
import { MemorySavedNote } from "./MemorySavedNote";
import { ProfileSidebar } from "./ProfileSidebar";
import { StepLog } from "./ThinkingPanel";
import { UserSelector } from "./UserSelector";

type Tab = "steps" | "memory" | "profiles";

function Pill({ children, tone }: { children: ReactNode; tone: string }) {
  return <span className={`rounded-full px-2 py-0.5 text-[11px] ${tone}`}>{children}</span>;
}

/** Per turn: what memory was used and saved, the intents, the FAQ cache / web badges and the trace link. */
function MemoryLog({ turns }: { turns: Turn[] }) {
  if (!turns.length) return <p className="text-xs text-slate-500">Memory found and saved in each turn shows here.</p>;
  return (
    <div className="space-y-3">
      {turns.map((t, i) => {
        const a = t.answer;
        const nothing = !a?.used_facts.length && !t.saved.length;
        return (
          <section key={t.id} className="space-y-2 rounded-lg border border-slate-200 bg-white p-3">
            <p className="text-xs text-slate-700">
              <span className="mr-1 font-mono text-[11px] text-kp-600">#{i + 1}</span>
              <span className="italic">“{t.user}”</span>
            </p>
            {a && (
              <div className="flex flex-wrap gap-1">
                {a.intents.map((x) => (
                  <Pill key={x} tone="bg-kp-100 text-kp-800">
                    {x}
                  </Pill>
                ))}
                {a.faq?.from_cache && <Pill tone="bg-sky-100 text-sky-800">From cache</Pill>}
                {a.faq?.live_web && <Pill tone="bg-orange-100 text-orange-800">Live from kapruka.com</Pill>}
                {a.products.length > 0 && <Pill tone="bg-slate-100 text-slate-700">{a.products.length} product(s)</Pill>}
              </div>
            )}
            {a && <MemoryBadge facts={a.used_facts} />}
            <MemorySavedNote saved={t.saved} />
            {a && nothing && <p className="text-[11px] text-slate-400">No saved memory used or stored.</p>}
            {a?.trace_url && (
              <a href={a.trace_url} target="_blank" rel="noreferrer" className="text-[11px] text-kp-600 hover:underline">
                Open LangFuse trace ↗
              </a>
            )}
          </section>
        );
      })}
    </div>
  );
}

export function DevPanel({
  state,
  users,
  userId,
  onUserChange,
  profile,
  sessionId,
  apiDown,
}: {
  state: ChatState;
  users: UserSummary[];
  userId: string;
  onUserChange: (id: string) => void;
  profile: ProfileView | null;
  sessionId: string;
  apiDown: boolean;
}) {
  const [tab, setTab] = useState<Tab>("steps");
  const streaming = state.status === "streaming";
  const saved = state.turns.reduce((n, t) => n + t.saved.length, 0);
  const tabs: { id: Tab; label: string }[] = [
    { id: "steps", label: "Steps" },
    { id: "memory", label: saved ? `Memory (${saved} saved)` : "Memory" },
    { id: "profiles", label: `Profiles${profile ? ` (${profile.recipients.length})` : ""}` },
  ];

  return (
    <aside className="flex h-full min-h-0 flex-col bg-slate-50">
      <div className="space-y-3 bg-slate-900 px-4 py-3 text-slate-100">
        <div className="flex items-center justify-between">
          <h2 className="flex items-center gap-2 text-sm font-semibold">
            🛠 Developer logs
            {streaming && (
              <span className="h-3 w-3 animate-spin rounded-full border-2 border-gold-400 border-t-transparent" />
            )}
          </h2>
          <span className="font-mono text-[10px] text-slate-400" title={sessionId}>
            session {sessionId.slice(0, 8)}
          </span>
        </div>
        <p className="text-[11px] text-slate-400">For the demo and grading only: customers never see this panel.</p>
        <UserSelector users={users} value={userId} onChange={onUserChange} dark />
        {apiDown && (
          <p className="rounded bg-rose-900/60 px-2 py-1 text-xs text-rose-100">
            API not reachable: start it with <code className="font-mono">make api</code>
          </p>
        )}
      </div>
      <nav className="flex border-b border-slate-200 bg-white">
        {tabs.map((t) => (
          <button
            key={t.id}
            onClick={() => setTab(t.id)}
            className={`flex-1 border-b-2 px-2 py-2 text-xs font-medium ${
              tab === t.id ? "border-kp-600 text-kp-700" : "border-transparent text-slate-500 hover:text-slate-700"
            }`}
          >
            {t.label}
          </button>
        ))}
      </nav>
      <div className="min-h-0 flex-1 overflow-y-auto p-3">
        {tab === "steps" && <StepLog turns={state.turns} streaming={streaming} />}
        {tab === "memory" && <MemoryLog turns={state.turns} />}
        {tab === "profiles" && <ProfileSidebar profile={profile} />}
      </div>
    </aside>
  );
}
