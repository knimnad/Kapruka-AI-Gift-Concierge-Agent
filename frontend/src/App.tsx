import { useEffect, useState } from "react";
import { getProfile, getUsers } from "./api/client";
import type { ProfileView, UserSummary } from "./api/types";
import { ChatWindow } from "./components/ChatWindow";
import { ProfileSidebar } from "./components/ProfileSidebar";
import { ThinkingPanel } from "./components/ThinkingPanel";
import { UserSelector } from "./components/UserSelector";
import { useChatStream } from "./hooks/useChatStream";

export default function App() {
  const [users, setUsers] = useState<UserSummary[]>([]);
  const [userId, setUserId] = useState("");
  const [apiDown, setApiDown] = useState(false);
  const [profile, setProfile] = useState<ProfileView | null>(null);
  const [panel, setPanel] = useState<"none" | "profiles" | "thinking">("none");
  const { state, send, newChat } = useChatStream(userId);

  useEffect(() => {
    getUsers()
      .then((u) => {
        setUsers(u);
        if (u.length) setUserId(u[0].user_id);
      })
      .catch(() => setApiDown(true));
  }, []);

  // re-read the profile when the user changes and whenever Distill saves a new fact
  const savedCount = state.turns.reduce((n, t) => n + t.saved.length, 0);
  useEffect(() => {
    if (!userId) return;
    let live = true;
    getProfile(userId)
      .then((p) => live && setProfile(p))
      .catch(() => live && setProfile(null));
    return () => {
      live = false;
    };
  }, [userId, savedCount]);

  const current = state.turns[state.turns.length - 1];
  const sidebar = (
    <div className="space-y-4 p-4">
      <UserSelector users={users} value={userId} onChange={setUserId} />
      <h2 className="text-xs font-semibold uppercase tracking-wide text-slate-500">Recipients</h2>
      <ProfileSidebar profile={profile} />
    </div>
  );
  const thinking = <ThinkingPanel turn={current} streaming={state.status === "streaming"} />;

  return (
    <div className="flex h-dvh flex-col text-slate-900">
      <header className="flex items-center justify-between gap-3 border-b border-slate-200 bg-white px-4 py-3">
        <div>
          <h1 className="text-lg font-semibold text-teal-800">🎁 Gift-Concierge</h1>
          <p className="text-xs text-slate-500">Student prototype — not affiliated with Kapruka</p>
        </div>
        <button onClick={newChat} className="rounded-lg border border-slate-300 px-3 py-1.5 text-sm hover:bg-slate-50">
          New chat
        </button>
      </header>

      {apiDown && (
        <div className="bg-rose-50 px-4 py-2 text-sm text-rose-800">
          API not reachable — start it with <code className="font-mono">make api</code>
        </div>
      )}

      <div className="flex gap-2 border-b border-slate-200 bg-white px-4 py-2 lg:hidden">
        {(["profiles", "thinking"] as const).map((p) => (
          <button
            key={p}
            onClick={() => setPanel(panel === p ? "none" : p)}
            className={`rounded-full px-3 py-1 text-xs ${panel === p ? "bg-teal-700 text-white" : "bg-slate-100 text-slate-700"}`}
          >
            {p === "profiles" ? "Profiles" : "Thinking…"}
          </button>
        ))}
      </div>
      {panel !== "none" && (
        <div className="max-h-[45dvh] overflow-y-auto border-b border-slate-200 bg-slate-50 lg:hidden">
          {panel === "profiles" ? sidebar : thinking}
        </div>
      )}

      <main className="flex min-h-0 flex-1">
        <aside className="hidden w-72 shrink-0 overflow-y-auto border-r border-slate-200 bg-slate-50 lg:block">
          {sidebar}
        </aside>
        <ChatWindow state={state} onSend={send} />
        <div className="hidden w-80 shrink-0 border-l border-slate-200 bg-white lg:block">{thinking}</div>
      </main>
    </div>
  );
}
