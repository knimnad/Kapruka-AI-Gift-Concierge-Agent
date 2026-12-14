import { useEffect, useState } from "react";
import { getProfile, getUsers } from "./api/client";
import type { ProfileView, UserSummary } from "./api/types";
import { ChatWindow } from "./components/ChatWindow";
import { DevPanel } from "./components/DevPanel";
import { useChatStream } from "./hooks/useChatStream";

/** Left: the chat exactly as a customer sees it. Right: every developer log (steps, memory, profiles). */
export default function App() {
  const [users, setUsers] = useState<UserSummary[]>([]);
  const [userId, setUserId] = useState("");
  const [apiDown, setApiDown] = useState(false);
  const [profile, setProfile] = useState<ProfileView | null>(null);
  const [logsOpen, setLogsOpen] = useState(false); // small screens: the dev panel slides over the chat
  const { state, send, newChat, sessionId } = useChatStream(userId);

  // load the demo customers; if the API is not up yet (or restarting), try again every 3 s until it answers
  useEffect(() => {
    let live = true;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const load = () =>
      getUsers()
        .then((u) => {
          if (!live) return;
          setApiDown(false);
          setUsers(u);
          if (u.length) setUserId(u[0].user_id);
        })
        .catch(() => {
          if (!live) return;
          setApiDown(true);
          timer = setTimeout(load, 3000);
        });
    load();
    return () => {
      live = false;
      clearTimeout(timer);
    };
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

  const fullName = users.find((u) => u.user_id === userId)?.name ?? null;
  const firstName = fullName ? fullName.split(" ")[0] : null;
  const panel = (
    <DevPanel
      state={state}
      users={users}
      userId={userId}
      onUserChange={setUserId}
      profile={profile}
      sessionId={sessionId}
      apiDown={apiDown}
    />
  );

  return (
    <div className="flex h-dvh bg-gradient-to-br from-kp-100 via-kp-50 to-gold-300/30 text-slate-900">
      <main className="flex min-w-0 flex-1 justify-center sm:p-6">
        <div className="h-full w-full max-w-3xl">
          <ChatWindow
            state={state}
            onSend={send}
            onNewChat={newChat}
            customerName={firstName}
            ready={Boolean(userId)}
            apiDown={apiDown}
          />
        </div>
      </main>

      <div className="hidden w-[420px] shrink-0 border-l border-slate-200 lg:block">{panel}</div>

      <button
        onClick={() => setLogsOpen(true)}
        className="fixed bottom-24 right-4 rounded-full bg-slate-900 px-3 py-2 text-xs font-medium text-white shadow-lg lg:hidden"
      >
        🛠 Logs
      </button>
      {logsOpen && (
        <div className="fixed inset-0 z-20 flex lg:hidden">
          <button aria-label="Close logs" onClick={() => setLogsOpen(false)} className="flex-1 bg-black/40" />
          <div className="relative h-full w-[90vw] max-w-[420px]">
            {panel}
            <button
              onClick={() => setLogsOpen(false)}
              className="absolute -left-10 top-3 rounded-full bg-slate-900 px-2.5 py-1 text-sm text-white"
              aria-label="Close"
            >
              ✕
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
