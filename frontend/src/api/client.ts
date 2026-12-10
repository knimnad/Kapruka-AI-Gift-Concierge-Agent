import { SseParser, type SseMessage } from "./sse";
import type { ChatRequest, ProfileView, UserSummary } from "./types";

export const API_URL: string = import.meta.env.VITE_API_URL ?? "http://localhost:8000";

async function getJson<T>(path: string): Promise<T> {
  const r = await fetch(`${API_URL}${path}`);
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  return (await r.json()) as T;
}

export const getUsers = () => getJson<UserSummary[]>("/users");
export const getProfile = (userId: string) => getJson<ProfileView>(`/profiles/${encodeURIComponent(userId)}`);

/** POST /chat and call onMessage for every SSE frame until the stream ends. Throws on a non-2xx status. */
export async function streamChat(
  req: ChatRequest,
  onMessage: (m: SseMessage) => void,
  signal?: AbortSignal,
): Promise<void> {
  const r = await fetch(`${API_URL}/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(req),
    signal,
  });
  if (!r.ok || !r.body) throw new Error(`HTTP ${r.status}`);
  const reader = r.body.pipeThrough(new TextDecoderStream()).getReader();
  const parser = new SseParser();
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    parser.push(value).forEach(onMessage);
  }
}
