// Pure chat state: every SSE frame becomes one reducer action, so the logic is testable without a browser.
// Frames carry the id of the turn whose stream sent them: after its answer, a turn's stream stays open for
// Distill's "memory saved" frames, so they can arrive while the next turn is already streaming.
import type { SseMessage } from "../api/sse";
import type { AnswerEvent, ErrorEvent, StepEvent } from "../api/types";

export type Turn = {
  id: string;
  user: string;
  steps: StepEvent[];
  answer?: AnswerEvent;
  saved: StepEvent[];
  done: boolean;
  error?: string;
};

export type ChatState = { turns: Turn[]; status: "idle" | "streaming" | "error"; error?: string };

export type ChatAction =
  | { type: "send"; id: string; text: string }
  | { type: "message"; message: SseMessage; turnId?: string }
  | { type: "fail"; error: string; turnId?: string }
  | { type: "reset" };

export const initialChatState: ChatState = { turns: [], status: "idle" };

/** "Try again" is offered on a failed turn only while no other turn is streaming (one turn at a time). */
export function canRetry(state: ChatState, turn: Turn): boolean {
  return Boolean(turn.error) && state.status !== "streaming";
}

function indexOf(state: ChatState, turnId?: string): number {
  if (turnId === undefined) return state.turns.length - 1;
  return state.turns.findIndex((t) => t.id === turnId);
}

function parse<T>(data: string): T | null {
  try {
    return JSON.parse(data) as T;
  } catch {
    return null;
  }
}

export function chatReducer(state: ChatState, action: ChatAction): ChatState {
  if (action.type === "reset") return initialChatState;
  if (action.type === "send") {
    if (state.status === "streaming") return state; // one turn at a time per session
    return {
      turns: [...state.turns, { id: action.id, user: action.text, steps: [], saved: [], done: false }],
      status: "streaming",
    };
  }

  const i = indexOf(state, action.turnId);
  if (i < 0) return state;
  const isLast = i === state.turns.length - 1;
  const update = (fn: (t: Turn) => Turn, status?: ChatState["status"], error?: string): ChatState => {
    const turns = state.turns.slice();
    turns[i] = fn(turns[i]);
    // only the newest turn decides the chat's status: a late frame of an older turn never does
    if (!isLast || status === undefined) return { ...state, turns };
    return { ...state, turns, status, error };
  };

  if (action.type === "fail") {
    return update((t) => ({ ...t, done: true, error: action.error }), "error", action.error);
  }

  const { event, data } = action.message;
  if (event === "answer") {
    const answer = parse<AnswerEvent>(data);
    return answer ? update((t) => ({ ...t, answer }), "idle") : state;
  }
  if (event === "done") {
    const keep = state.status === "error" ? "error" : "idle";
    return update((t) => ({ ...t, done: true }), state.status === "streaming" ? keep : undefined);
  }
  if (event === "error") {
    const message = parse<ErrorEvent>(data)?.message ?? "Something went wrong.";
    return update((t) => ({ ...t, error: message }), "error", message);
  }
  const step = parse<StepEvent>(data);
  if (!step) return state;
  return update((t) => ({
    ...t,
    steps: [...t.steps, step],
    saved: event === "memory_saved" ? [...t.saved, step] : t.saved,
  }));
}
