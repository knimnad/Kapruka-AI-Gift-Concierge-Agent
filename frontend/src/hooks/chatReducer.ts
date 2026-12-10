// Pure chat state: every SSE frame becomes one reducer action, so the logic is testable without a browser.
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
  | { type: "message"; message: SseMessage }
  | { type: "fail"; error: string }
  | { type: "reset" };

export const initialChatState: ChatState = { turns: [], status: "idle" };

function updateLast(state: ChatState, fn: (t: Turn) => Turn): Turn[] {
  if (!state.turns.length) return state.turns;
  const turns = state.turns.slice();
  turns[turns.length - 1] = fn(turns[turns.length - 1]);
  return turns;
}

function parse<T>(data: string): T | null {
  try {
    return JSON.parse(data) as T;
  } catch {
    return null;
  }
}

export function chatReducer(state: ChatState, action: ChatAction): ChatState {
  switch (action.type) {
    case "send":
      return {
        turns: [...state.turns, { id: action.id, user: action.text, steps: [], saved: [], done: false }],
        status: "streaming",
      };
    case "reset":
      return initialChatState;
    case "fail":
      return {
        ...state,
        status: "error",
        error: action.error,
        turns: updateLast(state, (t) => ({ ...t, done: true, error: action.error })),
      };
    case "message": {
      const { event, data } = action.message;
      if (event === "answer") {
        const answer = parse<AnswerEvent>(data);
        if (!answer) return state;
        return { ...state, status: "idle", turns: updateLast(state, (t) => ({ ...t, answer })) };
      }
      if (event === "done") {
        const status = state.status === "error" ? "error" : "idle";
        return { ...state, status, turns: updateLast(state, (t) => ({ ...t, done: true })) };
      }
      if (event === "error") {
        const message = parse<ErrorEvent>(data)?.message ?? "Something went wrong.";
        return {
          ...state,
          status: "error",
          error: message,
          turns: updateLast(state, (t) => ({ ...t, error: message })),
        };
      }
      const step = parse<StepEvent>(data);
      if (!step) return state;
      return {
        ...state,
        turns: updateLast(state, (t) => ({
          ...t,
          steps: [...t.steps, step],
          saved: event === "memory_saved" ? [...t.saved, step] : t.saved,
        })),
      };
    }
  }
}
