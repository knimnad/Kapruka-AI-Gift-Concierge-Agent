import { useCallback, useEffect, useReducer, useRef, useState } from "react";
import { streamChat } from "../api/client";
import { chatReducer, initialChatState } from "./chatReducer";

const newSessionId = () => crypto.randomUUID();

/** One chat session for one demo user: sends messages and folds the SSE stream into chat state. */
export function useChatStream(userId: string) {
  const [state, dispatch] = useReducer(chatReducer, initialChatState);
  const [sessionId, setSessionId] = useState(newSessionId);
  const abortRef = useRef<AbortController | null>(null);

  const newChat = useCallback(() => {
    abortRef.current?.abort();
    dispatch({ type: "reset" });
    setSessionId(newSessionId());
  }, []);

  useEffect(() => {
    newChat(); // a new user always starts a new session
  }, [userId, newChat]);

  useEffect(() => () => abortRef.current?.abort(), []);

  const send = useCallback(
    async (text: string) => {
      const message = text.trim();
      if (!message || !userId) return;
      abortRef.current?.abort();
      const ctrl = new AbortController();
      abortRef.current = ctrl;
      dispatch({ type: "send", id: crypto.randomUUID(), text: message });
      try {
        await streamChat(
          { user_id: userId, session_id: sessionId, message },
          (m) => dispatch({ type: "message", message: m }),
          ctrl.signal,
        );
      } catch (err) {
        if (ctrl.signal.aborted) return;
        dispatch({ type: "fail", error: `Could not reach the concierge (${(err as Error).message}).` });
      }
    },
    [userId, sessionId],
  );

  return { state, send, newChat, sessionId };
}
