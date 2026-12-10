import { useCallback, useEffect, useReducer, useRef, useState } from "react";
import { streamChat } from "../api/client";
import { chatReducer, initialChatState } from "./chatReducer";

const newSessionId = () => crypto.randomUUID();

/** One chat session for one demo user: sends messages and folds the SSE stream into chat state.
 *
 * One turn streams at a time. A turn's stream is never cut by the next message: after its answer it stays open
 * for Distill's "memory saved" frames, which the reducer files under that turn by id. Streams are aborted only
 * on "New chat", on a user change and on unmount.
 */
export function useChatStream(userId: string) {
  const [state, dispatch] = useReducer(chatReducer, initialChatState);
  const [sessionId, setSessionId] = useState(newSessionId);
  const streams = useRef(new Set<AbortController>());
  const stateRef = useRef(state);
  stateRef.current = state;

  const abortAll = useCallback(() => {
    streams.current.forEach((c) => c.abort());
    streams.current.clear();
  }, []);

  const newChat = useCallback(() => {
    abortAll();
    dispatch({ type: "reset" });
    setSessionId(newSessionId());
  }, [abortAll]);

  useEffect(() => {
    newChat(); // a new user always starts a new session
  }, [userId, newChat]);

  useEffect(() => abortAll, [abortAll]);

  const send = useCallback(
    async (text: string) => {
      const message = text.trim();
      if (!message || !userId || stateRef.current.status === "streaming") return;
      const ctrl = new AbortController();
      streams.current.add(ctrl);
      const turnId = crypto.randomUUID();
      dispatch({ type: "send", id: turnId, text: message });
      stateRef.current = { ...stateRef.current, status: "streaming" }; // a double click before re-render
      try {
        await streamChat(
          { user_id: userId, session_id: sessionId, message },
          (m) => dispatch({ type: "message", turnId, message: m }),
          ctrl.signal,
        );
      } catch (err) {
        if (!ctrl.signal.aborted) {
          dispatch({ type: "fail", turnId, error: `Could not reach the concierge (${(err as Error).message}).` });
        }
      } finally {
        streams.current.delete(ctrl);
      }
    },
    [userId, sessionId],
  );

  return { state, send, newChat, sessionId };
}
