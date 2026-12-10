import { describe, expect, it } from "vitest";
import type { SseMessage } from "../api/sse";
import { type ChatState, canRetry, chatReducer, initialChatState } from "./chatReducer";

const msg = (event: string, data: object): SseMessage => ({ event, data: JSON.stringify(data) });
const step = (name: string, summary = "ok") => msg(name, { step: name, status: "ok", summary, latency_ms: 5 });
const answer = msg("answer", { answer: "Here you go.", products: [], faq: null, used_facts: [], intents: ["faq"] });

function sent(): ChatState {
  return chatReducer(initialChatState, { type: "send", id: "t1", text: "a cake for my wife" });
}

describe("chatReducer", () => {
  it("send adds a streaming turn", () => {
    const s = sent();
    expect(s.status).toBe("streaming");
    expect(s.turns).toHaveLength(1);
    expect(s.turns[0]).toMatchObject({ id: "t1", user: "a cake for my wife", steps: [], saved: [], done: false });
  });

  it("step events append in order", () => {
    let s = sent();
    s = chatReducer(s, { type: "message", message: step("recall") });
    s = chatReducer(s, { type: "message", message: step("route") });
    expect(s.turns[0].steps.map((e) => e.step)).toEqual(["recall", "route"]);
  });

  it("answer sets the answer and idle status", () => {
    const s = chatReducer(sent(), { type: "message", message: answer });
    expect(s.turns[0].answer?.answer).toBe("Here you go.");
    expect(s.status).toBe("idle");
  });

  it("memory_saved after the answer goes to saved", () => {
    let s = chatReducer(sent(), { type: "message", message: answer });
    s = chatReducer(s, { type: "message", message: step("memory_saved", "wife: likes new → orchids") });
    expect(s.turns[0].saved.map((e) => e.summary)).toEqual(["wife: likes new → orchids"]);
    expect(s.turns[0].steps.map((e) => e.step)).toEqual(["memory_saved"]);
  });

  it("done marks the turn done", () => {
    let s = chatReducer(sent(), { type: "message", message: answer });
    s = chatReducer(s, { type: "message", message: msg("done", {}) });
    expect(s.turns[0].done).toBe(true);
    expect(s.status).toBe("idle");
  });

  it("error message sets error status", () => {
    const s = chatReducer(sent(), { type: "message", message: msg("error", { message: "Sorry" }) });
    expect(s.status).toBe("error");
    expect(s.error).toBe("Sorry");
  });
});

describe("chatReducer with two turns (final review I1, I2)", () => {
  it("late events of an earlier turn update that turn, not the newest", () => {
    let s = chatReducer(sent(), { type: "message", turnId: "t1", message: answer });
    s = chatReducer(s, { type: "send", id: "t2", text: "she also loves orchids" });
    s = chatReducer(s, { type: "message", turnId: "t1", message: step("memory_saved", "wife: likes new → orchids") });
    s = chatReducer(s, { type: "message", turnId: "t1", message: msg("done", {}) });
    expect(s.turns[0].saved.map((e) => e.summary)).toEqual(["wife: likes new → orchids"]);
    expect(s.turns[0].done).toBe(true);
    expect(s.turns[1].steps).toEqual([]);
    expect(s.status).toBe("streaming");
  });

  it("send while a turn is still streaming is ignored", () => {
    const s = chatReducer(sent(), { type: "send", id: "t2", text: "again" });
    expect(s.turns).toHaveLength(1);
  });

  it("canRetry is false while a turn streams", () => {
    let s = chatReducer(sent(), { type: "fail", turnId: "t1", error: "down" });
    expect(canRetry(s, s.turns[0])).toBe(true);
    s = chatReducer(s, { type: "send", id: "t2", text: "next" });
    expect(canRetry(s, s.turns[0])).toBe(false);
  });
});
