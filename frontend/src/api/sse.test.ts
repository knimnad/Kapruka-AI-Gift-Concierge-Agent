import { describe, expect, it } from "vitest";
import { SseParser } from "./sse";

describe("SseParser", () => {
  it("parses one frame", () => {
    const p = new SseParser();
    expect(p.push('event: route\ndata: {"a":1}\n\n')).toEqual([{ event: "route", data: '{"a":1}' }]);
  });

  it("joins a frame split across two chunks", () => {
    const p = new SseParser();
    expect(p.push("event: answer\nda")).toEqual([]);
    expect(p.push('ta: {"answer":"hi"}\n\n')).toEqual([{ event: "answer", data: '{"answer":"hi"}' }]);
  });

  it("returns every frame of a chunk with two", () => {
    const p = new SseParser();
    const out = p.push("event: recall\ndata: {}\n\nevent: route\ndata: {}\n\n");
    expect(out.map((m) => m.event)).toEqual(["recall", "route"]);
  });

  it("handles CRLF line ends", () => {
    const p = new SseParser();
    expect(p.push("event: done\r\ndata: {}\r\n\r\n")).toEqual([{ event: "done", data: "{}" }]);
  });

  it("joins multi-line data with \n", () => {
    const p = new SseParser();
    expect(p.push("event: x\ndata: line1\ndata: line2\n\n")).toEqual([{ event: "x", data: "line1\nline2" }]);
  });
});
