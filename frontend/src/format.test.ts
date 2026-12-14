import { describe, expect, it } from "vitest";
import { splitBold } from "./format";

describe("splitBold", () => {
  it("marks **text** as bold and keeps the rest", () => {
    expect(splitBold("I recommend the **Ugreen Finder** for LKR 8,250.")).toEqual([
      { text: "I recommend the ", bold: false },
      { text: "Ugreen Finder", bold: true },
      { text: " for LKR 8,250.", bold: false },
    ]);
  });
  it("leaves text without stars alone", () => {
    expect(splitBold("plain")).toEqual([{ text: "plain", bold: false }]);
  });
});
