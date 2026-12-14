import { describe, expect, it } from "vitest";
import { splitBold, splitLinks } from "./format";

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

describe("splitLinks", () => {
  it("turns a markdown link into its label and url", () => {
    expect(splitLinks("See [Kapruka Cake FAQs](https://www.kapruka.com/shop/cake-faqs/) here.")).toEqual([
      { text: "See " },
      { text: "Kapruka Cake FAQs", url: "https://www.kapruka.com/shop/cake-faqs/" },
      { text: " here." },
    ]);
  });
  it("turns a bare url into a link", () => {
    expect(splitLinks("Go to https://www.kapruka.com/shop/faq now")).toEqual([
      { text: "Go to " },
      { text: "https://www.kapruka.com/shop/faq", url: "https://www.kapruka.com/shop/faq" },
      { text: " now" },
    ]);
  });
});
