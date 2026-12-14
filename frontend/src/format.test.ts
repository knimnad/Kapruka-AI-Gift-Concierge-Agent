import { describe, expect, it } from "vitest";
import { linkLabel, splitBold, splitLinks } from "./format";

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
  it("turns a bare url into a named link", () => {
    expect(splitLinks("Go to https://www.kapruka.com/shop/faq now")).toEqual([
      { text: "Go to " },
      { text: "Kapruka: FAQ", url: "https://www.kapruka.com/shop/faq" },
      { text: " now" },
    ]);
  });
});

describe("links as buttons (user test 2026-12-14: no long raw addresses in the chat)", () => {
  it("names a product page like the card button", () => {
    expect(linkLabel("https://www.kapruka.com/lk/buyonline/nf-5079-sgg/kid/ef_pc_jewe0v3844pod00276fdp")).toBe(
      "View on kapruka.com",
    );
  });
  it("names a Kapruka help page from its address", () => {
    expect(linkLabel("https://www.kapruka.com/shop/homelifestyle_faq/")).toBe("Kapruka: Homelifestyle FAQ");
    expect(linkLabel("https://www.kapruka.com/shop/kapruka-grocery-faqs/")).toBe("Kapruka: Grocery FAQ");
    expect(linkLabel("https://www.kapruka.com/contactUs/officeLocations.jsp")).toBe("Kapruka: Office Locations");
    expect(linkLabel("https://www.kapruka.com/")).toBe("kapruka.com");
  });
  it("names another site by its host", () => {
    expect(linkLabel("https://wa.me/94711222002")).toBe("wa.me");
  });
  it("keeps a full stop or comma after a bare url out of the link", () => {
    expect(splitLinks("See https://www.kapruka.com/shop/faq/, then call.")).toEqual([
      { text: "See " },
      { text: "Kapruka: FAQ", url: "https://www.kapruka.com/shop/faq/" },
      { text: ", then call." },
    ]);
  });
});
