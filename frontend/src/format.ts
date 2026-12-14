// Small display helpers shared by the components.

export function formatLkr(n: number | null): string | null {
  return n == null ? null : `LKR ${n.toLocaleString("en-LK", { maximumFractionDigits: 0 })}`;
}

export function formatDate(iso: string | null, withYear = false): string | null {
  if (!iso) return null;
  const d = new Date(`${iso}T00:00:00`);
  if (Number.isNaN(d.getTime())) return iso;
  return withYear
    ? d.toLocaleDateString("en-LK", { day: "numeric", month: "short", year: "numeric" })
    : d.toLocaleDateString("en-LK", { weekday: "short", day: "numeric", month: "short" });
}

export function label(field: string): string {
  return field.replace(/_/g, " ");
}

/** The writer sometimes wraps a product name in **stars**: show it bold instead of the raw stars. */
export function splitBold(text: string): { text: string; bold: boolean }[] {
  return text
    .split(/\*\*(.+?)\*\*/g)
    .map((part, i) => ({ text: part, bold: i % 2 === 1 }))
    .filter((p) => p.text !== "");
}

const LINK_RE = /\[([^\]\n]+)\]\((https?:\/\/[^\s)]+)\)|(https?:\/\/[^\s)]+)/g;
const TRAILING = /[.,;:!?]+$/;

/** A short name for a link, shown on its button instead of the raw address (user test 2026-12-14). */
export function linkLabel(url: string): string {
  let u: URL;
  try {
    u = new URL(url);
  } catch {
    return url;
  }
  const host = u.hostname.replace(/^www\./, "");
  if (!host.endsWith("kapruka.com")) return host;
  if (/\/buyonline\//i.test(u.pathname)) return "View on kapruka.com"; // a product page: same as the card button
  const last = u.pathname.split("/").filter(Boolean).pop() ?? "";
  const words = last
    .replace(/\.(jsp|html?)$/i, "")
    .replace(/([a-z])([A-Z])/g, "$1 $2")
    .split(/[-_\s]+/)
    .filter((w) => w && w.toLowerCase() !== "kapruka");
  if (!words.length) return "kapruka.com";
  const name = words
    .map((w) => (/^faqs?$/i.test(w) ? "FAQ" : w[0].toUpperCase() + w.slice(1).toLowerCase()))
    .join(" ");
  return `Kapruka: ${name.length > 40 ? `${name.slice(0, 38).trimEnd()}…` : name}`;
}

/** Text split into plain parts and links: a markdown link [label](url) shows its label, a bare url a short name. */
export function splitLinks(text: string): { text: string; url?: string }[] {
  const out: { text: string; url?: string }[] = [];
  let last = 0;
  for (const m of text.matchAll(LINK_RE)) {
    const at = m.index ?? 0;
    if (at > last) out.push({ text: text.slice(last, at) });
    if (m[1]) {
      out.push({ text: m[1], url: m[2] });
      last = at + m[0].length;
    } else {
      const url = m[3].replace(TRAILING, ""); // "…/faq/," : the comma is text, not part of the address
      out.push({ text: linkLabel(url), url });
      last = at + url.length;
    }
  }
  if (last < text.length) out.push({ text: text.slice(last) });
  return out;
}
