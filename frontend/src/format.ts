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

/** Text split into plain parts and links: a markdown link [label](url) shows its label, a bare url shows itself. */
export function splitLinks(text: string): { text: string; url?: string }[] {
  const out: { text: string; url?: string }[] = [];
  let last = 0;
  for (const m of text.matchAll(LINK_RE)) {
    const at = m.index ?? 0;
    if (at > last) out.push({ text: text.slice(last, at) });
    out.push(m[1] ? { text: m[1], url: m[2] } : { text: m[3], url: m[3] });
    last = at + m[0].length;
  }
  if (last < text.length) out.push({ text: text.slice(last) });
  return out;
}
