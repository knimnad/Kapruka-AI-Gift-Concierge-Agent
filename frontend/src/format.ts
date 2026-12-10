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
