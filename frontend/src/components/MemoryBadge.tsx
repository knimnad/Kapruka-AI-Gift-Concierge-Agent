import type { UsedFact } from "../api/types";
import { label } from "../format";

export function MemoryBadge({ facts }: { facts: UsedFact[] }) {
  if (!facts.length) return null;
  return (
    <div className="rounded-lg border border-violet-200 bg-violet-50 px-3 py-2 text-xs text-violet-900">
      <div className="mb-1 font-semibold">🧠 Memory found</div>
      <ul className="flex flex-wrap gap-1.5">
        {facts.map((f, i) => (
          <li key={i} className="rounded-full bg-white px-2 py-0.5 ring-1 ring-violet-200">
            {f.recipient} · {label(f.field)} · <span className="font-medium">{f.value}</span>
          </li>
        ))}
      </ul>
    </div>
  );
}
