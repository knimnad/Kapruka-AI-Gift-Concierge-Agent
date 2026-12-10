import type { FaqView } from "../api/types";

export function SourceLinks({ faq }: { faq: FaqView | null }) {
  if (!faq || !faq.sources.length) return null;
  return (
    <div className="text-xs text-slate-600">
      <div className="mb-1 flex items-center gap-2">
        <span className="font-semibold">Sources</span>
        {faq.from_cache && <span className="rounded-full bg-sky-100 px-2 py-0.5 text-sky-800">From cache</span>}
        {faq.live_web && (
          <span className="rounded-full bg-orange-100 px-2 py-0.5 text-orange-800">Live from kapruka.com</span>
        )}
      </div>
      <ul className="space-y-0.5">
        {faq.sources.map((u) => (
          <li key={u}>
            <a href={u} target="_blank" rel="noreferrer" className="break-all text-teal-700 hover:underline">
              {u}
            </a>
          </li>
        ))}
      </ul>
    </div>
  );
}
