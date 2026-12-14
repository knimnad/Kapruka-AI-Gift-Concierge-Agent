import type { FaqView } from "../api/types";

/** Customer view: the pages the answer came from. Cache and web-search badges live in the dev panel. */
export function SourceLinks({ faq }: { faq: FaqView | null }) {
  if (!faq || !faq.sources.length) return null;
  return (
    <div className="w-fit max-w-[92%] rounded-xl bg-white px-4 py-2 text-xs text-slate-600 shadow-sm">
      <div className="mb-1 font-semibold text-slate-700">Sources</div>
      <ul className="space-y-0.5">
        {faq.sources.map((u) => (
          <li key={u}>
            <a href={u} target="_blank" rel="noreferrer" className="break-all text-kp-600 hover:underline">
              {u}
            </a>
          </li>
        ))}
      </ul>
    </div>
  );
}
