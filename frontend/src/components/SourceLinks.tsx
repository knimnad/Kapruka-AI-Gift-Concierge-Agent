import type { FaqView } from "../api/types";
import { linkLabel } from "../format";

/** A link as a small button with a short name, like the product card's "View on kapruka.com" (no raw address). */
export function LinkButton({ url, label }: { url: string; label?: string }) {
  return (
    <a
      href={url}
      target="_blank"
      rel="noreferrer"
      title={url}
      className="mx-0.5 inline-flex items-center gap-1 rounded-full bg-gold-400 px-2.5 py-0.5 align-middle text-xs font-semibold text-kp-900 no-underline hover:bg-gold-300"
    >
      {label ?? linkLabel(url)}
      <span aria-hidden="true">↗</span>
    </a>
  );
}

/** Customer view: the pages the answer came from. Cache and web-search badges live in the dev panel. */
export function SourceLinks({ faq }: { faq: FaqView | null }) {
  if (!faq || !faq.sources.length) return null;
  return (
    <div className="w-fit max-w-[92%] rounded-xl bg-white px-4 py-2 text-xs text-slate-600 shadow-sm">
      <div className="mb-1 font-semibold text-slate-700">Sources</div>
      <div className="flex flex-wrap gap-1.5">
        {faq.sources.map((u) => (
          <LinkButton key={u} url={u} />
        ))}
      </div>
    </div>
  );
}
