import { useState } from "react";
import type { ProductCard as Card } from "../api/types";
import { formatDate, formatLkr } from "../format";

function DeliveryBadge({ card }: { card: Card }) {
  const d = card.delivery;
  if (!d) return <span className="rounded-full bg-slate-100 px-2 py-0.5 text-xs text-slate-600">Delivery not checked</span>;
  const date = formatDate(d.earliest_date);
  if (d.feasible)
    return (
      <span className="rounded-full bg-emerald-100 px-2 py-0.5 text-xs text-emerald-800">
        {date ? `Can arrive by ${date}` : "Can arrive in time"}
      </span>
    );
  return (
    <span className="rounded-full bg-amber-100 px-2 py-0.5 text-xs text-amber-800" title={d.reason}>
      {date ? `Earliest ${date}` : "Cannot arrive in time"}
    </span>
  );
}

function Stock({ value }: { value: string | null }) {
  if (value === "in_stock") return <span className="text-xs text-emerald-700">In stock</span>;
  if (value === "out_of_stock") return <span className="text-xs text-rose-700">Sold out</span>;
  return null;
}

export function ProductCard({ card }: { card: Card }) {
  const [broken, setBroken] = useState(false);
  const price = formatLkr(card.price_lkr);
  return (
    <article className="flex flex-col overflow-hidden rounded-xl bg-white shadow-sm ring-1 ring-kp-100 transition hover:shadow-md">
      {card.image_url && !broken ? (
        <img
          src={card.image_url}
          alt={card.name}
          loading="lazy"
          referrerPolicy="no-referrer"
          onError={() => setBroken(true)}
          className="aspect-square w-full bg-slate-100 object-cover"
        />
      ) : (
        <div className="flex aspect-square w-full items-center justify-center bg-slate-100 text-sm text-slate-400">
          No photo
        </div>
      )}
      <div className="flex flex-1 flex-col gap-1.5 p-3">
        <h3 className="line-clamp-2 text-sm font-medium text-slate-900">{card.name}</h3>
        <div className="flex items-center justify-between gap-2">
          {price && <span className="text-sm font-bold text-kp-700">{price}</span>}
          <Stock value={card.availability} />
        </div>
        <div>
          <DeliveryBadge card={card} />
        </div>
        {card.url && (
          <a
            href={card.url}
            target="_blank"
            rel="noreferrer"
            className="mt-auto rounded-full bg-gold-400 px-3 py-1.5 text-center text-xs font-semibold text-kp-900 hover:bg-gold-300"
          >
            View on kapruka.com ↗
          </a>
        )}
      </div>
    </article>
  );
}
