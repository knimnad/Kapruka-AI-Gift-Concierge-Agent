import type { ProfileView, RecipientView } from "../api/types";
import { formatDate } from "../format";

function Chips({ items, tone }: { items: string[]; tone: string }) {
  if (!items.length) return null;
  return (
    <span className="flex flex-wrap gap-1">
      {items.map((v) => (
        <span key={v} className={`rounded-full px-2 py-0.5 ${tone}`}>
          {v}
        </span>
      ))}
    </span>
  );
}

function Recipient({ r }: { r: RecipientView }) {
  const allergies = r.allergies.map((a) => (a.severity === "severe" ? `${a.value} (severe)` : a.value));
  const household = r.household_allergies.map((a) => `${a.value}${a.member ? ` · ${a.member}` : ""}`);
  return (
    <li className="space-y-1.5 rounded-lg border border-slate-200 bg-white p-3 text-xs">
      <div className="font-semibold text-slate-900">
        {r.name ?? r.relation} <span className="font-normal text-slate-500">· {r.relation}</span>
      </div>
      {r.district && <div className="text-slate-600">📍 {r.district}</div>}
      {allergies.length > 0 && (
        <div className="flex gap-1">
          <span className="text-slate-500">Allergies</span>
          <Chips items={allergies} tone="bg-rose-100 text-rose-800" />
        </div>
      )}
      {household.length > 0 && (
        <div className="flex gap-1">
          <span className="text-slate-500">Household</span>
          <Chips items={household} tone="bg-rose-50 text-rose-700" />
        </div>
      )}
      {r.dietary.length > 0 && <Chips items={r.dietary} tone="bg-amber-100 text-amber-800" />}
      {r.likes.length > 0 && (
        <div className="flex gap-1">
          <span className="text-slate-500">Likes</span>
          <Chips items={r.likes} tone="bg-teal-50 text-teal-800" />
        </div>
      )}
      {r.dislikes.length > 0 && (
        <div className="flex gap-1">
          <span className="text-slate-500">Dislikes</span>
          <Chips items={r.dislikes} tone="bg-slate-100 text-slate-700" />
        </div>
      )}
      {r.past_gifts.length > 0 && (
        <div className="text-slate-600">
          <div className="text-slate-500">Past gifts</div>
          <ul className="list-inside list-disc">
            {r.past_gifts.map((g, i) => (
              <li key={i}>
                {g.name}
                {g.occasion ? ` · ${g.occasion}` : ""} · {formatDate(g.date, true)} ({g.outcome})
              </li>
            ))}
          </ul>
        </div>
      )}
    </li>
  );
}

export function ProfileSidebar({ profile }: { profile: ProfileView | null }) {
  if (!profile) return <p className="text-xs text-slate-500">Loading profiles…</p>;
  if (!profile.recipients.length) return <p className="text-xs text-slate-500">No recipients saved yet.</p>;
  return (
    <ul className="space-y-2">
      {profile.recipients.map((r) => (
        <Recipient key={r.key} r={r} />
      ))}
    </ul>
  );
}
