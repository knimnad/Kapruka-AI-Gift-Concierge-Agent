import type { UserSummary } from "../api/types";

export function UserSelector({
  users,
  value,
  onChange,
  dark = false,
}: {
  users: UserSummary[];
  value: string;
  onChange: (id: string) => void;
  dark?: boolean;
}) {
  return (
    <label className={`block text-xs font-medium ${dark ? "text-slate-300" : "text-slate-600"}`}>
      Demo customer
      <select
        value={value}
        onChange={(e) => onChange(e.target.value)}
        className={`mt-1 block w-full rounded-lg border px-2 py-1.5 text-sm ${
          dark ? "border-slate-600 bg-slate-800 text-slate-100" : "border-slate-300 bg-white text-slate-900"
        }`}
      >
        {users.map((u) => (
          <option key={u.user_id} value={u.user_id}>
            {u.name ?? u.user_id} ({u.user_id})
          </option>
        ))}
      </select>
    </label>
  );
}
