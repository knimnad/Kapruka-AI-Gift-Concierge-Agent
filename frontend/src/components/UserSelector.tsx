import type { UserSummary } from "../api/types";

export function UserSelector({
  users,
  value,
  onChange,
}: {
  users: UserSummary[];
  value: string;
  onChange: (id: string) => void;
}) {
  return (
    <label className="block text-xs font-medium text-slate-600">
      Demo customer
      <select
        value={value}
        onChange={(e) => onChange(e.target.value)}
        className="mt-1 block w-full rounded-lg border border-slate-300 bg-white px-2 py-1.5 text-sm text-slate-900"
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
