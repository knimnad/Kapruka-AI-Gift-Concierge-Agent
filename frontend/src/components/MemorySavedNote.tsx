import type { StepEvent } from "../api/types";

export function MemorySavedNote({ saved }: { saved: StepEvent[] }) {
  if (!saved.length) return null;
  return (
    <div className="space-y-0.5 text-xs text-emerald-800">
      {saved.map((s, i) => (
        <div key={i}>💾 Memory saved: {s.summary}</div>
      ))}
    </div>
  );
}
