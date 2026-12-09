"""Direct agent (design §5.7): no LLM call. Gives the Synthesiser the recalled memory for greetings, memory questions
("what did I send my mother last time?") and preference updates."""
from __future__ import annotations

from concierge.agents.types import AgentState, DirectResult


class DirectAgent:
    def run(self, state: AgentState) -> DirectResult:
        if state.profile is None:
            return DirectResult(note="No saved recipients for this user yet.")
        keys = (state.recall.recipients if state.recall else []) or list(state.profile.recipients)
        lines = []
        for key in keys:
            rec = state.profile.recipients.get(key)
            if rec is None:
                continue
            gifts = sorted(rec.past_gifts, key=lambda g: g.date, reverse=True)
            if gifts:
                items = "; ".join(f"{g.name} ({g.occasion or 'gift'}, {g.date.isoformat()}, {g.outcome})" for g in gifts[:3])
                lines.append(f"Past gifts for {key}: {items}")
            else:
                lines.append(f"No past gifts saved for {key}.")
        return DirectResult(note="\n".join(lines) or "No matching recipient found.")
