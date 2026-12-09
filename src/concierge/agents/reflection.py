"""Reflect slot (design §5.9). Phase 3: always passes. Phase 4 replaces this one function with the LLM critic, the
code safety check and the Revise loop, without touching the orchestrator."""
from __future__ import annotations

from concierge.agents.types import AgentState, Draft, ReflectResult


def reflect(state: AgentState | None, draft: Draft) -> ReflectResult:
    return ReflectResult(passed=True, violations=[])
