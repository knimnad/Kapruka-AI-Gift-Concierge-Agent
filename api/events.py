"""Server-Sent Event frames for the UI (Phase 6): one per orchestrator step, plus CRAG and live-web markers."""
from __future__ import annotations

import json

from pydantic import BaseModel

from concierge.agents.types import StepEvent


def sse(event: str, data: BaseModel | dict) -> str:
    body = data.model_dump_json() if isinstance(data, BaseModel) else json.dumps(data, ensure_ascii=False)
    return f"event: {event}\ndata: {body}\n\n"


def step_frames(ev: StepEvent) -> list[str]:
    """The step's own frame, then `crag_retry` / `web_search` when the step's data says they happened."""
    frames = [sse(ev.step, ev)]
    data = ev.data or {}
    if ev.step == "catalog" and data.get("crag_triggered"):
        relaxed = ", ".join(data.get("relaxations") or []) or "a wider search"
        frames.append(sse("crag_retry", StepEvent(step="crag_retry", status="ok",
                                                  summary=f"weak results: searched again ({relaxed})")))
    if ev.step == "faq" and data.get("tavily_called"):
        frames.append(sse("web_search", StepEvent(step="web_search", status="ok",
                                                  summary="searched kapruka.com live")))
    return frames
