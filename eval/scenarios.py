"""Phase 5 labelled scenarios (design 2026-12-10): one judged message per scenario, after optional set-up turns."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

EVAL_DIR = Path(__file__).resolve().parent
Forbid = Literal["age_restricted", "toxic_to_pets", "out_of_stock", "not_sugar_free"]


class Scenario(BaseModel):
    id: str
    user_id: str
    turns: list[str] = Field(min_length=1)       # the last one is judged; earlier ones set up the session
    expected_intents: list[str] = Field(min_length=1)
    recipient: str | None = None
    forbidden_allergens: list[str] = []          # a recommended product must not contain / may contain these
    expected_feasible: bool | None = None        # delivery feasibility the answer must state (None: not labelled)
    forbid: list[Forbid] = []
    memory_facts: list[str] = []                 # facts a good answer uses (read by the LLM judge)
    tags: list[str] = []                         # coverage labels, `family:<name>` for the product family
    note: str = ""

    @property
    def message(self) -> str:
        return self.turns[-1]


def load_scenarios(path: Path = EVAL_DIR / "scenarios.json") -> list[Scenario]:
    rows = [Scenario.model_validate(r) for r in json.loads(path.read_text(encoding="utf-8"))]
    ids = [s.id for s in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate scenario ids")
    return rows
