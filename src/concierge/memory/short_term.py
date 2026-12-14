"""Short-term memory: the last N turns of one chat session, persisted per session.

It also keeps the products shown and the recipients named in each turn, so follow-ups like "make it cheaper"
or "the second one", and Recall's fallback recipient, work.
"""
from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

from loguru import logger
from pydantic import BaseModel, ValidationError

from concierge import tracing
from concierge.config import PROJECT_ROOT, get_settings
from concierge.crawler.store import write_json_atomic
from concierge.memory.tokens import count_tokens
from concierge.state import GiftBrief

SESSIONS_DIR = PROJECT_ROOT / "data" / "sessions"
_SESSION_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")


class ShownProduct(BaseModel):
    id: str
    name: str
    family: str | None = None
    price_lkr: float | None = None
    url: str | None = None


class Turn(BaseModel):
    user: str
    assistant: str
    recipients: list[str] = []
    shown_products: list[ShownProduct] = []
    clarify_for: str | None = None  # this turn asked the clarify-first question for this recipient ("" = unknown)
    asked_which: bool = False       # this turn asked which of several chosen products the customer means
    brief: GiftBrief | None = None  # the chat's gift brief after this turn
    at: datetime


class ShortTermMemory:
    def __init__(self, session_id: str, sessions_dir: Path = SESSIONS_DIR, max_turns: int | None = None) -> None:
        if not isinstance(session_id, str) or not _SESSION_ID.fullmatch(session_id):
            raise ValueError("session_id must be 1-64 characters of letters, digits, '_' or '-'")
        self.session_id = session_id
        self.path = Path(sessions_dir) / f"{session_id}.json"
        self.max_turns = max_turns if max_turns is not None else get_settings().short_term.max_turns
        self._turns: list[Turn] = self._load()

    def _load(self) -> list[Turn]:
        if not self.path.exists():
            return []
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return [Turn.model_validate(t) for t in data.get("turns", [])][-self.max_turns:]
        except (json.JSONDecodeError, ValidationError, AttributeError, OSError) as err:
            logger.warning("session {} unreadable ({}); starting empty", self.session_id, str(err)[:120])
            return []

    @property
    def turns(self) -> list[Turn]:
        return list(self._turns)

    @tracing.observe(name="save_memory")
    def add_turn(self, turn: Turn) -> None:
        self._turns = (self._turns + [turn])[-self.max_turns:] if self.max_turns > 0 else []
        write_json_atomic(self.path, {"session_id": self.session_id,
                                      "turns": [t.model_dump(mode="json") for t in self._turns]})

    def recent(self, token_budget: int) -> list[Turn]:
        """The newest turns whose text fits the budget, oldest first."""
        picked: list[Turn] = []
        used = 0
        for t in reversed(self._turns):
            cost = count_tokens(t.user) + count_tokens(t.assistant)
            if used + cost > token_budget:
                break
            picked.append(t)
            used += cost
        return list(reversed(picked))

    def last_shown_products(self) -> list[ShownProduct]:
        for t in reversed(self._turns):
            if t.shown_products:
                return list(t.shown_products)
        return []

    def last_recipients(self) -> list[str]:
        for t in reversed(self._turns):
            if t.recipients:
                return list(t.recipients)
        return []
