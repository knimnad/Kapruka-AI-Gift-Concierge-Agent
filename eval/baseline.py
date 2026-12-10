"""The naive baseline for Phase 5 (CLAUDE.md: "LLM + last 5 messages, no memory or tools")."""
from __future__ import annotations

from collections.abc import Callable

from concierge.llm.client import chat
from concierge.llm.prompts import get_prompt_text

BASELINE_PROMPT = "kapruka-naive-baseline"
HISTORY_MESSAGES = 5


class NaiveBaseline:
    """One plain LLM call (generation `naive_baseline`): no recipient memory, no catalog, no delivery rules."""

    def __init__(self, chat_fn: Callable = chat) -> None:
        self.chat_fn = chat_fn

    def run(self, history: list[tuple[str, str]], message: str) -> str:
        past = [m for user, bot in history for m in ({"role": "user", "content": user},
                                                     {"role": "assistant", "content": bot})]
        messages = [{"role": "system", "content": get_prompt_text(BASELINE_PROMPT)},
                    *past[-HISTORY_MESSAGES:], {"role": "user", "content": message}]
        return self.chat_fn(messages, name="naive_baseline").text
