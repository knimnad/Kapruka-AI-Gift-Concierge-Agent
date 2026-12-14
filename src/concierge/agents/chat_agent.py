"""Chat agent (2026-12-14): normal conversation ("hi", "how are you?", "are you a real person?") gets one quick
LLM reply, with no Writer and no Checker.

Why no Reflect: the reply has no product, price, delivery promise or saved fact to check, and the prompt says so.
A code guard makes sure of it: a reply that names a price or links a product page is blocked, and the caller sends
fixed text instead. A failed LLM call also gives None, so chit-chat never ends in an error.
"""
from __future__ import annotations

import re
from collections.abc import Callable

from loguru import logger

from concierge.config import Settings, get_settings
from concierge.llm.client import LLMError, LLMResponse, chat
from concierge.llm.prompts import get_prompt_text
from concierge.memory.semantic import UserProfile
from concierge.memory.short_term import Turn

PROMPT_NAME = "kapruka-chat-system"
_PRICE = re.compile(r"\b(?:lkr|rs\.?|usd)\s*\d|\$\s*\d", re.I)  # same rule as the Synthesiser's no-search guard
_PRODUCT_LINK = re.compile(r"kapruka\.com/\S+", re.I)  # the home page is fine, a product page is not


def safe_chat_reply(text: str) -> bool:
    """A chat reply may be sent unchecked only if it is not empty and names no price and no product page."""
    return bool(text.strip()) and not _PRICE.search(text) and not _PRODUCT_LINK.search(text)


class ChatAgent:
    def __init__(self, chat_fn: Callable[..., LLMResponse] | None = None, settings: Settings | None = None) -> None:
        self.chat_fn = chat_fn or chat
        self.settings = settings or get_settings()

    def run(self, message: str, turns: list[Turn], profile: UserProfile | None) -> str | None:
        """The reply, or None when the call failed or the guard blocked it (the caller then sends fixed text)."""
        cfg = self.settings.chat
        system = get_prompt_text(PROMPT_NAME)
        name = profile.user.name if profile and profile.user.name else ""
        if name:
            system += f"\nThe customer's first name is {name}."
        messages = [{"role": "system", "content": system}]
        for t in turns[-cfg.recent_turns:] if cfg.recent_turns > 0 else []:
            messages += [{"role": "user", "content": t.user},
                         {"role": "assistant", "content": t.assistant[:cfg.answer_chars]}]
        messages.append({"role": "user", "content": message})
        try:
            reply = self.chat_fn(messages, name="chat_reply").text.strip()
        except LLMError as exc:
            logger.warning("chat reply failed, using fixed text: {}", exc)
            return None
        if not safe_chat_reply(reply):
            logger.warning("chat reply named a price or a product page: blocked")
            return None
        return reply
