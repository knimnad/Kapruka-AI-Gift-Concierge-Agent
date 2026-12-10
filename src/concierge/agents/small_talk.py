"""Small-talk fast path (latency, 2026-12-10): a pure greeting, thanks or goodbye gets a fixed reply.

No router, no LLM, no Reflect: the reply is fixed text written here, so there is nothing to check. A message that
asks for anything more ("hi, I need a cake") is not small talk and takes the normal path.
"""
from __future__ import annotations

import re

from concierge.ingest.rules_config import get_tag_rules
from concierge.memory.semantic import UserProfile

THANKS = {"thanks", "thank you", "thank you so much", "thx"}
GOODBYE = {"bye", "good night"}
OKAY = {"ok", "okay", "cool", "great"}

GREETING = ("Hello{name}! I'm your gift concierge. Tell me who the gift is for and the occasion, and I'll find "
            "something from Kapruka's shop. You can also ask about delivery or ordering.")
WELCOME = "You're welcome! Tell me if you need anything else: a gift idea, a delivery date or a question about ordering."
GOODBYE_REPLY = "Goodbye! Come back any time you need a gift idea."
OKAY_REPLY = "Great! Tell me if you'd like anything else: a gift idea, a delivery date or a question about ordering."


def _plain(message: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", message.lower())).strip()


def is_small_talk(message: str) -> bool:
    """The whole message is one small-talk phrase from `tag_rules.yaml` (punctuation and case ignored)."""
    return _plain(message) in {s.lower() for s in get_tag_rules().small_talk}


def small_talk_reply(message: str, profile: UserProfile | None) -> str | None:
    """The fixed reply for a small-talk message, or None when the message asks for something."""
    if not is_small_talk(message):
        return None
    plain = _plain(message)
    if plain in THANKS:
        return WELCOME
    if plain in GOODBYE:
        return GOODBYE_REPLY
    if plain in OKAY:
        return OKAY_REPLY
    name = profile.user.name if profile and profile.user.name else ""
    return GREETING.format(name=f" {name}" if name else "")
