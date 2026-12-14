"""Small-talk fast path (latency, 2026-12-10): spot a pure greeting, thanks or goodbye with no LLM.

No router and no Reflect. Since 2026-12-14 the reply comes from the chat agent (one quick LLM call); the fixed
texts here are its fallback when that call fails or its reply is blocked. A message that asks for anything more
("hi, I need a cake") is not small talk and takes the normal path.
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
# the fallback for router-found chit-chat ("how are you?") when the chat reply fails: no name, no saved facts
CHAT_FALLBACK = ("Hello! I'm your gift concierge. Tell me who the gift is for and the occasion, or ask me about "
                 "delivery or ordering.")
OKAY_REPLY = "Great! Tell me if you'd like anything else: a gift idea, a delivery date or a question about ordering."


def _plain(message: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", message.lower())).strip()


# words that may sit between greeting phrases without asking for anything ("hello there", "hi again")
FILLERS = {"there", "everyone", "all", "again", "and", "so", "much", "very"}


def _phrases(message: str) -> list[str] | None:
    """The small-talk phrases the message is made of, or None if any other word is in it (longest phrase first)."""
    known = sorted({tuple(s.lower().split()) for s in get_tag_rules().small_talk}, key=len, reverse=True)
    words, found, i = _plain(message).split(), [], 0
    while i < len(words):
        hit = next((p for p in known if tuple(words[i:i + len(p)]) == p), None)
        if hit:
            found.append(" ".join(hit))
            i += len(hit)
        elif words[i] in FILLERS:
            i += 1
        else:
            return None
    return found or None


def is_small_talk(message: str) -> bool:
    """The message is only small-talk phrases from `tag_rules.yaml` ("hi good evening"), punctuation and case
    ignored. One extra word that asks for something ("hi, a cake please") makes it a real request."""
    return _phrases(message) is not None


def small_talk_reply(message: str, profile: UserProfile | None) -> str | None:
    """The fixed reply for a small-talk message, or None when the message asks for something."""
    found = _phrases(message)
    if found is None:
        return None
    if any(p in GOODBYE for p in found):
        return GOODBYE_REPLY
    if any(p in THANKS for p in found):
        return WELCOME
    if all(p in OKAY for p in found):
        return OKAY_REPLY
    name = profile.user.name if profile and profile.user.name else ""
    return GREETING.format(name=f" {name}" if name else "")
