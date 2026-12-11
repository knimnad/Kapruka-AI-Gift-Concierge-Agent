"""Clarify first (chat flow, 2026-12-11): a vague gift request gets one short question before any search.

"A gift for my son, he is an undergraduate" names no kind of gift, no budget, and memory holds no likes for him:
a search on that text returns random products. So code (no LLM) asks once for the budget and what he is into.
Rules that keep it from being annoying:
- only a pure product search (no delivery, FAQ, "same as last year" or "the first one" in the same message);
- any one of a kind of gift (a product word the user typed), a budget or a known like is enough to search;
- at most once per recipient in a session, and never right after a question (the user is answering it);
- "anything" / "surprise me" skips it.
"""
from __future__ import annotations

import re

from concierge.agents.types import AgentState
from concierge.config import Settings
from concierge.memory.recall import _topic_patterns
from concierge.memory.short_term import Turn

_HE = {"son", "father", "husband", "brother", "boyfriend", "grandfather", "uncle", "nephew", "thaththa", "malli",
       "aiya", "putha", "seeya", "dad", "grandpa"}
_SHE = {"daughter", "mother", "wife", "sister", "girlfriend", "grandmother", "aunt", "niece", "amma", "nangi", "akka",
        "duwa", "achchi", "mom", "mum", "grandma"}
_NOT_A_LIKE = {"dislikes", "disliked_colours"}  # says what to avoid, not what to buy
INTERESTS = "tech, books, sports, fashion, sweets or flowers"


def names_a_kind_of_gift(text: str) -> bool:
    """A product word from the taxonomy keywords ("cake", "watch", "perfume") is in the text."""
    low = text.lower()
    return any(pat.search(low) for _, pat in _topic_patterns())


def _says(message: str, words: list[str]) -> bool:
    low = message.lower()
    return any(re.search(rf"(?<!\w){re.escape(w.lower())}(?!\w)", low) for w in words)


def _who(state: AgentState) -> tuple[str, str]:
    """(how to name the recipient, subject pronoun) from the profile, then the relation word, else "they"."""
    key = state.route.params.recipient if state.route else None
    rec = state.profile.recipients.get(key) if state.profile is not None and key else None
    relation = ((rec.relation if rec else None) or key or "").strip().lower()
    gender = (rec.gender or "").lower() if rec else ""
    if gender == "male" or (not gender and relation in _HE):
        pronoun = "he"
    elif gender == "female" or (not gender and relation in _SHE):
        pronoun = "she"
    else:
        pronoun = "they"
    return (f"your {relation}" if relation else ""), pronoun


def _has_budget(state: AgentState, key: str) -> bool:
    """A budget for THIS gift: a number in the message, or one saved for the recipient. The router also copies the
    sender's default budget into the search (live 2026-12-11), which says nothing about this gift."""
    if re.search(r"\d", state.message):
        return True
    rec = state.profile.recipients.get(key) if state.profile is not None and key else None
    return rec is not None and any(b.max is not None for b in rec.fit.budget_lkr.values())


def clarify_question(state: AgentState, turns: list[Turn], settings: Settings) -> str | None:
    """The clarify-first question for this turn, or None to search now."""
    cfg = settings.clarify
    route = state.route
    if not cfg.enabled or route is None or route.intents != ["catalog_search"]:
        return None
    p = route.params
    if p.repeat_past_gift or p.refers_to or _says(state.message, cfg.skip_words):
        return None
    # only what the user typed: the router guesses families even from "he is an undergraduate" (live 2026-12-11)
    if p.constraints.kapruka_category or names_a_kind_of_gift(state.message):
        return None
    key = p.recipient or ""
    if _has_budget(state, key):
        return None
    if state.recall and any(f.recipient == key and f.field not in _NOT_A_LIKE for f in state.recall.recalled_soft):
        return None
    if turns and turns[-1].clarify_for is not None:  # this message answers the question
        return None
    if any(t.clarify_for == key for t in turns):
        return None
    name, pronoun = _who(state)
    be = "are" if pronoun == "they" else "is"
    opener = f"Happy to help you find a gift for {name}!" if name else "Happy to help you find a gift!"
    into = f"what {be} {pronoun} into (for example {INTERESTS})?"
    usual = state.profile.user.default_budget_lkr if state.profile is not None else None
    if usual:  # memory knows the sender's usual budget: use it, do not ask for it again
        return (f"{opener} I'll keep it around your usual LKR {usual:,.0f} unless you tell me otherwise. To pick "
                f"something {pronoun} will really like: {into} Or just say \"anything\" and I'll suggest a few ideas.")
    return (f"{opener} To pick something {pronoun} will really like: what's your budget, and {into} "
            f"Or just say \"anything\" and I'll suggest a few ideas.")
