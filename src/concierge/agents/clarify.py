"""Clarify first (chat flow, 2026-12-11): a vague gift request gets one short question before any search.

"A gift for my son, he is an undergraduate" names no kind of gift, no budget, and memory holds no likes for him:
a search on that text returns random products. So code (no LLM) asks once for the budget and what he is into.
Rules that keep it from being annoying:
- only a pure product search (no delivery, FAQ, "same as last year" or "the first one" in the same message);
- any one of a kind of gift (a product word the user typed), a budget or a known like is enough to search;
- at most once per recipient in a session, and never right after a question (the user is answering it);
- "anything" / "surprise me" skips it.

The budget is asked first, even when memory has the sender's usual budget (user decision 2026-12-14): the question
offers the usual one as the default, and only when the answer gives no budget does the search assume it
(`assumed_budget`), and the answer says so.
"""
from __future__ import annotations

import re

from concierge.agents.types import AgentState
from concierge.config import Settings
from concierge.memory.recall import _topic_patterns, match_recipients
from concierge.memory.semantic import UserProfile
from concierge.memory.short_term import Turn
from concierge.state import TurnConstraints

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


def _find_key(name: str, profile: UserProfile | None) -> str | None:
    want = name.strip().lower()
    for key, rec in (profile.recipients.items() if profile is not None else []):
        names = {key, rec.relation, *(rec.aliases or []), *([rec.name] if rec.name else [])}
        if want in {n.strip().lower() for n in names if n}:
            return key
    return None


def named_recipient(state: AgentState) -> str:
    """The router's recipient, but only when this message names them (by key, relation, name or alias); else "".

    The router guesses from memory: "I need a birthday gift" came back as recipient "nimali" (live 2026-12-14), and
    the question said "a gift for your nimali". A guess is not asked about by name: the question asks who it is for.
    """
    key = (state.route.params.recipient if state.route else None) or ""
    if not key:
        return ""
    if _says(state.message, [key]):
        return key
    found = _find_key(key, state.profile)
    if found is not None and state.profile is not None and found in match_recipients(state.message, state.profile):
        return key
    return ""


def _who(state: AgentState, key: str) -> tuple[str, str]:
    """(how to name the recipient, subject pronoun) from the profile, then the relation word, else "they"."""
    found = _find_key(key, state.profile) if key else None
    rec = state.profile.recipients.get(found) if state.profile is not None and found else None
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
    found = _find_key(key, state.profile) if key else None
    rec = state.profile.recipients.get(found) if state.profile is not None and found else None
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
    key = named_recipient(state)
    if _has_budget(state, key):
        return None
    if key and state.recall and any(f.recipient in {key, _find_key(key, state.profile)} and f.field not in _NOT_A_LIKE
                                    for f in state.recall.recalled_soft):
        return None
    if turns and turns[-1].clarify_for is not None:  # this message answers the question
        return None
    if any(t.clarify_for == key for t in turns):
        return None
    name, pronoun = _who(state, key)
    be = "are" if pronoun == "they" else "is"
    into = f"what {be} {pronoun} into (for example {INTERESTS})?"
    if name:
        ask = f"Happy to help you find a gift for {name}! To pick something {pronoun} will really like: " \
              f"what's your budget, and {into}"
    else:
        ask = f"Happy to help you find a gift! Who is the gift for, what's your budget, and {into}"
    usual = state.profile.user.default_budget_lkr if state.profile is not None else None
    if usual:  # ask first; the usual budget is only the default when the answer gives none
        ask += f" If you don't say, I'll keep it around your usual LKR {usual:,.0f}."
    return ask + " Or just say \"anything\" and I'll suggest a few ideas."


def assumed_budget(message: str, constraints: TurnConstraints, turns: list[Turn],
                   profile: UserProfile | None) -> float | None:
    """The sender's usual budget, when the last turn asked for a budget and this answer gave none; else None.

    "Something cheap" sets its own budget, so it is not an assumption. The router may copy the usual budget into the
    search by itself: that is still an assumption the answer must say.
    """
    usual = profile.user.default_budget_lkr if profile is not None else None
    if not usual or not turns or turns[-1].clarify_for is None or re.search(r"\d", message):
        return None
    if constraints.budget_min_lkr is not None:
        return None
    if constraints.budget_max_lkr is not None and constraints.budget_max_lkr != usual:
        return None
    return float(usual)
