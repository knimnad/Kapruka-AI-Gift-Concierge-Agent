"""Ask before showing products (2026-12-14): one friendly question when the gift brief is missing a part.

The router writes the gift brief from the meaning of the chat. Code reads only which parts are empty:
- who the gift is for;
- what to look for: a kind of gift the customer asked for, or what the recipient likes (said in this chat or saved);
- the budget: one agreed in the chat, or one saved for the recipient.

It asks about the empty parts, budget first (user decision 2026-12-14), offering the sender's usual budget as the
default; when the answer gives no budget, `assumed_budget` uses the usual one and the answer says so. It also asks
the question when the same message asks about delivery: the writer answers that part and asks the question.

Rules that keep it from being annoying: only when the customer wants ideas (not when buying or asking something),
at most once per recipient in a chat, never right after a question (the customer is answering it), and never when
they said they are open to anything.

"Which one?": the customer wants to buy, and the brief points at several shown products. Asked once.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from concierge.agents.types import AgentState
from concierge.config import Settings
from concierge.memory.semantic import UserProfile
from concierge.memory.short_term import Turn
from concierge.state import GiftBrief, TurnConstraints

_HE = {"son", "father", "husband", "brother", "boyfriend", "grandfather", "uncle", "nephew", "thaththa", "malli",
       "aiya", "putha", "seeya", "dad", "grandpa"}
_SHE = {"daughter", "mother", "wife", "sister", "girlfriend", "grandmother", "aunt", "niece", "amma", "nangi", "akka",
        "duwa", "achchi", "mom", "mum", "grandma"}
_NOT_A_LIKE = {"dislikes", "disliked_colours"}  # says what to avoid, not what to buy
INTERESTS = "tech, books, sports, fashion, sweets or flowers"


@dataclass
class Question:
    text: str
    recipient: str = ""   # the brief's recipient ("" = unknown), saved as the turn's clarify_for
    which: bool = False   # a "which one?" question


def _find_key(name: str, profile: UserProfile | None) -> str | None:
    want = name.strip().lower()
    for key, rec in (profile.recipients.items() if profile is not None else []):
        names = {key, rec.relation, *(rec.aliases or []), *([rec.name] if rec.name else [])}
        if want in {n.strip().lower() for n in names if n}:
            return key
    return None


def _who(state: AgentState, brief: GiftBrief) -> tuple[str, str]:
    """(how to name the recipient, subject pronoun): the brief's gender, then the profile, then the relation word."""
    raw = (brief.recipient or "").strip()
    key = _find_key(raw, state.profile) if raw else None
    rec = state.profile.recipients.get(key) if state.profile is not None and key else None
    word = re.sub(r"^my\s+", "", raw, flags=re.I)
    if rec is not None and rec.relation:
        name = f"your {rec.relation.lower()}"
    elif word and word[0].isupper():  # a name the customer typed ("Kamal")
        name = word
    else:
        name = f"your {word.lower()}" if word else ""
    relation = ((rec.relation if rec else None) or word).lower()
    gender = brief.recipient_gender or ((rec.gender or "").lower() if rec else "")
    if gender == "male" or (not gender and relation in _HE):
        return name, "he"
    if gender == "female" or (not gender and relation in _SHE):
        return name, "she"
    return name, "they"


def _knows_what(state: AgentState, brief: GiftBrief) -> bool:
    """A kind of gift the customer asked for, likes said in this chat, or saved likes. Families alone do not count:
    the router guesses them even from "he is an undergraduate" (live 2026-12-11)."""
    if brief.gift_kind or brief.likes:
        return True
    key = _find_key(brief.recipient or "", state.profile) or brief.recipient
    return bool(key and state.recall and any(
        f.recipient in {key, brief.recipient} and f.field not in _NOT_A_LIKE for f in state.recall.recalled_soft))


def _knows_budget(state: AgentState, brief: GiftBrief) -> bool:
    """A budget agreed in this chat, or one saved for the recipient. The sender's usual budget is not one: it is
    offered in the question as the default."""
    if brief.budget_max_lkr is not None or brief.budget_min_lkr is not None:
        return True
    key = _find_key(brief.recipient or "", state.profile)
    rec = state.profile.recipients.get(key) if state.profile is not None and key else None
    return rec is not None and any(b.max is not None for b in rec.fit.budget_lkr.values())


def _join(parts: list[str]) -> str:
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + ", and " + parts[-1]


def _which_one(brief: GiftBrief, turns: list[Turn]) -> Question | None:
    if brief.wants != "buy" or len(brief.chosen_ids) < 2 or (turns and turns[-1].asked_which):
        return None
    shown = {p.id: p for t in turns for p in t.shown_products}
    names = [f"the {shown[i].name}" + (f" (LKR {shown[i].price_lkr:,.0f})" if shown[i].price_lkr else "")
             for i in brief.chosen_ids if i in shown]
    if len(names) < 2:
        return None
    listed = ", ".join(names[:-1]) + " or " + names[-1]
    return Question(f"Which one would you like to buy: {listed}?", brief.recipient or "", which=True)


def brief_question(state: AgentState, turns: list[Turn], settings: Settings) -> Question | None:
    """The question to ask before showing products, or None to go ahead."""
    brief, route = state.brief, state.route
    if not settings.clarify.enabled or brief is None or route is None:
        return None
    which = _which_one(brief, turns)
    if which is not None:
        return which
    p = route.params
    if "catalog_search" not in route.intents or brief.wants != "ideas" or brief.open_to_anything:
        return None
    if p.repeat_past_gift or p.refers_to or p.constraints.kapruka_category:
        return None
    if turns and turns[-1].clarify_for is not None:  # this message answers the question
        return None
    key = brief.recipient or ""
    if any(t.clarify_for == key for t in turns):
        return None
    no_who, no_what, no_budget = not key, not _knows_what(state, brief), not _knows_budget(state, brief)
    if not (no_who or no_what or no_budget):
        return None

    name, pronoun = _who(state, brief)
    be = "are" if pronoun == "they" else "is"
    kind = (brief.gift_kind or "").strip()
    if no_who:
        opener = "Happy to help you find a gift!"
    elif kind:
        opener = f"{'An' if kind[0].lower() in 'aeiou' else 'A'} {kind} for {name}, lovely idea!"
    else:
        opener = f"Happy to help you find a gift for {name}!"
    asks = (["who is the gift for"] if no_who else []) + (["what's your budget"] if no_budget else []) + \
           ([f"what {be} {pronoun} into (for example {INTERESTS})"] if no_what else [])
    if no_what and not no_who:
        text = f"{opener} To pick something {pronoun} will really like: {_join(asks)}?"
    else:
        body = _join(asks)
        text = f"{opener} {body[0].upper()}{body[1:]}?"
    usual = state.profile.user.default_budget_lkr if state.profile is not None else None
    if no_budget and usual:  # ask first; the usual budget is only the default when the answer gives none
        text += f" If you don't say, I'll keep it around your usual LKR {usual:,.0f}."
    if no_who or no_what:
        text += " Or just say \"anything\" and I'll suggest a few ideas."
    return Question(text, key)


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
