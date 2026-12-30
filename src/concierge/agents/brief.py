"""The gift brief (2026-12-14): what this chat has agreed so far, kept across turns.

`BriefWriter` is a small LLM call of its own, run at the same time as the router (no extra wait). It reads the chat
the way a person would and returns what this message adds or changes: "her" is the
cousin named two turns ago, "this is fine, I'll buy it" is the doll just shown, "budget lower than 5000" keeps the
dolls. (It first lived inside the router's prompt; live, gpt-4o-mini filled it badly next to all the routing rules,
so it got its own short prompt.) Apart from that call, this module does not read meaning. It only:
- checks facts in the brief (`settle_brief`): a date the customer really said, products really shown in this chat,
  a saved person really named in this chat, a price limit kept exact;
- copies the brief into this turn's params (`apply_brief`), so the search, the delivery check and the constraints
  use what was agreed.
"""
from __future__ import annotations

import json
import re
from collections.abc import Callable
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

from loguru import logger

from concierge.agents.constraints import _find_key
from concierge.agents.router import below_limit, says_a_date
from concierge.config import Settings, get_settings
from concierge.llm.client import LLMError, chat_json
from concierge.llm.prompts import get_prompt_text
from concierge.memory.recall import match_recipients
from concierge.memory.semantic import UserProfile
from concierge.memory.short_term import Turn
from concierge.state import BriefUpdate, GiftBrief, RouteDecision

PROMPT_NAME = "kapruka-brief-system"
COLOMBO = ZoneInfo("Asia/Colombo")


class BriefWriter:
    """One small LLM call: what THIS message adds to or changes in the chat's gift brief."""

    def __init__(self, chat_json_fn: Callable[..., BriefUpdate] = chat_json, settings: Settings | None = None) -> None:
        self.chat_json_fn, self.settings = chat_json_fn, settings

    def _inputs(self, message: str, turns: list[Turn], brief: GiftBrief | None, profile: UserProfile | None,
                now: datetime) -> dict:
        cfg = (self.settings or get_settings()).router
        local = now.replace(tzinfo=COLOMBO) if now.tzinfo is None else now.astimezone(COLOMBO)
        days = {(local.date() + timedelta(days=i)).strftime("%A"): (local.date() + timedelta(days=i)).isoformat()
                for i in range(1, 8)}
        return {
            "today": local.date().isoformat(), "weekday": local.strftime("%A"), "next_7_days": days,
            "gift_brief": brief.model_dump(mode="json", exclude_defaults=True) if brief else None,
            "recent_turns": [{"user": t.user, "assistant": t.assistant[:cfg.answer_chars],
                              "shown_products": [{"id": p.id, "name": p.name, "price_lkr": p.price_lkr}
                                                 for p in t.shown_products]}
                             for t in turns[-cfg.recent_turns:]],
            "saved_recipients": [{"key": k, "relation": r.relation, "name": r.name, "aliases": list(r.aliases or [])}
                                 for k, r in (profile.recipients.items() if profile is not None else [])],
            "message": message,
        }

    def run(self, message: str, turns: list[Turn], brief: GiftBrief | None, profile: UserProfile | None,
            now: datetime) -> BriefUpdate | None:
        """The changes for this message, or None when the call fails (the saved brief is then kept as it is)."""
        messages = [{"role": "system", "content": get_prompt_text(PROMPT_NAME)},
                    {"role": "user", "content": json.dumps(self._inputs(message, turns, brief, profile, now),
                                                           ensure_ascii=False)}]
        try:
            out = self.chat_json_fn(messages, BriefUpdate, name="brief")
        except LLMError as exc:
            logger.warning("brief writer failed: {}", exc)
            return None
        logger.info("brief: {}", out.meaning)
        return out


def last_brief(turns: list[Turn]) -> GiftBrief | None:
    """The chat's latest gift brief (a chit-chat turn saves none and keeps the one before)."""
    for t in reversed(turns):
        if t.brief is not None:
            return t.brief
    return None


def _named_in_chat(key: str, message: str, turns: list[Turn], profile: UserProfile) -> bool:
    texts = [message, *(t.user for t in turns)]
    return any(key in match_recipients(text, profile) for text in texts) or any(key in t.recipients for t in turns)


def settle_brief(prev: GiftBrief | None, new: GiftBrief | None, message: str, turns: list[Turn],
                 profile: UserProfile | None, today: date, settings: Settings) -> GiftBrief | None:
    """The brief to keep after this message: the saved one with the router's changes, its facts checked against the
    chat. None only when the router gave none and the chat has none yet (then no question is asked: nothing says
    what is missing)."""
    if new is None:  # the router failed or gave none: nothing agreed is lost
        return prev.model_copy() if prev is not None else None
    # the router gives only what this message adds or changes; every key it leaves out keeps its value
    base = GiftBrief() if prev is None or new.new_gift else prev.model_copy(deep=True)
    changes = {k: getattr(new, k) for k in new.model_fields_set if k not in ("new_gift", "meaning", "asks_how_to_buy")}
    b = base.model_copy(update=changes, deep=True)
    b.new_gift = False
    if new.new_gift:
        prev = None  # nothing of the old gift carries over, the date included
    old_date = prev.delivery_date if prev else None
    if b.delivery_date != old_date and not says_a_date(message, settings.router.date_words):
        logger.info("brief date {} was never said: kept {}", b.delivery_date, old_date)
        b.delivery_date = old_date
    if b.delivery_date is not None and b.delivery_date < today:
        b.delivery_date = None
    shown = {p.id for t in turns for p in t.shown_products}
    b.chosen_ids = [i for i in dict.fromkeys(b.chosen_ids) if i in shown]
    if profile is not None and b.recipient:
        key = _find_key(b.recipient, profile)
        if key is not None and not _named_in_chat(key, message, turns, profile):
            # a saved person no one named in this chat is a guess from memory ("her" after "my cousin")
            logger.info("brief recipient {} was never named in this chat: kept {}", b.recipient,
                        prev.recipient if prev else None)
            b.recipient = prev.recipient if prev else None
    b.budget_max_lkr = below_limit(message, b.budget_max_lkr)
    if b.wants == "buy" and not b.chosen_ids:  # "I need to buy a gift": nothing shown is picked yet
        b.wants = "ideas"
    return b


def take_said_date(brief: GiftBrief, route: RouteDecision, message: str, settings: Settings) -> None:
    """A date the customer says in this message is agreed for the gift, even when the router put it only in the
    turn's params (live 2026-12-14: "deliver before 20th december")."""
    if route.params.delivery_date and says_a_date(message, settings.router.date_words):
        brief.delivery_date = route.params.delivery_date


_WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
_WEEKDAY_RE = re.compile(r"\b(" + "|".join(_WEEKDAYS) + r")\b")
_NOT_THAT_DAY_RE = re.compile(r"\b(before|after)\b")


def fix_said_weekday(day: date | None, message: str, today: date) -> date | None:
    """The LLMs look a weekday up in next_7_days, but can still miss it (notebook 04, 2026-12-30: "this Sunday" came
    back as Friday 2027-01-01). When the message names one weekday and the date falls on another one, the date is
    that weekday in the next 7 days, as the prompts define it. "before" / "after" a weekday, two weekdays, or no
    date at all: the date is left as it is."""
    text = message.lower()
    named = set(_WEEKDAY_RE.findall(text))
    if day is None or len(named) != 1 or _NOT_THAT_DAY_RE.search(text):
        return day
    wanted = _WEEKDAYS.index(named.pop())
    if day.weekday() == wanted:
        return day
    fixed = today + timedelta(days=(wanted - today.weekday()) % 7 or 7)
    logger.info("date {} is not a {}: fixed to {}", day, _WEEKDAYS[wanted], fixed)
    return fixed


_SEARCH_FIELDS = ("gift_kind", "families", "likes", "budget_min_lkr", "budget_max_lkr")


def keep_said_district(route: RouteDecision, brief: GiftBrief | None, message: str, turns: list[Turn]) -> None:
    """The router may keep only a district the customer said in this chat, or the brief's. A guessed one (the
    sender's or another recipient's district) is dropped, so delivery uses the recipient's saved district or says
    it used the sender's own (live test 2026-12-14: a watch for the father was "delivered to Colombo")."""
    district = route.params.district
    if not district:
        return
    if brief is not None and brief.district and brief.district.lower() == district.lower():
        return
    said = " ".join([message, *(t.user for t in turns)]).lower()
    if district.lower() in said:
        return
    logger.info("router district {} was not said in this chat: dropped", district)
    route.params.district = brief.district if brief is not None else None


def apply_brief(route: RouteDecision, brief: GiftBrief, prev: GiftBrief | None = None) -> None:
    """Fill this turn's params from the brief. The router's own values for this message win, except the recipient
    and the budget: the brief holds the ones agreed in the chat (the router also copies the sender's default budget
    on its own)."""
    p, c = route.params, route.params.constraints
    if brief.recipient:
        p.recipient = brief.recipient
    if brief.district and not p.district:
        p.district = brief.district
    if brief.delivery_date:
        p.delivery_date = brief.delivery_date
    if brief.occasion and not p.occasion:
        p.occasion = brief.occasion
    if brief.occasion and not c.occasion:
        c.occasion = brief.occasion
    if brief.budget_max_lkr is not None or brief.budget_min_lkr is not None:
        c.budget_max_lkr, c.budget_min_lkr = brief.budget_max_lkr, brief.budget_min_lkr
    if (prev is not None and brief.wants == "ideas" and "catalog_search" not in route.intents and not p.refers_to
            and (brief.gift_kind or brief.families or brief.likes)
            and any(getattr(brief, f) != getattr(prev, f) for f in _SEARCH_FIELDS)):
        # a new budget, kind or like for the same gift is a request for new ideas (live 2026-12-14: "budget should
        # be lower than 5000" came back as preference_update, and nothing was searched)
        route.intents = [i for i in route.intents if i not in ("direct", "preference_update")] + ["catalog_search"]
    if "catalog_search" in route.intents:
        if not c.families and brief.families:
            c.families = list(brief.families)
        if not p.search_text.strip():
            p.search_text = " ".join(x for x in [brief.gift_kind or "", *brief.likes] if x).strip()
    if brief.wants == "buy" and brief.chosen_ids:
        if not p.refers_to:
            p.refers_to = list(brief.chosen_ids)
        # buying what was shown is not a new search: load those products by id
        route.intents = [i for i in route.intents if i != "catalog_search"] or ["direct"]
