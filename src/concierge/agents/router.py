"""Router: one LLM call → a validated RouteDecision, then code post-processing.

The router only decides where to go and extracts this turn's params. It never saves facts (Distill does).
"""
from __future__ import annotations

import json
import re
from collections.abc import Callable
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

from loguru import logger

from concierge.config import Settings, get_settings
from concierge.ingest.rules_config import get_tag_rules, normalise
from concierge.llm.client import LLMError, chat_json
from concierge.llm.prompts import get_prompt_text
from concierge.memory.recall import RecallResult, _topic_patterns
from concierge.memory.semantic import UserProfile
from concierge.memory.short_term import Turn
from concierge.state import RouteDecision, RouteParams

PROMPT_NAME = "kapruka-router-system"
COLOMBO = ZoneInfo("Asia/Colombo")
FALLBACK_CLARIFY = "Sorry, could you say that again in a few words?"
LOW_CONFIDENCE_CLARIFY = "Could you tell me a little more about what you need?"
RECENT_TURNS = 4

_TOKEN = re.compile(r"[a-z0-9]+(?:-free)?|[,&]")
_TRIGGERS = {"no", "without", "avoid", "not"}
_JOINERS = {"and", "or", ",", "&"}
_FILLERS = {"any", "more", "added", "containing", "contain", "contains", "has", "have", "with", "the", "traces", "of"}


def _allergen_at(tokens: list[str], i: int, rules) -> tuple[str, int]:
    """(the word(s) at position i, how many tokens): two-word allergens first ("tree nuts", "sea food")."""
    if i + 1 < len(tokens):
        for joined in (f"{tokens[i]} {tokens[i + 1]}", f"{tokens[i]}{tokens[i + 1]}"):
            if normalise(joined, rules) in rules.allergens:
                return joined, 2
    return tokens[i], 1


def clean_search_text(text: str) -> tuple[str, list[str]]:
    """Remove negative phrases ("no X", "without X", "X-free", "allergic to X", …) from a search text.

    Embeddings do not understand negation, so these words would pull matching products closer. Returns the cleaned
    text and the removed words that are allergens (canonical names); other removed words are dropped.
    """
    rules = get_tag_rules()
    tokens = _TOKEN.findall(text.lower())
    out: list[str] = []
    removed: list[str] = []
    i = 0
    while i < len(tokens):
        t = tokens[i]
        nxt = tokens[i + 1] if i + 1 < len(tokens) else ""
        start = None
        if t.endswith("-free"):
            removed.append(t[:-5])
            i += 1
            continue
        if nxt == "free" and t not in _JOINERS:
            removed.append(t)
            i += 2
            continue
        if t in _TRIGGERS:
            start = i + 1
        elif (t == "allergic" and nxt == "to") or (t == "free" and nxt in ("from", "of")):
            start = i + 2
        if start is None:
            if t not in _JOINERS or out:
                out.append(t)
            i += 1
            continue
        i = start
        while i < len(tokens) and tokens[i] in _FILLERS:  # "no more nuts", "not containing nuts"
            i += 1
        if i < len(tokens):
            word, used = _allergen_at(tokens, i, rules)
            removed.append(word)
            i += used
        # "without peanuts or dairy": keep consuming while the next word is another allergen
        while i + 1 < len(tokens) and tokens[i] in _JOINERS:
            word, used = _allergen_at(tokens, i + 1, rules)
            if normalise(word, rules) not in rules.allergens:
                break
            removed.append(word)
            i += 1 + used
    while out and out[-1] in _JOINERS:
        out.pop()
    allergens = [a for a in dict.fromkeys(normalise(w, rules) for w in removed) if a in rules.allergens]
    return " ".join(w for w in out if w not in {",", "&"}), allergens


def memory_brief(recall: RecallResult, profile: UserProfile | None, turns: list[Turn]) -> str:
    """Recalled memory in short form for the router."""
    data: dict = {"recent_turns": [
        {"user": t.user, "assistant": t.assistant[:300], "recipients": t.recipients,
         "shown_products": [{"id": p.id, "name": p.name, "family": p.family, "price_lkr": p.price_lkr}
                            for p in t.shown_products]}
        for t in turns[-RECENT_TURNS:]]}
    if profile is not None:
        data["sender"] = {"district": profile.user.district, "default_budget_lkr": profile.user.default_budget_lkr}
        recs = {}
        for key, r in profile.recipients.items():
            recs[key] = {
                "relation": r.relation, "name": r.name, "aliases": r.aliases, "age_group": r.age_group,
                "district": r.logistics.district.value if r.logistics.district else None,
                "budgets_lkr": {k: b.max for k, b in r.fit.budget_lkr.items() if b.max is not None},
                "allergies": [a.value for a in r.safety.allergies],
                "dietary": [d.value for d in r.safety.dietary],
                "avoid_ingredients": [d.value for d in r.safety.avoid_ingredients],
                "past_gifts": [{"product_id": g.product_id, "name": g.name, "occasion": g.occasion,
                                "date": g.date.isoformat(), "outcome": g.outcome} for g in r.past_gifts[-3:]],
            }
        data["recipients"] = recs
    data["matched_recipients"] = recall.recipients
    data["recalled_taste"] = [f"{f.recipient}: {f.field} {f.value}" for f in recall.recalled_soft][:10]
    return json.dumps(data, ensure_ascii=False)


_NUMBER_DATE = re.compile(r"\b\d{1,2}(?:st|nd|rd|th)\b|\b\d{1,4}[/.-]\d{1,2}(?:[/.-]\d{1,4})?\b"
                          r"|\b\d{1,2}\s*(?:days?|weeks?)\b")


def says_a_date(message: str, words: list[str]) -> bool:
    """Does the customer give a day or date? ("today", "this Sunday", "15th", "12/25", "in 3 days")"""
    text = message.lower()
    return bool(_NUMBER_DATE.search(text)) or any(re.search(rf"(?<!\w){re.escape(w)}(?!\w)", text) for w in words)


def occasion_date(profile: UserProfile | None, recipient: str | None, occasion: str | None, today: date) -> date | None:
    """The next date of this recipient's occasion from memory ("birthday" on "02-03" -> the next 3 February)."""
    if profile is None or not recipient or not occasion:
        return None
    rec = profile.recipients.get(recipient) or next(
        (r for r in profile.recipients.values() if (r.relation or "").lower() == recipient.lower()), None)
    for d in (rec.occasions.important_dates if rec else []):
        if d.occasion.lower() != occasion.lower():
            continue
        try:
            month, day = (int(x) for x in d.date.split("-"))
        except ValueError:
            return None
        for year in (today.year, today.year + 1):
            try:
                when = date(year, month, day)
            except ValueError:  # 29 February in a short year
                when = date(year, month, 28)
            if when >= today:
                return when
    return None


# "other ones", "something else", "you showed this before": the user wants products not shown yet (2026-12-14)
_OTHER_PRODUCTS = re.compile(
    r"\b(others?|another|different|else|new ones?|not these|not those|more options|show me more)\b"
    r"|\bshow(ed|n)? (this|these|that|those|them|it) (before|already)\b|\balready (shown|showed|seen)\b", re.I)


def asks_for_other_products(message: str) -> bool:
    return bool(_OTHER_PRODUCTS.search(message))


_BRAND_WORDS = re.compile(r"\bbrand(s|ed)?\b", re.I)
_BUDGET_WORDS = re.compile(r"\b(budget|budjet|cheaper|cheap|price|lkr|rs|under|below|less|lower|expensive|afford)"
                           r"|\d{3,}", re.I)
_BELOW = re.compile(r"\b(?:lower than|less than|below|under|cheaper than)\s*(?:lkr|rs\.?)?\s*(\d[\d,]*)", re.I)


def _names_a_kind(message: str) -> bool:
    low = message.lower()
    return any(pat.search(low) for _, pat in _topic_patterns())


def _keep_last_kind(p: RouteParams, message: str, turns: list[Turn]) -> None:
    """Code backup (live 2026-12-14): "budget should be lower than LKR 5000" after dolls came back with no family,
    and the search returned vouchers. A budget-only follow-up keeps the families of the products just shown."""
    if p.constraints.families or not turns or not turns[-1].shown_products:
        return
    if not _BUDGET_WORDS.search(message) or _names_a_kind(message):
        return
    p.constraints.families = list(dict.fromkeys(sp.family for sp in turns[-1].shown_products if sp.family))


def _below_means_below(p: RouteParams, message: str) -> None:
    """"Lower than 5000" is below 5000: a LKR 5,000 item does not fit (the critic failed it three times)."""
    m = _BELOW.search(message)
    if m and p.constraints.budget_max_lkr is not None and \
            float(m.group(1).replace(",", "")) == p.constraints.budget_max_lkr:
        p.constraints.budget_max_lkr -= 1


class Router:
    def __init__(self, chat_json_fn: Callable[..., RouteDecision] = chat_json, settings: Settings | None = None) -> None:
        self.chat_json_fn = chat_json_fn
        self.settings = settings

    def _post(self, d: RouteDecision, today: date, message: str = "",
              profile: UserProfile | None = None, turns: list[Turn] | None = None) -> RouteDecision:
        p = d.params
        text, allergens = clean_search_text(p.search_text)
        p.search_text = text
        for a in allergens:
            if a not in p.constraints.exclude_allergens:
                p.constraints.exclude_allergens.append(a)
        if "catalog_search" in d.intents and asks_for_other_products(message):
            p.exclude_shown = True  # code backup: the router sometimes leaves this flag out
        if "catalog_search" in d.intents and _BRAND_WORDS.search(message):
            p.prefer_brands = True
        if "catalog_search" in d.intents:
            _keep_last_kind(p, message, turns or [])
        _below_means_below(p, message)
        if p.delivery_date is not None and p.delivery_date < today:
            logger.info("router date {} is in the past: dropped", p.delivery_date)
            p.delivery_date = None
        settings = self.settings or get_settings()
        if not says_a_date(message, settings.router.date_words):
            if p.delivery_date is not None:
                logger.info("router date {} was never said in the message: dropped", p.delivery_date)
            p.delivery_date = occasion_date(profile, p.recipient, p.occasion, today)
        min_conf = settings.router.min_confidence
        if d.confidence < min_conf and set(d.intents) != {"faq", "catalog_search"}:
            return RouteDecision(intents=["direct"], confidence=d.confidence, reasoning=d.reasoning, params=p,
                                 clarify=d.clarify or LOW_CONFIDENCE_CLARIFY)
        return d

    def run(self, message: str, recall: RecallResult, profile: UserProfile | None, turns: list[Turn],
            now: datetime) -> RouteDecision:
        local = now.replace(tzinfo=COLOMBO) if now.tzinfo is None else now.astimezone(COLOMBO)
        days = {(local.date() + timedelta(days=i)).strftime("%A"): (local.date() + timedelta(days=i)).isoformat()
                for i in range(1, 8)}
        body = json.dumps({"today": local.date().isoformat(), "weekday": local.strftime("%A"),
                           "time": local.strftime("%H:%M"), "next_7_days": days, "message": message}, ensure_ascii=False)
        messages = [{"role": "system", "content": get_prompt_text(PROMPT_NAME)},
                    {"role": "user", "content": f"{body}\nMEMORY: {memory_brief(recall, profile, turns)}"}]
        try:
            d = self.chat_json_fn(messages, RouteDecision, name="router")
        except LLMError as exc:
            logger.warning("router failed: {}", exc)
            return RouteDecision(intents=["direct"], confidence=0.0, reasoning="router error", clarify=FALLBACK_CLARIFY)
        return self._post(d, local.date(), message, profile, turns)
