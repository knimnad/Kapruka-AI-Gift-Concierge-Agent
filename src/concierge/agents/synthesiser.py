"""Synthesiser: one LLM call writes the draft from the tool results and recalled memory only.

Code after the LLM enforces what must not depend on a prompt: only this turn's products, at most
`product_limit` (3 by default, more when the user asks, up to `synthesiser.max_products_asked`), and the fixed unverified-ingredients warning + link for allergic recipients.
"""
from __future__ import annotations

import json
import re
from collections.abc import Callable

from loguru import logger

from concierge.agents.brands import find_brand
from concierge.agents.constraints import resolve_recipients
from concierge.agents.safety_check import needs_warning
from concierge.agents.types import AgentState, Draft
from concierge.config import Settings, get_settings
from concierge.llm.client import LLMError, chat_json
from concierge.llm.prompts import UNVERIFIED_INGREDIENTS_WARNING, get_prompt_text
from concierge.memory.long_term import CatalogHit
from concierge.memory.short_term import ShownProduct

PROMPT_NAME = "kapruka-synthesiser-system"
MAX_PRODUCTS_IN_PROMPT = 8
RECENT_ANSWER_CHARS = 700  # enough of an earlier answer to follow the chat ("the second one", "cheaper")
DESCRIPTION_CHARS = 160  # enough for what a product is for; the whole page is too long
_PRICE = re.compile(r"\b(?:lkr|rs\.?|usd)\s*(\d[\d,]*(?:\.\d+)?)|\$\s*(\d[\d,]*(?:\.\d+)?)", re.I)
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
CAP_NOTE = "I can show up to {n} products at a time, so here are {n}. Ask for more and I'll show you others."
ORDER_NOTE = ("To buy it, tap \"View on kapruka.com\" on the product card and order it there "
              "(I can't place orders for you).")
NO_SEARCH_ANSWER = ("I haven't searched Kapruka's catalog for this yet. Would you like me to find some gift ideas? "
                    "Tell me who it is for and your budget.")


def _amount(text: str) -> float:
    return float(text.replace(",", ""))


def known_amounts(state: AgentState) -> set[float]:
    """Amounts already said in this turn, not prices from the catalog: the customer's message, the question code
    asks, the budget in the constraints and the gift brief, and the sender's usual budget."""
    texts = [state.message, (state.route.clarify or "") if state.route else ""]
    out = {_amount(m) for t in texts for m in _NUMBER.findall(t)}
    c = state.constraints
    out |= {v for v in (c.budget_max_lkr, c.budget_min_lkr, state.assumed_budget_lkr) if v is not None}
    if state.brief is not None:
        out |= {v for v in (state.brief.budget_max_lkr, state.brief.budget_min_lkr) if v is not None}
    if state.profile is not None and state.profile.user.default_budget_lkr:
        out.add(float(state.profile.user.default_budget_lkr))
    if c.budget_max_lkr is not None:
        out.add(c.budget_max_lkr + 1)  # "below 5,000" is kept as a 4,999 limit
    return out


def invents_a_price(answer: str, state: AgentState) -> bool:
    """A price in the answer that is not an amount already said this turn (no products were searched)."""
    known = known_amounts(state)
    return any(_amount(a or b) not in known for a, b in _PRICE.findall(answer))


def product_limit(state: AgentState, settings: Settings | None = None) -> int:
    """How many products this answer may show: the default, or the number asked for up to the cap."""
    cfg = (settings or get_settings()).synthesiser
    asked = state.route.params.count if state.route else None
    return min(asked, cfg.max_products_asked) if asked else cfg.max_products


def memory_view(state: AgentState) -> dict:
    """Recalled memory for THIS turn's recipients only (the same people build_constraints uses).

    "now a gift for my brother" after a turn about the wife: Recall still points at the wife, but her allergies and
    tastes must not shape the brother's answer or its review.
    """
    r = state.recall
    if r is None:
        return {}
    keys = r.recipients
    if state.profile is not None and state.route is not None and not r.summary_mode:
        keys = resolve_recipients(state.route, r, state.profile, state.message)
    structured = r.recalled_structured if r.summary_mode else {k: v for k, v in r.recalled_structured.items() if k in keys}
    return {"recipients": keys, "summary_mode": r.summary_mode, "structured": structured,
            "taste": [f"{f.recipient}: {f.field} = {f.value}" for f in r.recalled_soft if f.recipient in keys]}


def _hits(state: AgentState) -> dict[str, CatalogHit]:
    return {h.id: h for h in (state.catalog.hits if state.catalog else [])}


def _price(p: dict) -> str:
    v = p.get("price_lkr")
    return f"LKR {v:,.0f}" if isinstance(v, (int, float)) else "price not listed"


def shown_products(draft: Draft, state: AgentState) -> list[ShownProduct]:
    hits = _hits(state)
    out = []
    for pid in draft.product_ids:
        if pid in hits:
            p = hits[pid].payload
            out.append(ShownProduct(id=pid, name=p.get("name") or pid, family=p.get("family"),
                                    price_lkr=p.get("price_lkr"), url=p.get("url")))
    return out


class Synthesiser:
    def __init__(self, chat_json_fn: Callable[..., Draft] = chat_json, settings: Settings | None = None) -> None:
        self.chat_json_fn, self.settings = chat_json_fn, settings

    def _inputs(self, state: AgentState) -> dict:
        data: dict = {"message": state.message, "today": state.now.date().isoformat(),
                      "max_products": product_limit(state, self.settings)}
        if state.route:
            data["route"] = {"intents": state.route.intents, "params": state.route.params.model_dump(
                mode="json", exclude={"constraints"}), "clarify": state.route.clarify}
        data["constraints"] = state.constraints.model_dump(mode="json", exclude_defaults=True)
        if state.assumed_budget_lkr is not None:
            data["assumed_budget_lkr"] = state.assumed_budget_lkr
        if state.brief is not None:  # what this chat has agreed so far: who, where, when, budget, the product picked
            data["gift_brief"] = state.brief.model_dump(mode="json", exclude_defaults=True)
        if state.recall:
            r = state.recall
            data["memory"] = {**memory_view(state), "recent_turns": [
                {"user": t.user, "assistant": t.assistant[:RECENT_ANSWER_CHARS],
                 "products": [{"name": p.name, "price": _price({"price_lkr": p.price_lkr})} for p in t.shown_products]}
                for t in r.recalled_st[-3:]]}
            if r.stale_facts:
                data["confirm_hint"] = ("Ask ONE short question to confirm this old fact: " +
                                        "; ".join(f"{f.recipient} {f.field} = {f.value}" for f in r.stale_facts[:1]))
        if state.catalog:
            c = state.catalog
            per = state.logistics.per_product if state.logistics else {}
            data["products"] = [{
                "id": h.id, "name": h.payload.get("name"), "price": _price(h.payload),
                "availability": h.payload.get("availability"), "url": h.payload.get("url"),
                "family": h.payload.get("family"),
                **dict(zip(("brand", "brand_from"), find_brand(h.payload))),
                "ingredients_verified": h.ingredients_verified,
                "allergens": h.payload.get("allergens"), "may_contain": h.payload.get("may_contain_allergens"),
                "delivery": per[h.id].reason if h.id in per else None,
                # the critic judges occasion fit from these, so the writer must see them too (eval S06 / S10)
                "occasions": h.payload.get("occasions") or [],
                "description": str(h.payload.get("description") or "")[:DESCRIPTION_CHARS],
            } for h in c.hits[:max(MAX_PRODUCTS_IN_PROMPT, product_limit(state, self.settings) + 2)]]
            data["catalog_notes"] = {"weak": c.weak, "relaxed": c.relaxations, "error": c.error}
            if c.past_gift:
                data["past_gift"] = c.past_gift.model_dump(mode="json")
        if state.logistics:
            g = state.logistics.general
            data["delivery"] = g.model_dump(mode="json") if g else {"error": state.logistics.error}
        if state.faq:
            f = state.faq
            data["faq"] = {"cached_answer": f.cached_answer,
                           "chunks": [{"section": x.section, "text": x.text[:1200], "url": x.url} for x in f.chunks[:4]],
                           "web": [{"title": w.title, "content": w.content[:1200], "url": w.url} for w in f.web],
                           "sources": f.sources, "may_be_incomplete": f.incomplete, "error": f.error}
        if state.direct:
            data["direct_note"] = state.direct.note
        return data

    def run(self, state: AgentState) -> Draft:
        messages = [{"role": "system", "content": get_prompt_text(PROMPT_NAME)},
                    {"role": "user", "content": json.dumps(self._inputs(state), ensure_ascii=False, default=str)}]
        try:
            draft = self.chat_json_fn(messages, Draft, name="synthesiser")
            draft = draft.model_copy(update={"from_fallback": False})  # only code may set it
        except LLMError as exc:
            logger.warning("synthesiser failed, using the plain fallback: {}", exc)
            draft = self.fallback(state)
        return self.enforce_rules(draft, state)

    def enforce_rules(self, draft: Draft, state: AgentState) -> Draft:
        hits = _hits(state)
        if not hits and invents_a_price(draft.answer, state):
            # no products were searched this turn, so a price in the text is not from the catalog (a budget the
            # customer gave or the question offers is fine: live 2026-12-14)
            logger.warning("draft named a price with no products this turn: replaced")
            return Draft(answer=NO_SEARCH_ANSWER, asked_question=True, from_fallback=True)
        limit = product_limit(state, self.settings)
        ids = [pid for pid in dict.fromkeys(draft.product_ids) if pid in hits][:limit]
        answer = draft.answer.rstrip()
        asked = state.route.params.count if state.route else None
        if asked and asked > limit and ids:
            note = CAP_NOTE.format(n=limit)
            if note not in answer:
                answer += "\n\n" + note
        refs = state.route.params.refers_to if state.route else []
        wants_to_buy = state.brief is not None and state.brief.wants == "buy"  # from the chat's meaning (brief)
        if refs and ids and wants_to_buy and ORDER_NOTE not in answer:
            answer += "\n\n" + ORDER_NOTE  # a picked product: say how to buy it (live 2026-12-14)
        for pid in ids:
            h = hits[pid]
            url = h.payload.get("url") or ""
            if needs_warning(h, state) and url and UNVERIFIED_INGREDIENTS_WARNING.format(url=url) not in answer:
                answer += f"\n\n{h.payload.get('name') or pid}: " + UNVERIFIED_INGREDIENTS_WARNING.format(url=url)
        return Draft(answer=answer, product_ids=ids, asked_question=draft.asked_question,
                     from_fallback=draft.from_fallback)

    def fallback(self, state: AgentState) -> Draft:
        """A plain answer built by code from the tool results, so the user still gets real data."""
        parts: list[str] = []
        ids: list[str] = []
        if state.catalog and state.catalog.hits:
            lines = []
            for h in state.catalog.hits[: product_limit(state, self.settings)]:
                ids.append(h.id)
                lines.append(f"- {h.payload.get('name') or h.id}: {_price(h.payload)} {h.payload.get('url') or ''}".rstrip())
            parts.append("Here is what I found on Kapruka:\n" + "\n".join(lines))
        elif state.catalog and state.catalog.error:
            parts.append("Sorry, product search is not available right now.")
        if state.logistics and state.logistics.general:
            parts.append(f"Delivery: {state.logistics.general.reason}.")
        if state.faq:
            if state.faq.cached_answer:
                parts.append(state.faq.cached_answer)
            elif state.faq.chunks:
                parts.append(state.faq.chunks[0].text[:600] + f"\nSource: {state.faq.chunks[0].url}")
        if not parts:
            parts.append("Sorry, I could not prepare an answer right now. Could you try again?")
        return Draft(answer="\n\n".join(parts), product_ids=ids, from_fallback=True)
