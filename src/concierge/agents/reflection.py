"""Reflect / Revise (CLAUDE.md Phase 4, design 2026-12-09-phase4): the course's Reflection pattern.

Reflect = the LLM critic + the code safety check (agents/safety_check.py). Revise = an LLM that fixes the draft from
the merged critique, offered only the products that are still allowed.
"""
from __future__ import annotations

import json
from collections.abc import Callable

from loguru import logger

from concierge.agents.synthesiser import Synthesiser
from concierge.agents.types import AgentState, CriticVerdict, Draft, ReflectResult, Violation
from concierge.llm.client import chat_json
from concierge.llm.prompts import get_prompt_text
from concierge.memory.long_term import CatalogHit

CRITIC_PROMPT = "kapruka-reflection-critic"
REVISE_PROMPT = "kapruka-reflection-revise"
DESCRIPTION_CHARS = 300
FAQ_CHARS = 800


def reflect(state: AgentState | None, draft: Draft) -> ReflectResult:
    """Phase 3 pass-through slot; replaced by Reflector in the orchestrator (Task 4)."""
    return ReflectResult(passed=True, violations=[])


def _card(h: CatalogHit, state: AgentState) -> dict:
    p = h.payload
    per = state.logistics.per_product if state.logistics else {}
    keys = ("name", "family", "product_type", "price_lkr", "availability", "allergens", "may_contain_allergens",
            "dietary", "ingredient_flags", "toxic_to_pets", "fragrant", "flower_types", "colours", "occasions",
            "age_range", "age_restricted", "sizes", "url")
    card = {"id": h.id, **{k: p.get(k) for k in keys if p.get(k) not in (None, [], {})}}
    card["ingredients_verified"] = h.ingredients_verified
    card["description"] = str(p.get("description") or "")[:DESCRIPTION_CHARS]
    if h.id in per:
        card["delivery"] = per[h.id].reason
    return card


def critic_inputs(state: AgentState, draft: Draft, recommended: list[CatalogHit]) -> dict:
    data: dict = {"message": state.message, "today": state.now.date().isoformat(),
                  "draft": {"answer": draft.answer, "product_ids": draft.product_ids},
                  "constraints": state.constraints.model_dump(mode="json", exclude_defaults=True),
                  "recommended_products": [_card(h, state) for h in recommended]}
    if state.route:
        data["route"] = {"intents": state.route.intents, "params": state.route.params.model_dump(
            mode="json", exclude={"constraints"}, exclude_defaults=True)}
    if state.recall:
        r = state.recall
        data["memory"] = {"recipients": r.recipients, "structured": r.recalled_structured,
                          "taste": [f"{f.recipient}: {f.field} = {f.value}" for f in r.recalled_soft]}
    if state.catalog and state.catalog.past_gift:
        data["past_gift"] = state.catalog.past_gift.model_dump(mode="json")
    if state.logistics and state.logistics.general:
        data["delivery"] = state.logistics.general.model_dump(mode="json")
    if state.faq:
        f = state.faq
        data["faq_sources"] = {"cached_answer": f.cached_answer,
                               "chunks": [{"text": x.text[:FAQ_CHARS], "url": x.url} for x in f.chunks[:4]],
                               "web": [{"content": w.content[:FAQ_CHARS], "url": w.url} for w in f.web]}
    return data


class Critic:
    """The LLM critic (generation `reflection_critic`). A failing LLM passes with `error` set: the code check stays."""

    def __init__(self, chat_json_fn: Callable[..., CriticVerdict] = chat_json) -> None:
        self.chat_json_fn = chat_json_fn

    def run(self, state: AgentState, draft: Draft, recommended: list[CatalogHit] | None = None) -> CriticVerdict:
        if recommended is None:
            hits = {h.id: h for h in (state.catalog.hits if state.catalog else [])}
            recommended = [hits[i] for i in draft.product_ids if i in hits]
        messages = [{"role": "system", "content": get_prompt_text(CRITIC_PROMPT)},
                    {"role": "user", "content": json.dumps(critic_inputs(state, draft, recommended),
                                                           ensure_ascii=False, default=str)}]
        try:
            verdict = self.chat_json_fn(messages, CriticVerdict, name="reflection_critic")
            return verdict.model_copy(update={"error": None})
        except Exception as exc:  # the critic must never break a turn (design §4.4)
            logger.warning("reflection critic failed: {}", exc)
            return CriticVerdict(passed=True, error=f"critic unavailable: {exc}")


class Reviser:
    """The revise LLM (generation `reflection_revise`): fixes the draft using only the allowed products."""

    def __init__(self, chat_json_fn: Callable[..., Draft] = chat_json, synthesiser: Synthesiser | None = None) -> None:
        self.chat_json_fn = chat_json_fn
        self.synthesiser = synthesiser or Synthesiser()

    def run(self, state: AgentState, draft: Draft, violations: list[Violation], allowed_ids: list[str]) -> Draft:
        allowed = set(allowed_ids)
        hits = [h for h in (state.catalog.hits if state.catalog else []) if h.id in allowed]
        view = state.model_copy(update={"catalog": state.catalog.model_copy(update={"hits": hits})}) \
            if state.catalog else state
        data = self.synthesiser._inputs(view)
        data["draft"] = {"answer": draft.answer, "product_ids": draft.product_ids}
        data["critique"] = [v.model_dump(include={"product_id", "type", "detail", "source"}) for v in violations]
        messages = [{"role": "system", "content": get_prompt_text(REVISE_PROMPT)},
                    {"role": "user", "content": json.dumps(data, ensure_ascii=False, default=str)}]
        try:
            out = self.chat_json_fn(messages, Draft, name="reflection_revise")
        except Exception as exc:  # keep the old draft: the next Reflect round fails it again, then the fallback
            logger.warning("reflection revise failed: {}", exc)
            return draft
        out = out.model_copy(update={"product_ids": [i for i in out.product_ids if i in allowed],
                                     "from_fallback": False})
        if not hits:  # nothing allowed: keep the honest text; enforce_rules' "not searched" line would be wrong
            return out.model_copy(update={"product_ids": []})
        return self.synthesiser.enforce_rules(out, view)
