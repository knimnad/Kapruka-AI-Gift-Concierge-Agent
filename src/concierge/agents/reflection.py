"""Reflect / Revise: the course's Reflection pattern.

Reflect = the LLM critic + the code safety check (agents/safety_check.py); it passes only when both pass, and the
critic never sees the code check's result (user decision 2026-12-10). Revise = an LLM that fixes the draft from
the merged critique, offered only the products that are still allowed.
"""
from __future__ import annotations

import json
import time
from collections.abc import Callable

from loguru import logger

from concierge import tracing
from concierge.agents.safety_check import check_draft, recommended_ids
from concierge.agents.synthesiser import Synthesiser, memory_view, product_limit
from concierge.agents.types import (AgentState, CatalogResult, CriticVerdict, Draft, ReflectOutcome, delivery_district_from,
                                    Violation)
from concierge.config import Settings, get_settings
from concierge.llm.client import chat_json
from concierge.llm.prompts import get_prompt_text
from concierge.memory.long_term import CatalogHit

CRITIC_PROMPT = "kapruka-reflection-critic"
REVISE_PROMPT = "kapruka-reflection-revise"
DESCRIPTION_CHARS = 300
FAQ_CHARS = 800
MAX_EARLIER_MESSAGES = 3
MAX_EARLIER = 8
MAX_DELIVERY_CHECKS = 8  # enough to show the pattern (they share the district and date) without a long input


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
    return card  # no code check result: the critic judges on its own (user decision 2026-12-10)


def critic_inputs(state: AgentState, draft: Draft, recommended: list[CatalogHit]) -> dict:
    data: dict = {"message": state.message, "today": state.now.date().isoformat(),
                  "draft": {"answer": draft.answer, "product_ids": draft.product_ids},
                  "constraints": state.constraints.model_dump(mode="json", exclude_defaults=True),
                  "recommended_products": [_card(h, state) for h in recommended]}
    if state.route:
        data["route"] = {"intents": state.route.intents, "params": state.route.params.model_dump(
            mode="json", exclude={"constraints"}, exclude_defaults=True)}
    if state.recall:
        data["memory"] = memory_view(state)
        said = [t.user for t in state.recall.recalled_st[-MAX_EARLIER_MESSAGES:]]
        if said:  # "my cousin in Anuradhapura" two turns back is not an invented recipient (live 2026-12-14)
            data["earlier_user_messages"] = said
        earlier = {p.id: p for t in state.recall.recalled_st for p in t.shown_products}
        if earlier:  # shown in earlier turns: the draft may name them as context ("cheaper than ...")
            data["earlier_products"] = [{"name": p.name, "price_lkr": p.price_lkr}
                                        for p in list(earlier.values())[-MAX_EARLIER:]]
    if state.brief is not None:  # agreed in this chat: grounded, not invented (2026-12-14)
        data["gift_brief"] = state.brief.model_dump(mode="json", exclude_defaults=True)
    if state.catalog and state.catalog.past_gift:
        data["past_gift"] = state.catalog.past_gift.model_dump(mode="json")
    if state.logistics and state.logistics.general:
        data["delivery"] = state.logistics.general.model_dump(mode="json")
    if delivery_district_from(state):
        data["delivery_district_from"] = delivery_district_from(state)
    if state.logistics and state.logistics.per_product:
        # every product checked this turn, not only the recommended ones: an answer that says "none of them can
        # arrive in time" recommends nothing, and must still be checkable (eval S09)
        hits = _hit_map(state)
        data["delivery_checks"] = [
            {"product": str(hits[pid].payload.get("name") or pid) if pid in hits else pid,
             "feasible": r.feasible, "reason": r.reason}
            for pid, r in list(state.logistics.per_product.items())[:MAX_DELIVERY_CHECKS]]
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
        try:  # input building included: a bad memory shape must not break the turn either
            if recommended is None:
                hits = {h.id: h for h in (state.catalog.hits if state.catalog else [])}
                recommended = [hits[i] for i in draft.product_ids if i in hits]
            messages = [{"role": "system", "content": get_prompt_text(CRITIC_PROMPT)},
                        {"role": "user", "content": json.dumps(critic_inputs(state, draft, recommended),
                                                               ensure_ascii=False, default=str)}]
            verdict = self.chat_json_fn(messages, CriticVerdict, name="reflection_critic",
                                        model=get_settings().env.critic_model)
            return verdict.model_copy(update={"error": None})
        except Exception as exc:  # the critic must never break a turn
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


# ---------------------------------------------------------------------------
# The loop: Reflect (critic + code check) → Revise → Reflect ...
# ---------------------------------------------------------------------------

Emit = Callable[[str, str, str, float], None]
Research = Callable[[AgentState, set[str]], list[CatalogHit]]

NEED_WORDS = {"allergy": "allergies", "dietary": "dietary needs", "age": "age", "pet": "pets",
              "pollen": "pollen or fragrance sensitivity", "family": "categories to avoid", "budget": "the budget",
              "stock": "stock", "delivery": "the delivery date", "warning": "unverified ingredients",
              "grounding": "facts I could not confirm", "preference": "their tastes", "occasion": "the occasion",
              "size": "sizes"}
# Violation types the code check also decides from the product's tags (used by safe_fallback).
TAG_TYPES = {"allergy", "dietary", "budget", "stock"}
# Fixed by rewording (a missing warning line, a wrong price or fact), not by removing the product.
KEEP_PRODUCT_TYPES = {"warning", "grounding"}
FALLBACK_QUESTION = "Would you like me to look for a different kind of gift, or change the budget or date?"


def _hit_map(state: AgentState) -> dict[str, CatalogHit]:
    return {h.id: h for h in (state.catalog.hits if state.catalog else [])}


def _code_ok(state: AgentState, hit: CatalogHit) -> bool:
    """A product the code check would accept (a missing warning line does not count: code adds it)."""
    view = state.model_copy(update={"catalog": CatalogResult(hits=[hit])})
    return all(not v.blocking or v.type == "warning"
               for v in check_draft(view, Draft(answer="", product_ids=[hit.id])))


def _names(state: AgentState, ids) -> str:
    hits = _hit_map(state)
    return ", ".join(str(hits[i].payload.get("name") or i) if i in hits else i for i in ids)


def _round_summary(i: int, blocking: list[Violation], critic_skipped: bool = False) -> str:
    if not blocking:
        return f"round {i}: passed"
    code = sum(v.source == "safety_check" for v in blocking)
    who = "critic skipped" if critic_skipped else f"{len(blocking) - code} by critic"
    return f"round {i}: {len(blocking)} violation(s): {code} by safety check, {who} — {blocking[0].detail}"


def safe_fallback(state: AgentState, violations: list[Violation], allowed_ids: list[str], max_products: int,
                  synthesiser: Synthesiser | None = None) -> Draft:
    """An honest answer built by code after the last round failed: never names a failing product.

    Code-checked alternatives are listed only when what failed is something the code check decides (tag facts) or
    wording: they pass that very check. When the critic failed the fit (occasion, taste, size, ...), the
    alternatives were never judged for it, so none are listed.
    """
    blocking = [v for v in violations if v.blocking]
    if state.route and state.route.intents == ["faq"]:
        return _faq_fallback(state)
    if _chat_only(state):
        return _chat_fallback(state)
    needs = list(dict.fromkeys(NEED_WORDS.get(v.type, v.type) for v in blocking))
    parts = ["I'm sorry, I couldn't prepare a recommendation that I'm sure meets every need this time"
             + (f" ({', '.join(needs)})." if needs else ".")]
    hits = _hit_map(state)
    fit_failed = any(v.source == "critic" and v.type not in TAG_TYPES | KEEP_PRODUCT_TYPES for v in blocking)
    ids = [] if fit_failed else [i for i in allowed_ids if i in hits][:max_products]
    if ids:
        lines = []
        for i in ids:
            p = hits[i].payload
            price = p.get("price_lkr")
            price_txt = f"LKR {price:,.0f}" if isinstance(price, (int, float)) else "price not listed"
            lines.append(f"- {p.get('name') or i}: {price_txt}")  # each product card has its own link button
        parts.append("These options pass every safety check I can run:\n" + "\n".join(lines))
    elif state.faq and state.faq.sources:
        parts.append("You can check Kapruka's own pages here: " + ", ".join(state.faq.sources[:3]))
    body = Draft(answer="\n\n".join(parts), product_ids=ids)
    if ids:  # warning lines for unverified ingredients, max products
        body = (synthesiser or Synthesiser()).enforce_rules(body, state)
    return Draft(answer=f"{body.answer}\n\n{FALLBACK_QUESTION}", product_ids=body.product_ids,
                 asked_question=True, from_fallback=True)


def _chat_only(state: AgentState) -> bool:
    """A direct / preference-update answer with no products: chit-chat, a memory question or a "noted" line."""
    return (state.route is not None and set(state.route.intents) <= {"direct", "preference_update"}
            and not _hit_map(state))


def _chat_fallback(state: AgentState) -> Draft:
    """A chat answer the critic failed: the saved facts as code wrote them, never the product apology (UI
    2026-12-11: "hi good evening" ended in "couldn't prepare a recommendation ... change the budget or date?")."""
    if state.recall and state.recall.recipients and state.direct and state.direct.note:
        text = "Here is what I have saved:\n" + state.direct.note
    else:
        text = "Hello! I'm your gift concierge."
    return Draft(answer=f"{text}\n\nTell me who the gift is for and the occasion, or ask me about delivery or ordering.",
                 from_fallback=True)


def _faq_fallback(state: AgentState) -> Draft:
    """A question about Kapruka the sources could not confirm: point to the pages, never ask about gifts (eval S29)."""
    parts = ["I'm sorry, I couldn't confirm the answer to this from Kapruka's pages."]
    if state.faq and state.faq.sources:
        parts.append("You can check Kapruka's own pages here: " + ", ".join(state.faq.sources[:3]))
    parts.append("Kapruka's support team can also confirm it for you.")
    return Draft(answer="\n\n".join(parts), product_ids=[], from_fallback=True)


def _with_notes(draft: Draft, notes: list[Violation]) -> Draft:
    """Intolerances never block: code adds one short note per product unless the answer already says so."""
    answer = draft.answer
    for v in notes:
        if v.type != "intolerance":
            continue
        word = v.detail.split(" intolerance")[0].rsplit(" ", 1)[-1]  # "... has a lactose intolerance" → lactose
        if v.product_id in draft.product_ids and word.lower() not in answer.lower():
            answer += f"\n\nNote: {v.detail}."
    return draft.model_copy(update={"answer": answer})


class Reflector:
    """Draft → Reflect (critic + code safety check) → Revise, at most `reflection.max_iterations` Reflect rounds.

    An FAQ-only answer gets `reflection.faq_max_iterations` rounds (one), then the honest FAQ fallback. A round
    whose code safety check already failed skips the critic call (`reflection.skip_critic_when_code_fails`).
    """

    def __init__(self, critic: Critic | None = None, reviser: Reviser | None = None,
                 settings: Settings | None = None) -> None:
        self.critic = critic or Critic()
        self.reviser = reviser or Reviser()
        self.settings = settings

    @property
    def _s(self) -> Settings:
        return self.settings or get_settings()

    def _allowed(self, state: AgentState, removed: set[str]) -> list[str]:
        return [h.id for h in (state.catalog.hits if state.catalog else [])
                if h.id not in removed and _code_ok(state, h)]

    def _research(self, state: AgentState, removed: set[str], research: Research) -> None:
        try:
            found = research(state, set(removed))
        except Exception as exc:
            logger.warning("reflection re-search failed: {}", exc)
            return
        have = set(_hit_map(state))
        new = [h for h in found if h.id not in removed and h.id not in have and _code_ok(state, h)]
        if new and state.catalog is not None:
            state.catalog.hits.extend(new)

    def run(self, state: AgentState, draft: Draft, emit: Emit | None = None,
            research: Research | None = None) -> ReflectOutcome:
        cfg = self._s.reflection
        max_products = product_limit(state, self._s)
        emit = emit or (lambda *a: None)
        removed: set[str] = set()
        every: list[Violation] = []
        by_critic = by_code = missed = critic_errors = 0
        researched = passed = False
        preference: float | None = None
        last_blocking: list[Violation] = []
        faq_only = state.route is not None and state.route.intents == ["faq"]
        rounds = min(cfg.faq_max_iterations, cfg.max_iterations) if faq_only else cfg.max_iterations
        if _chat_only(state):
            rounds = min(cfg.chat_max_iterations, cfg.max_iterations)
        i = 0
        for i in range(1, rounds + 1):
            t0 = time.perf_counter()
            code = check_draft(state, draft)
            critic: list[Violation] = []
            critic_ran = False
            # the code check already failed this round: Revise is certain, so the critic call would only add time
            skip = cfg.skip_critic_when_code_fails and any(v.blocking for v in code)
            if cfg.critic_enabled and not skip:
                hits = _hit_map(state)
                verdict = self.critic.run(state, draft, [hits[x] for x in recommended_ids(state, draft)])
                critic_ran = verdict.error is None
                critic_errors += verdict.error is not None
                if critic_ran:
                    preference = verdict.preference_score
                if not verdict.passed:
                    critic = [Violation(product_id=v.product_id, type=v.type, detail=v.detail, source="critic")
                              for v in verdict.violations]
            blocking = [v for v in code + critic if v.blocking]
            every.extend(code + critic)
            by_code += sum(v.source == "safety_check" for v in blocking)
            by_critic += sum(v.source == "critic" for v in blocking)
            if critic_ran:
                flagged = {v.product_id for v in critic}
                missed += sum(1 for v in code if v.blocking and v.product_id not in flagged)
            emit("reflect", "error" if blocking else "ok",
                 _round_summary(i, blocking, critic_skipped=skip and cfg.critic_enabled), t0)
            last_blocking = blocking
            if not blocking:
                draft, passed = _with_notes(draft, [v for v in code if not v.blocking]), True
                break
            removed |= {v.product_id for v in blocking if v.product_id and v.type not in KEEP_PRODUCT_TYPES}
            if i == rounds:
                break
            allowed = self._allowed(state, removed)
            if research and not researched and removed and len(allowed) < max_products:
                researched = True
                self._research(state, removed, research)
                allowed = self._allowed(state, removed)
            t1 = time.perf_counter()
            before = set(draft.product_ids)
            draft = self.reviser.run(state, draft, blocking, allowed)
            gone, added = before - set(draft.product_ids), set(draft.product_ids) - before
            change = "; ".join(x for x in (f"removed {_names(state, sorted(gone))}" if gone else "",
                                           f"added {_names(state, sorted(added))}" if added else "") if x)
            emit("revise", "ok", change or "reworded the answer", t1)
        if not passed:
            draft = safe_fallback(state, last_blocking, self._allowed(state, removed), max_products,
                                  self.reviser.synthesiser)
        for name, value in (("reflection_pass", passed), ("reflection_iterations", i),
                            ("violations_caught_by_critic", by_critic),
                            ("violations_caught_by_safety_check", by_code), ("violations_missed_by_critic", missed)):
            tracing.score_trace(name, float(value))
        if preference is not None:
            tracing.score_trace("preference_score", preference)
        return ReflectOutcome(draft=draft, passed=passed, iterations=i, violations=every, by_critic=by_critic,
                              by_safety_check=by_code, missed_by_critic=missed, critic_errors=critic_errors,
                              preference_score=preference)
