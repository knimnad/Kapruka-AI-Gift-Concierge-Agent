"""The orchestrator: one user turn in plain Python.

Recall → Route (+ the gift brief, written in parallel) → Build constraints → Ask first (when the brief misses who,
what or the budget) → Dispatch (parallel specialists) → Synthesise → Reflect → Answer, then Save Memory (with the
brief), CAG save (FAQ only) and a background Distill. No agent framework.
"""
from __future__ import annotations

import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from datetime import datetime
from zoneinfo import ZoneInfo

from loguru import logger

from concierge import tracing
from concierge.agents.catalog_agent import CatalogAgent
from concierge.agents.chat_agent import ChatAgent
from concierge.agents.brief import (BriefWriter, apply_brief, fix_said_weekday, keep_said_district, last_brief,
                                   settle_brief, take_said_date)
from concierge.agents.clarify import assumed_budget, brief_question
from concierge.agents.constraints import build_constraints, resolve_recipients
from concierge.agents.direct_agent import DirectAgent
from concierge.agents.faq_agent import FaqAgent
from concierge.agents.logistics_agent import LogisticsAgent
from concierge.agents.purchase import HOW_TO_BUY_SOURCES, purchase_answer, purchase_steps
from concierge.agents.references import resolve_refs
from concierge.agents.reflection import Reflector, safe_fallback
from concierge.agents.small_talk import CHAT_FALLBACK, small_talk_reply
from concierge.agents.router import Router
from concierge.agents.synthesiser import Synthesiser, shown_products
from concierge.agents.turn_view import faq_view, product_cards
from concierge.agents.types import (AgentState, CatalogResult, Draft, FaqResult, FaqView, LogisticsResult,
                                    ReflectOutcome, StepEvent, TurnResult)
from concierge.config import Settings, get_settings
from concierge.llm.client import usage_tracker
from concierge.memory.long_term import CatalogHit
from concierge.memory.recall import RecallResult
from concierge.memory.semantic import UserProfile
from concierge.memory.short_term import ShortTermMemory, Turn
from concierge.state import GiftBrief, RouteDecision, TurnConstraints

COLOMBO = ZoneInfo("Asia/Colombo")
EventFn = Callable[[StepEvent], None]


class _Steps:
    """Collects StepEvents for the result and forwards each one to the UI hook."""

    def __init__(self, on_event: EventFn | None) -> None:
        self.events: list[StepEvent] = []
        self.on_event = on_event

    def add(self, step: str, status: str, summary: str, t0: float, data: dict | None = None) -> None:
        ev = StepEvent(step=step, status=status, summary=summary, latency_ms=int((time.perf_counter() - t0) * 1000),
                       data=data)
        self.events.append(ev)
        if self.on_event:
            try:
                self.on_event(ev)
            except Exception as exc:  # a broken UI hook must not break the turn
                logger.warning("on_event failed: {}", exc)


class Orchestrator:
    def __init__(self, *, store, recall, router, catalog, logistics, faq, direct, synthesiser, distiller,
                 st_factory: Callable[[str], ShortTermMemory] = ShortTermMemory, settings: Settings | None = None,
                 reflector: Reflector | None = None, chat: ChatAgent | None = None,
                 briefer: BriefWriter | None = None) -> None:
        self.store, self.recall, self.router = store, recall, router
        self.briefer = briefer or BriefWriter()
        self.chat = chat or ChatAgent()
        self.catalog, self.logistics, self.faq, self.direct = catalog, logistics, faq, direct
        self.synthesiser, self.distiller, self.st_factory = synthesiser, distiller, st_factory
        self.reflector = reflector or Reflector()
        self.settings = settings or get_settings()
        self._pool = ThreadPoolExecutor(max_workers=self.settings.orchestrator.max_workers, thread_name_prefix="agent")
        self._bg = ThreadPoolExecutor(max_workers=1, thread_name_prefix="distill")  # two Distills never overlap
        self._pending: dict[str, Future] = {}

    @classmethod
    def default(cls) -> "Orchestrator":
        """Real components: seeded profiles, the Qdrant index and the configured LLM."""
        from concierge.memory.distill import Distiller
        from concierge.memory.fact_embeddings import FactEmbeddingCache
        from concierge.memory.recall import Recall
        from concierge.memory.semantic import ProfileStore

        store = ProfileStore()
        cache = FactEmbeddingCache()
        cache.sync(store.load())
        return cls(store=store, recall=Recall(store, cache), router=Router(), catalog=CatalogAgent(),
                   logistics=LogisticsAgent(), faq=FaqAgent(), direct=DirectAgent(), synthesiser=Synthesiser(),
                   distiller=Distiller(store, cache))

    # ---------- background ----------

    def _wait_for_session(self, session_id: str) -> None:
        """Wait for the previous turn's Distill of this session, so a fact said a moment ago is in the profile."""
        fut = self._pending.get(session_id)
        if fut is None or fut.done():
            return
        try:
            fut.result(timeout=self.settings.orchestrator.distill_wait_s)
        except FutureTimeout:
            logger.warning("previous Distill for session {} still running: continuing", session_id)
        except Exception:
            pass  # logged in _distill

    def wait_for_background(self, timeout: float | None = None) -> None:
        for fut in list(self._pending.values()):
            try:
                fut.result(timeout=timeout)
            except Exception:
                pass

    def close(self) -> None:
        self.wait_for_background()
        self._pool.shutdown(wait=True)
        self._bg.shutdown(wait=True)

    def _distill(self, user_id: str, message: str, answer: str, shown, intents: list[str], recipients: list[str],
                 steps: _Steps) -> None:
        t0 = time.perf_counter()
        try:
            changes = self.distiller.run(user_id, message, answer, shown, intents, recipients)
            saved = [ch for ch in changes if ch.action in ("new", "update", "removed")]
            for ch in saved:
                steps.add("memory_saved", "ok", f"{ch.recipient}: {ch.field} {ch.action} → {ch.new or ch.old}", t0,
                          data=ch.model_dump(include={"recipient", "field", "action", "old", "new"}))
            steps.add("distill", "ok", f"{len(saved)} memory change(s) saved", t0)
        except Exception as exc:
            logger.error("distill failed: {}", exc)
            steps.add("distill", "error", "could not update memory", t0)

    # ---------- one turn ----------

    def _call(self, steps: _Steps, step: str, fn: Callable, fallback, summary: Callable) -> object:
        t0 = time.perf_counter()
        try:
            out = fn()
            steps.add(step, "ok", summary(out), t0)
            return out
        except Exception as exc:  # a failed tool never ends the turn
            logger.error("{} failed: {}", step, exc)
            steps.add(step, "error", f"{step} unavailable", t0)
            return fallback(exc)

    def run_turn(self, user_id: str, session_id: str, message: str, *, now: datetime | None = None,
                 on_event: EventFn | None = None, tags: list[str] | None = None) -> TurnResult:
        now = now.astimezone(COLOMBO) if now and now.tzinfo else (now.replace(tzinfo=COLOMBO) if now else datetime.now(COLOMBO))
        self._wait_for_session(session_id)
        usage_before = usage_tracker.totals()
        steps = _Steps(on_event)
        with tracing.trace_turn(session_id=session_id, user_id=user_id, tags=tags):
            result = self._turn(user_id, session_id, message, now, steps)
            result.trace_url = tracing.get_trace_url()
        after = usage_tracker.totals()
        result.usage = {k: round(after.get(k, 0) - usage_before.get(k, 0), 6) for k in after}
        return result

    def _turn(self, user_id: str, session_id: str, message: str, now: datetime, steps: _Steps) -> TurnResult:
        st = self.st_factory(session_id)
        profile = self.store.get(user_id)
        fixed = small_talk_reply(message, profile)
        if fixed is not None:  # a pure greeting, thanks or bye: no Recall, no router
            t0 = time.perf_counter()
            route = RouteDecision(intents=["direct"], confidence=1.0, reasoning="small talk",
                                  params={"chit_chat": True})
            steps.add("route", "ok", "small talk (no router)", t0)
            return self._chat_turn(message, fixed, route, now, st, profile, steps, small_talk=True)

        recall: RecallResult = self._call(
            steps, "recall", lambda: self.recall.run(user_id, message, st), lambda e: RecallResult(recalled_st=st.turns),
            lambda r: f"recipients: {', '.join(r.recipients) or 'none'}; {len(r.used_facts)} fact(s) used")
        t0 = time.perf_counter()
        prev_brief = last_brief(st.turns)
        # the brief writer reads the chat at the same time as the router: two small calls, no extra wait
        brief_job = tracing.submit_in_context(self._pool, self.briefer.run, message, st.turns, prev_brief, profile, now)
        route: RouteDecision = self.router.run(message, recall, profile, recall.recalled_st, now, brief=prev_brief)
        route.params.refers_to = resolve_refs(message, route.params.refers_to, st.turns)
        if route.params.chit_chat and route.intents == ["direct"] and not route.params.recipient \
                and not route.params.refers_to:
            # normal conversation ("how are you?"): one quick chat reply, no Writer or Checker (2026-12-14).
            # The turn saves no brief, so the gift brief of the chat carries on after it.
            steps.add("route", "ok", f"{'+'.join(route.intents)} ({route.confidence:.2f})", t0)
            return self._chat_turn(message, CHAT_FALLBACK, route, now, st, profile, steps, small_talk=False)
        # the gift brief: what the chat agreed so far, read by the brief writer from the chat's meaning; code checks
        # its facts and fills this turn from it (who, where, when, kind of gift, budget, the product picked)
        try:
            update = brief_job.result()
        except Exception as exc:  # the saved brief is kept as it is
            logger.error("brief writer failed: {}", exc)
            update = None
        brief = settle_brief(prev_brief, update, message, st.turns, profile, now.date(), self.settings)
        route.params.delivery_date = fix_said_weekday(route.params.delivery_date, message, now.date())
        if brief is not None:
            brief.delivery_date = fix_said_weekday(brief.delivery_date, message, now.date())
            take_said_date(brief, route, message, self.settings)
            apply_brief(route, brief, prev_brief)
        keep_said_district(route, brief, message, st.turns)
        steps.add("route", "ok", f"{'+'.join(route.intents)} ({route.confidence:.2f}); brief: {_brief_summary(brief)}",
                  t0, data={"brief": brief.model_dump(mode="json", exclude_defaults=True) if brief else None,
                            "meaning": update.meaning if update else None})

        t0 = time.perf_counter()
        constraints = build_constraints(route, recall, profile, message)
        assumed = assumed_budget(message, constraints, st.turns, profile)
        if assumed is not None:  # asked for a budget, got none: use the usual one, and the answer says so
            constraints.budget_max_lkr = assumed
            if brief is not None:
                brief.budget_max_lkr = assumed  # agreed from now on in this chat
        steps.add("constraints", "ok", _constraints_summary(constraints)
                  + (f"; usual budget LKR {assumed:,.0f} assumed" if assumed is not None else ""), t0)
        state = AgentState(user_id=user_id, session_id=session_id, message=message, now=now, recall=recall,
                           profile=profile, route=route, constraints=constraints, assumed_budget_lkr=assumed,
                           brief=brief)

        # "how can I purchase?": Kapruka's ordering steps, written by code from Kapruka's pages (user test
        # 2026-12-14: the FAQ search found no page and answered "I couldn't confirm")
        how_to_buy = bool(update and update.asks_how_to_buy)
        purchase_only = how_to_buy and set(route.intents) <= {"faq", "direct", "preference_update"}
        question = None if purchase_only else brief_question(state, st.turns, self.settings)
        only_question = False
        if question is not None:
            # ask before showing products (who, what, budget), or "which one?" for several picked products
            route.clarify = question.text
            rest = [i for i in route.intents if i != "catalog_search"]
            if rest or route.params.refers_to:
                # a delivery or FAQ part, or picked products: those still run, and the writer answers them and
                # asks the question in the same reply
                route.intents = rest or ["direct"]
            else:
                only_question = True
        intents = set(route.intents)
        both_free = route.confidence < self.settings.router.min_confidence and intents == {"faq", "catalog_search"}
        if not only_question and not purchase_only:
            self._dispatch(state, intents, both_free, steps)

        cached = state.faq.cached_answer if state.faq and state.faq.cag_hit and route.intents == ["faq"] else None
        if purchase_only:
            products = _picked_products(brief, st.turns)
            text = purchase_answer(products, (brief.district if brief else None) or route.params.district)
            steps.add("purchase", "ok", f"Kapruka's ordering steps for {len(products)} product(s) (code, from "
                      "Kapruka's pages)", time.perf_counter())
            outcome = ReflectOutcome(draft=Draft(answer=text), passed=True, iterations=0)
        elif only_question:
            # no LLM, no Reflect: fixed text with no product, price or promise in it
            steps.add("clarify", "ok", "asked before searching: " + question.text[:80], time.perf_counter())
            outcome = ReflectOutcome(draft=Draft(answer=question.text, asked_question=True), passed=True,
                                     iterations=0)
        elif cached and not both_free:
            # a CAG hit returns the cached answer immediately, no LLM. It passed Reflect when it was
            # saved, and the cache only holds answers with no personal data, products, prices or stock.
            steps.add("cache_hit", "ok", "answer from the FAQ cache (no LLM call)", time.perf_counter())
            outcome = ReflectOutcome(draft=Draft(answer=cached), passed=True, iterations=0)
        else:
            outcome = self._draft_and_reflect(state, steps)
            if question is not None:
                steps.add("clarify", "ok", "the answer also asks: " + question.text[:80], time.perf_counter())
        draft = outcome.draft

        if (state.faq is not None and route.intents == ["faq"] and outcome.passed and not both_free and not cached
                and not _about_a_gift(brief)):
            try:
                self.faq.save_to_cag(state, draft, state.faq)
            except Exception as exc:
                logger.error("CAG save failed: {}", exc)

        shown = shown_products(draft, state)
        wants_buy = how_to_buy or (brief is not None and brief.wants == "buy")
        if shown and wants_buy and not purchase_only:  # the customer wants a product shown here: how to buy it
            district = (brief.district if brief else None) or route.params.district
            draft = draft.model_copy(update={"answer": draft.answer.rstrip() + "\n\n" + purchase_steps(district)})
        recipients = resolve_recipients(route, recall, profile, message) if route.params.recipient else recall.recipients
        t0 = time.perf_counter()
        try:
            st.add_turn(Turn(user=message, assistant=draft.answer, recipients=recipients, shown_products=shown, at=now,
                             clarify_for=question.recipient if question is not None and not question.which else None,
                             asked_which=question is not None and question.which, brief=brief))
            steps.add("save_memory", "ok", "turn saved", t0)
        except Exception as exc:
            logger.error("save_memory failed: {}", exc)
            steps.add("save_memory", "error", "could not save the turn", t0)

        metrics = self._metrics(state, outcome, reflected=not cached and not only_question and not purchase_only)
        if question is not None:
            metrics["clarify_asked"] = 1.0
        events = list(steps.events)  # the answer's events; Distill reports later through on_event only
        if self.settings.orchestrator.distill_in_background:
            self._pending[session_id] = tracing.submit_in_context(self._bg, self._distill, user_id, message, draft.answer, shown,
                                                        list(route.intents), recipients, steps)
        else:
            self._distill(user_id, message, draft.answer, shown, list(route.intents), recipients, steps)
        return TurnResult(answer=draft.answer, products=shown, product_cards=product_cards(draft, state),
                          faq=_with_purchase_sources(faq_view(state), purchase_only or bool(shown and wants_buy)),
                          used_facts=list(recall.used_facts), route=route,
                          constraints=constraints, events=events, metrics=metrics)

    def _chat_turn(self, message: str, fixed: str, route: RouteDecision, now: datetime, st: ShortTermMemory,
                   profile: UserProfile | None, steps: _Steps, *, small_talk: bool) -> TurnResult:
        """Normal conversation: one chat LLM call, no Writer and no Checker (the reply names no product, price or
        saved fact, and a code guard blocks one that does). `fixed` is sent if the call fails or is blocked."""
        t0 = time.perf_counter()
        try:
            reply = self.chat.run(message, st.turns, profile)
        except Exception as exc:  # the chat agent catches LLM errors; this is for anything else
            logger.error("chat reply failed: {}", exc)
            reply = None
        if reply:
            steps.add("chat", "ok", "chat reply (1 LLM call, no search)", t0)
        else:
            steps.add("chat", "error", "chat call failed or was blocked: fixed reply sent", t0)
        answer = reply or fixed
        t0 = time.perf_counter()
        try:
            st.add_turn(Turn(user=message, assistant=answer, recipients=[], shown_products=[], at=now))
            steps.add("save_memory", "ok", "turn saved", t0)
        except Exception as exc:
            logger.error("save_memory failed: {}", exc)
            steps.add("save_memory", "error", "could not save the turn", t0)
        steps.add("distill", "skipped", "normal conversation: nothing to remember", time.perf_counter())
        metrics = {"router_confidence": route.confidence, "chat_reply": 1.0 if reply else 0.0}
        if small_talk:
            metrics["small_talk"] = 1.0
        return TurnResult(answer=answer, route=route, constraints=TurnConstraints(), events=list(steps.events),
                          metrics=metrics)

    def _draft_and_reflect(self, state: AgentState, steps: _Steps) -> ReflectOutcome:
        draft = self._call(steps, "synthesise", lambda: self.synthesiser.run(state),
                           lambda e: self.synthesiser.enforce_rules(self.synthesiser.fallback(state), state),
                           lambda d: f"{len(d.product_ids)} product(s)")
        t0 = time.perf_counter()
        try:
            return self.reflector.run(state, draft, emit=steps.add, research=self._research)
        except Exception as exc:  # an unchecked draft never reaches the user: an honest answer with no products
            logger.error("reflect failed: {}", exc)
            steps.add("reflect", "error", "the answer check failed: safe answer sent", t0)
            return ReflectOutcome(draft=safe_fallback(state, [], [], 0), passed=False, iterations=0)

    @tracing.observe(name="dispatch")
    def _dispatch(self, state: AgentState, intents: set[str], both_free: bool, steps: _Steps) -> None:
        want_catalog = "catalog_search" in intents
        want_faq = "faq" in intents
        want_logistics = "logistics_check" in intents
        refs = state.route.params.refers_to if state.route else []
        want_refs = bool(refs) and not want_catalog  # a question about a shown product: load it, no search
        if not (want_catalog or want_faq or want_logistics or want_refs) or intents & {"direct", "preference_update"}:
            state.direct = self._call(steps, "direct", lambda: self.direct.run(state),
                                      lambda e: None, lambda r: "memory note ready")
        jobs: dict[str, Future] = {}
        t0 = time.perf_counter()
        if want_catalog:
            jobs["catalog"] = tracing.submit_in_context(self._pool, self.catalog.run, state)
        elif want_refs:
            jobs["catalog"] = tracing.submit_in_context(self._pool, self.catalog.load_shown, refs, state)
        if want_faq:
            allow = not both_free
            jobs["faq"] = tracing.submit_in_context(self._pool, self.faq.run, state, allow_cag=allow, allow_web=allow)
        if want_logistics:
            jobs["logistics"] = tracing.submit_in_context(self._pool, self.logistics.run, state)
        for name in ("catalog", "faq", "logistics"):
            if name not in jobs:
                continue
            try:
                out = jobs[name].result()
                status = "error" if getattr(out, "error", None) else "ok"
                summary = _result_summary(name, out)
            except Exception as exc:
                logger.error("{} agent failed: {}", name, exc)
                out = {"catalog": CatalogResult, "faq": FaqResult, "logistics": LogisticsResult}[name](
                    error=f"{name} is unavailable right now")
                status, summary = "error", f"{name} unavailable"
            setattr(state, name, out)
            steps.add(name, status, summary, t0, data=_result_data(name, out))
        # delivery per product when the user asked about delivery or gave a date
        params = state.route.params if state.route else None
        # (a known district too: the writer must not repeat an earlier turn's date it cannot show, live 2026-12-14)
        if state.catalog and state.catalog.hits and (want_logistics or (params and (params.delivery_date
                                                                                     or params.district))):
            t0 = time.perf_counter()
            try:
                per = self.logistics.check_products(state, state.catalog.hits)  # every hit: Reflect may use any
                state.logistics = (state.logistics or LogisticsResult()).model_copy(update={"per_product": per})
                if not want_logistics:  # the general check already sent its own event
                    ok = sum(1 for d in per.values() if d.feasible)
                    steps.add("logistics", "ok", f"{ok}/{len(per)} product(s) can arrive in time", t0)
            except Exception as exc:
                logger.error("per-product delivery check failed: {}", exc)
                steps.add("logistics", "error", "delivery check unavailable", t0)

    def _research(self, state: AgentState, removed: set[str]) -> list[CatalogHit]:
        """Reflect's re-search hook: same constraints, a larger k, minus the removed products.

        New products get their own delivery check (all of them) when this turn checks delivery per product.
        """
        tool = getattr(self.catalog, "tool", None)
        if tool is None:
            return []
        params = state.route.params if state.route else None
        text = (params.search_text if params else "") or state.message
        hits = [h for h in tool.search(text, state.constraints, top_k=self.settings.reflection.research_top_k)
                if h.id not in removed]
        wants_delivery = state.route is not None and (
            "logistics_check" in state.route.intents or (params is not None and params.delivery_date))
        have = {h.id for h in (state.catalog.hits if state.catalog else [])}
        new = [h for h in hits if h.id not in have]
        if new and wants_delivery:
            per = self.logistics.check_products(state, new)
            old = state.logistics or LogisticsResult()
            state.logistics = old.model_copy(update={"per_product": {**old.per_product, **per}})
        return hits

    @staticmethod
    def _metrics(state: AgentState, outcome: ReflectOutcome, reflected: bool = True) -> dict[str, float]:
        """This turn's scores: the ones sent here go to LangFuse; Reflect already sent its own (same values)."""
        sent: dict[str, float] = {"router_confidence": state.route.confidence if state.route else 0.0}
        if state.faq is not None:
            sent |= {"cag_hit": float(state.faq.cag_hit), "faq_crag_triggered": float(state.faq.crag_triggered),
                     "tavily_called": float(state.faq.tavily_called)}
        if state.catalog is not None:
            sent["catalog_crag_triggered"] = float(state.catalog.crag_triggered)
        for name, value in sent.items():
            tracing.score_trace(name, value)
        metrics = dict(sent)
        if state.catalog is not None and state.catalog.hits_before_crag is not None:
            metrics |= {"catalog_hits_before_crag": float(state.catalog.hits_before_crag),
                        "catalog_hits_after_crag": float(len(state.catalog.hits))}
        if not reflected:  # a cache hit: no Reflect ran this turn, so there is nothing to count
            return metrics
        metrics |= {"reflection_pass": float(outcome.passed), "reflection_iterations": float(outcome.iterations),
                    "violations_caught_by_critic": float(outcome.by_critic),
                    "violations_caught_by_safety_check": float(outcome.by_safety_check),
                    "violations_missed_by_critic": float(outcome.missed_by_critic),
                    "critic_errors": float(outcome.critic_errors)}
        if outcome.preference_score is not None:
            metrics["preference_score"] = outcome.preference_score
        return metrics


def _picked_products(brief, turns: list[Turn]) -> list:
    """The products the customer picked (the brief's chosen ids), else the ones in the last answer that showed any."""
    shown = {p.id: p for t in turns for p in t.shown_products}
    picked = [shown[i] for i in (brief.chosen_ids if brief else []) if i in shown]
    if picked:
        return picked
    for t in reversed(turns):
        if t.shown_products:
            return list(t.shown_products)
    return []


def _with_purchase_sources(view: FaqView | None, used: bool) -> FaqView | None:
    """The answer gave Kapruka's ordering steps: show the pages they come from."""
    if not used:
        return view
    view = view or FaqView()
    return view.model_copy(update={"sources": list(dict.fromkeys([*view.sources, *HOW_TO_BUY_SOURCES]))})


def _about_a_gift(brief: GiftBrief | None) -> bool:
    """The chat is about a gift (who, where, what, which product): a FAQ answer written in it may use those details,
    so it is not saved to the shared answer cache (2026-12-15: "... high-value items like watches" was cached and
    served to the next customer)."""
    return brief is not None and bool(brief.recipient or brief.district or brief.gift_kind or brief.families
                                      or brief.likes or brief.chosen_ids)


def _brief_summary(b) -> str:
    """The gift brief in one line for the Thinking panel."""
    if b is None:
        return "none"
    parts = [b.recipient, b.gift_kind, b.district,
             b.delivery_date.isoformat() if b.delivery_date else None,
             f"max LKR {b.budget_max_lkr:,.0f}" if b.budget_max_lkr is not None else None,
             f"{len(b.chosen_ids)} picked" if b.chosen_ids else None, b.wants]
    return ", ".join(p for p in parts if p) or "empty"


def _constraints_summary(c) -> str:
    parts = []
    if c.families:
        parts.append(", ".join(c.families))
    if c.exclude_allergens:
        parts.append("no " + ", ".join(c.exclude_allergens))
    if c.household_exclude_allergens:
        parts.append("household: no " + ", ".join(c.household_exclude_allergens))
    if c.dietary:
        parts.append(", ".join(c.dietary))
    if c.budget_min_lkr is not None and c.budget_max_lkr is not None:
        parts.append(f"LKR {c.budget_min_lkr:,.0f} to {c.budget_max_lkr:,.0f}")
    elif c.budget_max_lkr is not None:
        parts.append(f"max LKR {c.budget_max_lkr:,.0f}")
    elif c.budget_min_lkr is not None:
        parts.append(f"min LKR {c.budget_min_lkr:,.0f}")
    if c.exclude_toxic_to_pets:
        parts.append("pet-safe for " + ", ".join(c.exclude_toxic_to_pets))
    if c.exclude_ids:
        parts.append(f"{len(c.exclude_ids)} shown product(s) skipped")
    return "; ".join(parts) or "no extra filters"


def _result_data(name: str, out) -> dict | None:
    """The UI's extra flags for one specialist event: CRAG retries, cache hits and live web searches."""
    if name == "catalog":
        return {"crag_triggered": out.crag_triggered, "relaxations": list(out.relaxations)}
    if name == "faq":
        return {"cag_hit": out.cag_hit, "crag_triggered": out.crag_triggered, "tavily_called": out.tavily_called}
    return None


def _result_summary(name: str, out) -> str:
    if name == "catalog" and out.from_chat:
        return f"{len(out.hits)} product(s) from this chat (no search)" if out.hits else (out.error or "no products")
    if name == "catalog":
        extra = f", relaxed: {', '.join(out.relaxations)}" if out.relaxations else ""
        return f"{len(out.hits)} product(s){' (weak)' if out.weak else ''}{extra}"
    if name == "faq":
        if out.cag_hit:
            return "answer from cache"
        return f"{len(out.chunks)} FAQ chunk(s), {len(out.web)} web result(s)" + (" (may be incomplete)" if out.incomplete else "")
    if out.general is None:
        return out.error or "no delivery check"
    return out.general.reason
