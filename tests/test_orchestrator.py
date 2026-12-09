"""Orchestrator: one turn end to end with fakes for every component (design §5.9)."""
from __future__ import annotations

import threading
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from concierge.agents.reflection import reflect
from concierge.agents.types import CatalogResult, DeliveryResult, DirectResult, Draft, FaqResult, LogisticsResult
from concierge.memory.long_term import CatalogHit
from concierge.memory.recall import RecallResult
from concierge.memory.semantic import UserProfile
from concierge.memory.short_term import ShortTermMemory
from concierge.orchestrator import Orchestrator
from concierge.state import RouteDecision

NOW = datetime(2026, 12, 9, 9, tzinfo=ZoneInfo("Asia/Colombo"))
PROFILE = UserProfile.model_validate({"recipients": {"wife": {"relation": "wife"}}})


class Store:
    def __init__(self):
        self.profile = PROFILE

    def get(self, user_id):
        return self.profile


class FakeRecall:
    def run(self, user_id, message, st, topic_first=True):
        return RecallResult(recipients=["wife"], recalled_st=st.turns)


class FakeRouter:
    def __init__(self, decision):
        self.decision = decision

    def run(self, message, recall, profile, turns, now):
        return RouteDecision.model_validate(self.decision)


class FakeCatalog:
    def __init__(self, raise_=False):
        self.calls, self.raise_ = [], raise_

    def run(self, state):
        self.calls.append(state.constraints)
        if self.raise_:
            raise RuntimeError("qdrant down")
        return CatalogResult(hits=[CatalogHit(id="c1", score=0.9, ingredients_verified=True,
                                              payload={"name": "Choco Cake", "price_lkr": 4500, "url": "https://www.kapruka.com/c1"})])


class FakeLogistics:
    def __init__(self):
        self.calls, self.product_calls = 0, 0

    def run(self, state):
        self.calls += 1
        return LogisticsResult(general=DeliveryResult(district="Kandy", feasible=True, earliest_date=None, reason="ok"))

    def check_products(self, state, hits):
        self.product_calls += 1
        return {}


class FakeFaq:
    def __init__(self):
        self.calls, self.saved = [], 0

    def run(self, state, *, allow_cag=True, allow_web=True):
        self.calls.append((allow_cag, allow_web))
        return FaqResult(chunks=[], sources=["https://www.kapruka.com/shop/faq"])

    def save_to_cag(self, state, draft, result):
        self.saved += 1
        return True


class FakeDirect:
    def run(self, state):
        return DirectResult(note="hi")


class FakeSynth:
    def run(self, state):
        ids = [h.id for h in state.catalog.hits] if state.catalog else []
        return Draft(answer="Here you go.", product_ids=ids)

    def fallback(self, state):
        return Draft(answer="fallback")

    def enforce_rules(self, draft, state):
        return draft


class FakeDistiller:
    def __init__(self, delay=0.0):
        self.delay, self.runs, self.returned_first = delay, 0, []
        self.orch_returned = threading.Event()

    def run(self, user_id, message, answer, shown, intents, matched):
        self.returned_first.append(self.orch_returned.is_set())
        time.sleep(self.delay)
        self.runs += 1
        return []


def make(tmp_path, decision, *, catalog=None, distiller=None, max_workers=3):
    parts = dict(store=Store(), recall=FakeRecall(), router=FakeRouter(decision), catalog=catalog or FakeCatalog(),
                 logistics=FakeLogistics(), faq=FakeFaq(), direct=FakeDirect(), synthesiser=FakeSynth(),
                 distiller=distiller or FakeDistiller(),
                 st_factory=lambda sid: ShortTermMemory(sid, sessions_dir=tmp_path))
    return Orchestrator(**parts), parts


CAT_LOG = {"intents": ["catalog_search", "logistics_check"], "confidence": 0.9,
           "params": {"recipient": "wife", "search_text": "cake", "district": "Kandy",
                      "constraints": {"exclude_allergens": ["nuts"]}}}


def test_catalog_and_logistics_turn(tmp_path):
    orch, parts = make(tmp_path, CAT_LOG)
    seen = []
    r = orch.run_turn("u1", "s1", "a nut-free cake to Kandy", now=NOW, on_event=lambda e: seen.append(e.step))
    orch.wait_for_background()
    steps = [e.step for e in r.events]
    assert steps == ["recall", "route", "constraints", "catalog", "logistics", "synthesise", "reflect", "save_memory"]
    assert seen[: len(steps)] == steps and "distill" in seen
    assert r.answer == "Here you go." and [p.id for p in r.products] == ["c1"]
    assert parts["logistics"].calls == 1 and parts["logistics"].product_calls == 1
    assert ShortTermMemory("s1", sessions_dir=tmp_path).turns[-1].shown_products[0].id == "c1"
    orch.close()


def test_allergy_in_message_reaches_catalog(tmp_path):
    orch, parts = make(tmp_path, CAT_LOG)
    r = orch.run_turn("u1", "s1", "a nut-free cake", now=NOW)
    assert parts["catalog"].calls[0].exclude_allergens == ["nuts"] and r.constraints.exclude_allergens == ["nuts"]
    orch.close()


def test_raising_catalog_still_answers(tmp_path):
    orch, _ = make(tmp_path, CAT_LOG, catalog=FakeCatalog(raise_=True))
    r = orch.run_turn("u1", "s1", "cake", now=NOW)
    ev = {e.step: e for e in r.events}
    assert r.answer and ev["catalog"].status == "error"
    orch.close()


def test_faq_turn_never_calls_catalog(tmp_path):
    orch, parts = make(tmp_path, {"intents": ["faq"], "confidence": 0.9})
    orch.run_turn("u1", "s1", "return policy?", now=NOW)
    assert parts["catalog"].calls == [] and parts["faq"].calls == [(True, True)] and parts["faq"].saved == 1
    orch.close()


def test_catalog_turn_never_calls_faq(tmp_path):
    orch, parts = make(tmp_path, {"intents": ["catalog_search"], "confidence": 0.9})
    orch.run_turn("u1", "s1", "cake", now=NOW)
    assert parts["faq"].calls == []
    orch.close()


def test_low_confidence_both_searches_no_web_no_cag(tmp_path):
    orch, parts = make(tmp_path, {"intents": ["faq", "catalog_search"], "confidence": 0.3})
    orch.run_turn("u1", "s1", "cakes delivery?", now=NOW)
    assert parts["faq"].calls == [(False, False)] and parts["catalog"].calls and parts["faq"].saved == 0
    orch.close()


def test_preference_update_runs_no_specialist(tmp_path):
    orch, parts = make(tmp_path, {"intents": ["preference_update"], "confidence": 0.9})
    r = orch.run_turn("u1", "s1", "my mother moved to Galle", now=NOW)
    assert parts["catalog"].calls == [] and parts["faq"].calls == [] and parts["logistics"].calls == 0
    assert "direct" in [e.step for e in r.events]
    orch.close()


def test_distill_runs_after_answer(tmp_path):
    d = FakeDistiller()
    orch, _ = make(tmp_path, CAT_LOG, distiller=d)
    gate = threading.Event()
    orig = d.run

    def gated(*a):
        gate.wait(5)
        return orig(*a)
    d.run = gated
    orch.run_turn("u1", "s1", "cake", now=NOW)
    d.orch_returned.set()
    gate.set()
    orch.wait_for_background()
    assert d.runs == 1 and d.returned_first == [True]
    orch.close()


def test_second_turn_waits_for_slow_distill(tmp_path):
    d = FakeDistiller(delay=0.5)
    orch, _ = make(tmp_path, CAT_LOG, distiller=d)
    orch.run_turn("u1", "s1", "she is allergic to sesame", now=NOW)
    orch.run_turn("u1", "s1", "find her a cake", now=NOW)
    assert d.runs >= 1  # the first Distill finished before the second turn's Recall
    orch.wait_for_background()
    orch.close()


def test_reflect_slot_passes():
    r = reflect(None, Draft(answer="x"))
    assert r.passed and r.violations == []


def test_delivery_date_without_logistics_intent_checks_products(tmp_path):
    decision = {"intents": ["catalog_search"], "confidence": 0.9, "params": {"delivery_date": "2026-12-13"}}
    orch, parts = make(tmp_path, decision)
    r = orch.run_turn("u1", "s1", "a cake for Sunday", now=NOW)
    assert parts["logistics"].product_calls == 1 and parts["logistics"].calls == 0
    assert [e.step for e in r.events][3:5] == ["catalog", "logistics"]
    orch.close()


import contextvars  # noqa: E402

TRACE_CTX = contextvars.ContextVar("trace_ctx", default="none")


def test_specialists_and_distill_run_inside_the_turn_context(tmp_path):
    """Final review I6: LangFuse keeps the current trace in contextvars; worker threads must see it."""
    seen = {}

    class CtxCatalog(FakeCatalog):
        def run(self, state):
            seen["catalog"] = TRACE_CTX.get()
            return super().run(state)

    class CtxDistiller(FakeDistiller):
        def run(self, *a):
            seen["distill"] = TRACE_CTX.get()
            return super().run(*a)

    orch, _ = make(tmp_path, CAT_LOG, catalog=CtxCatalog(), distiller=CtxDistiller())
    token = TRACE_CTX.set("turn-1")
    try:
        orch.run_turn("u1", "s1", "cake", now=NOW)
        orch.wait_for_background()
    finally:
        TRACE_CTX.reset(token)
    assert seen == {"catalog": "turn-1", "distill": "turn-1"}
    orch.close()


def test_span_names_match_the_functions():
    """Final review I6: the catalog weak check must not be traced as `faq_search`."""
    import ast
    from concierge.config import PROJECT_ROOT
    tree = ast.parse((PROJECT_ROOT / "src/concierge/memory/long_term.py").read_text(encoding="utf-8"))
    names = {}
    for fn in [n for n in tree.body if isinstance(n, ast.FunctionDef)]:
        for d in fn.decorator_list:
            if isinstance(d, ast.Call) and any(k.arg == "name" for k in d.keywords):
                names[fn.name] = next(k.value.value for k in d.keywords if k.arg == "name")
    assert names.get("search_faq") == "faq_search"
    assert names.get("top_text_cosine") != "faq_search"
