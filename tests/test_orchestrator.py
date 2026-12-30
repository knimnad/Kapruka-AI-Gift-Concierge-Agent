"""Orchestrator: one turn end to end with fakes for every component."""
from __future__ import annotations

import threading
import time
from datetime import date, datetime
from zoneinfo import ZoneInfo

import pytest

from concierge.agents.types import (CatalogResult, DeliveryResult, DirectResult, Draft, FaqResult, LogisticsResult,
                                    ReflectOutcome)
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

    def run(self, message, recall, profile, turns, now, brief=None):
        self.brief_in = brief
        return RouteDecision.model_validate(self.decision)


class FakeBriefWriter:
    """The brief update is the decision's "brief" (None when the test gives none)."""

    def __init__(self, router):
        self.router = router

    def run(self, message, turns, brief, profile, now):
        from concierge.state import BriefUpdate
        out = self.router.decision.get("brief")
        return BriefUpdate.model_validate(out) if out is not None else None


class FakeCatalog:
    def __init__(self, raise_=False):
        self.calls, self.raise_, self.loaded = [], raise_, []

    def load_shown(self, ids, state):
        self.loaded.append(list(ids))
        return CatalogResult(from_chat=True, hits=[CatalogHit(id=i, score=1.0, ingredients_verified=True, payload={
            "name": f"Product {i}", "price_lkr": 11200, "url": f"https://www.kapruka.com/{i}"}) for i in ids])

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


class FakeReflector:
    """Pass-through by default; `outcome` replaces the draft; `rounds` are (step, status) events to emit."""

    def __init__(self, outcome=None, rounds=(("reflect", "ok"),), research_removed=None):
        self.outcome, self.rounds, self.research_removed = outcome, rounds, research_removed
        self.calls, self.research_out = [], None

    def run(self, state, draft, emit=None, research=None):
        self.calls.append(draft)
        for step, status in self.rounds:
            emit(step, status, f"{step} {status}", time.perf_counter())
        if self.research_removed is not None:
            self.research_out = research(state, set(self.research_removed))
        return self.outcome or ReflectOutcome(draft=draft, passed=True, iterations=1)


class FakeChat:
    """The chat agent: one LLM reply for normal conversation; None = the call failed or the guard blocked it."""

    def __init__(self, reply="I'm doing well, thanks! Who are we finding a gift for today?"):
        self.reply, self.calls = reply, []

    def run(self, message, turns, profile):
        self.calls.append(message)
        return self.reply


def make(tmp_path, decision, *, catalog=None, distiller=None, max_workers=3, reflector=None, chat=None):
    parts = dict(store=Store(), recall=FakeRecall(), router=FakeRouter(decision), catalog=catalog or FakeCatalog(),
                 logistics=FakeLogistics(), faq=FakeFaq(), direct=FakeDirect(), synthesiser=FakeSynth(),
                 distiller=distiller or FakeDistiller(), reflector=reflector or FakeReflector(),
                 chat=chat or FakeChat(), st_factory=lambda sid: ShortTermMemory(sid, sessions_dir=tmp_path))
    parts["briefer"] = FakeBriefWriter(parts["router"])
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


def test_reflector_draft_is_the_answer(tmp_path):
    revised = Draft(answer="The Choco Cake has no nuts.", product_ids=["c1"])
    refl = FakeReflector(ReflectOutcome(draft=revised, passed=True, iterations=2))
    orch, parts = make(tmp_path, CAT_LOG, reflector=refl)
    r = orch.run_turn("u1", "s1", "a nut-free cake to Kandy", now=NOW)
    assert refl.calls[0].answer == "Here you go."
    assert r.answer == revised.answer and [p.id for p in r.products] == ["c1"]
    assert ShortTermMemory("s1", sessions_dir=tmp_path).turns[-1].assistant == revised.answer
    orch.close()


FAQ_ONLY = {"intents": ["faq"], "confidence": 0.95, "params": {"search_text": "cash on delivery"}}


class CachedFaq(FakeFaq):
    def run(self, state, *, allow_cag=True, allow_web=True):
        self.calls.append((allow_cag, allow_web))
        return FaqResult(cached_answer="You can return items within 7 days. Source: https://www.kapruka.com/shop/faq",
                         sources=["https://www.kapruka.com/shop/faq"], cag_hit=True)


class CountingSynth(FakeSynth):
    def __init__(self):
        self.calls = 0

    def run(self, state):
        self.calls += 1
        return super().run(state)


def test_a_cache_hit_on_a_faq_only_turn_answers_with_no_llm(tmp_path):
    # a CAG hit returns the cached answer immediately (no LLM): no Synthesise, no Reflect
    refl, synth = FakeReflector(), CountingSynth()
    orch, parts = make(tmp_path, FAQ_ONLY, reflector=refl)
    orch.faq, orch.synthesiser = CachedFaq(), synth
    r = orch.run_turn("u1", "s1", "what's your return policy?", now=NOW)
    assert r.answer.startswith("You can return items within 7 days")
    assert synth.calls == 0 and refl.calls == []
    steps = [e.step for e in r.events]
    assert "cache_hit" in steps and "synthesise" not in steps and "reflect" not in steps
    assert orch.faq.saved == 0  # it is in the cache already
    assert r.metrics["cag_hit"] == 1.0 and "reflection_pass" not in r.metrics  # no Reflect ran this turn
    orch.close()


def test_a_cache_hit_in_a_mixed_turn_still_goes_through_synthesise_and_reflect(tmp_path):
    refl, synth = FakeReflector(), CountingSynth()
    orch, _ = make(tmp_path, {"intents": ["catalog_search", "faq"], "confidence": 0.9}, reflector=refl)
    orch.faq, orch.synthesiser = CachedFaq(), synth
    orch.run_turn("u1", "s1", "a cake for my wife, and what's your return policy?", now=NOW)
    assert synth.calls == 1 and len(refl.calls) == 1
    orch.close()


def test_cag_not_saved_when_reflect_fails(tmp_path):
    failed = FakeReflector(ReflectOutcome(draft=Draft(answer="Sorry, please check the help pages.",
                                                      asked_question=True, from_fallback=True),
                                          passed=False, iterations=3), rounds=(("reflect", "error"),))
    orch, parts = make(tmp_path, FAQ_ONLY, reflector=failed)
    orch.run_turn("u1", "s1", "can I pay cash on delivery?", now=NOW)
    assert parts["faq"].saved == 0
    orch2, parts2 = make(tmp_path, FAQ_ONLY)
    orch2.run_turn("u1", "s2", "can I pay cash on delivery?", now=NOW)
    assert parts2["faq"].saved == 1
    orch.close()
    orch2.close()


def test_reflect_and_revise_events_in_order(tmp_path):
    refl = FakeReflector(rounds=(("reflect", "error"), ("revise", "ok"), ("reflect", "ok")))
    orch, _ = make(tmp_path, CAT_LOG, reflector=refl)
    r = orch.run_turn("u1", "s1", "a nut-free cake to Kandy", now=NOW)
    steps = [(e.step, e.status) for e in r.events]
    i = steps.index(("synthesise", "ok"))
    assert steps[i + 1: i + 4] == [("reflect", "error"), ("revise", "ok"), ("reflect", "ok")]
    assert steps[i + 4][0] == "save_memory"
    orch.close()


class Tool:
    def __init__(self):
        self.calls = []

    def search(self, text, c, top_k):
        self.calls.append((text, top_k))
        mk = lambda pid: CatalogHit(id=pid, score=0.5, ingredients_verified=True,
                                    payload={"name": pid, "price_lkr": 3000, "url": f"https://www.kapruka.com/{pid}"})
        return [mk("c1"), mk("c2")]


def test_research_hook_uses_catalog_tool(tmp_path):
    cat = FakeCatalog()
    cat.tool = Tool()
    refl = FakeReflector(research_removed=["c1"])
    orch, parts = make(tmp_path, CAT_LOG, catalog=cat, reflector=refl)
    orch.run_turn("u1", "s1", "a nut-free cake to Kandy", now=NOW)
    assert cat.tool.calls == [("cake", 15)]
    assert [h.id for h in refl.research_out] == ["c2"]
    assert parts["logistics"].product_calls == 2  # the dispatch check + the new products' delivery check
    orch.close()


def test_research_hook_without_tool_returns_nothing(tmp_path):
    refl = FakeReflector(research_removed=["c1"])
    orch, _ = make(tmp_path, CAT_LOG, reflector=refl)
    orch.run_turn("u1", "s1", "a nut-free cake to Kandy", now=NOW)
    assert refl.research_out == []
    orch.close()


def test_a_known_district_checks_the_products_delivery_without_a_logistics_intent(tmp_path):
    # live 2026-12-14: the writer repeated an earlier delivery date the checker could not see, twice
    decision = {"intents": ["catalog_search"], "confidence": 0.9, "params": {"district": "Anuradhapura",
                                                                             "search_text": "doll"}}
    orch, parts = make(tmp_path, decision)
    orch.run_turn("u1", "s1", "I want to gift her a doll, she is in Anuradhapura", now=NOW)
    assert parts["logistics"].product_calls == 1 and parts["logistics"].calls == 0
    orch.close()


def test_delivery_date_without_logistics_intent_checks_products(tmp_path):
    decision = {"intents": ["catalog_search"], "confidence": 0.9, "params": {"delivery_date": "2026-12-13"}}
    orch, parts = make(tmp_path, decision)
    r = orch.run_turn("u1", "s1", "a cake for Sunday", now=NOW)
    assert parts["logistics"].product_calls == 1 and parts["logistics"].calls == 0
    assert [e.step for e in r.events][3:5] == ["catalog", "logistics"]
    orch.close()


def test_a_wrong_weekday_from_the_llms_is_fixed_before_the_delivery_check(tmp_path):
    # notebook 04, 2026-12-30: "this Sunday" came back from the LLMs as a Friday
    friday = "2026-12-11"  # NOW is Wednesday 2026-12-09, so this Sunday is 2026-12-13
    orch, parts = make(tmp_path, {"intents": ["catalog_search"], "confidence": 0.9, "params": {
        "delivery_date": friday, "search_text": "cake"}, "brief": {"recipient": "wife", "delivery_date": friday,
                                                                    "gift_kind": "cake"}})
    r = orch.run_turn("u1", "wd1", "a cake for my wife this Sunday", now=NOW)
    orch.wait_for_background()
    assert r.route.params.delivery_date == date(2026, 12, 13)
    assert ShortTermMemory("wd1", sessions_dir=tmp_path).turns[-1].brief.delivery_date == date(2026, 12, 13)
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


# ---------- regression tests ----------

class RecordingLogistics(FakeLogistics):
    def __init__(self):
        super().__init__()
        self.checked: list[list[str]] = []

    def check_products(self, state, hits):
        self.checked.append([h.id for h in hits])
        return {}


def _hits(*ids):
    return [CatalogHit(id=i, score=0.5, ingredients_verified=True,
                       payload={"name": i, "price_lkr": 3000, "url": f"https://www.kapruka.com/{i}"}) for i in ids]


class ManyCatalog(FakeCatalog):
    def run(self, state):
        self.calls.append(state.constraints)
        return CatalogResult(hits=_hits(*[f"c{i}" for i in range(1, 13)]))


class ManyTool(Tool):
    def search(self, text, c, top_k):
        self.calls.append((text, top_k))
        return _hits(*[f"c{i}" for i in range(1, 13)], *[f"n{i}" for i in range(1, 11)])


def test_every_hit_gets_a_delivery_check(tmp_path):
    cat = ManyCatalog()
    cat.tool = ManyTool()
    refl = FakeReflector(research_removed=["c1"])
    orch, parts = make(tmp_path, CAT_LOG, catalog=cat, reflector=refl)
    parts["logistics"] = orch.logistics = RecordingLogistics()
    orch.run_turn("u1", "s1", "a nut-free cake to Kandy", now=NOW)
    first, second = orch.logistics.checked
    assert first == [f"c{i}" for i in range(1, 13)]  # all 12 dispatch hits, not only the first 8
    assert second == [f"n{i}" for i in range(1, 11)]  # only the new re-search products, all of them
    orch.close()


class CrashingReflector:
    def run(self, state, draft, emit=None, research=None):
        raise RuntimeError("reflect bug")


def test_reflect_crash_gives_a_safe_answer(tmp_path):
    from concierge.agents.reflection import FALLBACK_QUESTION
    orch, _ = make(tmp_path, CAT_LOG, reflector=CrashingReflector())
    r = orch.run_turn("u1", "s1", "a nut-free cake to Kandy", now=NOW)
    assert r.products == [] and FALLBACK_QUESTION in r.answer and "Here you go." not in r.answer
    assert ("reflect", "error") in [(e.step, e.status) for e in r.events]
    orch.close()


# ---------- Phase 5: per-turn metrics and trace tags ----------

def test_turn_result_carries_the_turn_metrics(tmp_path):
    orch, parts = make(tmp_path, CAT_LOG)
    r = orch.run_turn("u1", "s1", "a nut-free cake to Kandy", now=NOW)
    assert r.metrics["router_confidence"] == 0.9
    assert r.metrics["reflection_pass"] == 1.0 and r.metrics["reflection_iterations"] == 1.0
    assert r.metrics["catalog_crag_triggered"] == 0.0 and "cag_hit" not in r.metrics
    orch.close()


def test_run_turn_passes_tags_to_the_trace(tmp_path, monkeypatch):
    import contextlib
    from concierge import tracing
    seen = {}

    @contextlib.contextmanager
    def fake_trace(**kw):
        seen.update(kw)
        yield

    monkeypatch.setattr(tracing, "trace_turn", fake_trace)
    orch, parts = make(tmp_path, CAT_LOG)
    orch.run_turn("u1", "s1", "a cake", now=NOW, tags=["eval"])
    assert seen["tags"] == ["eval"]
    orch.close()


# ---------- Phase 6: output for the UI ----------

class RecallWithFacts(FakeRecall):
    def run(self, user_id, message, st, topic_first=True):
        from concierge.memory.recall import UsedFact
        return RecallResult(recipients=["wife"], recalled_st=st.turns,
                            used_facts=[UsedFact(recipient="wife", field="allergies", value="nuts", how="exact")])


def test_turn_result_carries_cards_faq_and_used_facts(tmp_path):
    orch, parts = make(tmp_path, CAT_LOG)
    orch.recall = RecallWithFacts()
    r = orch.run_turn("u1", "s1", "a nut-free cake to Kandy", now=NOW)
    assert [c.id for c in r.product_cards] == [p.id for p in r.products] == ["c1"]
    assert r.product_cards[0].price_lkr == 4500 and r.faq is None
    assert [(f.field, f.value) for f in r.used_facts] == [("allergies", "nuts")]
    orch.close()


class CragCatalog(FakeCatalog):
    def run(self, state):
        out = super().run(state)
        return out.model_copy(update={"crag_triggered": True, "relaxations": ["budget +20%"]})


def test_catalog_event_reports_crag_in_its_data(tmp_path):
    orch, _ = make(tmp_path, CAT_LOG, catalog=CragCatalog())
    r = orch.run_turn("u1", "s1", "cake", now=NOW)
    ev = {e.step: e for e in r.events}["catalog"]
    assert ev.data["crag_triggered"] is True and ev.data["relaxations"] == ["budget +20%"]
    orch.close()


class ChangingDistiller(FakeDistiller):
    def run(self, user_id, message, answer, shown, intents, matched):
        from concierge.memory.distill import Change
        super().run(user_id, message, answer, shown, intents, matched)
        return [Change(recipient="wife", field="likes", action="new", new="orchids"),
                Change(recipient="wife", field="likes", action="duplicate", new="dark chocolate"),
                Change(recipient="wife", field="district", action="update", old="Colombo", new="Kandy")]


def test_distill_sends_one_memory_saved_event_per_real_change_before_distill(tmp_path):
    orch, _ = make(tmp_path, CAT_LOG, distiller=ChangingDistiller())
    seen = []
    orch.run_turn("u1", "s1", "she loves orchids and moved to Kandy", now=NOW, on_event=seen.append)
    orch.wait_for_background()
    tail = [e for e in seen if e.step in ("memory_saved", "distill")]
    assert [e.step for e in tail] == ["memory_saved", "memory_saved", "distill"]
    assert tail[0].summary == "wife: likes new → orchids"
    assert tail[2].summary == "2 memory change(s) saved"  # the duplicate is not counted as saved
    assert tail[1].data == {"recipient": "wife", "field": "district", "action": "update", "old": "Colombo",
                            "new": "Kandy"}
    orch.close()


# ---------- small-talk fast path (2026-12-10) ----------

class NoRouter:
    def run(self, *a, **kw):
        raise AssertionError("the router must not run for small talk")


def test_small_talk_gets_one_chat_reply_with_no_router(tmp_path):
    # 2026-12-14: a greeting gets a natural reply from one quick LLM call (was fixed text)
    orch, parts = make(tmp_path, CAT_LOG, chat=FakeChat("Good evening! How can I help with a gift today?"))
    orch.router = NoRouter()
    seen = []
    r = orch.run_turn("u1", "s1", "hi good evening", now=NOW, on_event=seen.append)
    assert r.answer == "Good evening! How can I help with a gift today?"
    assert r.route.intents == ["direct"] and r.products == [] and r.used_facts == []
    assert [e.step for e in seen] == ["route", "chat", "save_memory", "distill"]
    assert seen[0].summary == "small talk (no router)" and seen[1].status == "ok" and seen[3].status == "skipped"
    assert parts["chat"].calls == ["hi good evening"]
    assert parts["reflector"].calls == [] and parts["distiller"].runs == 0
    assert ShortTermMemory("s1", sessions_dir=tmp_path).turns[-1].assistant == r.answer
    assert r.metrics["small_talk"] == 1.0 and r.metrics["chat_reply"] == 1.0
    orch.close()


def test_small_talk_falls_back_to_fixed_text_when_the_chat_call_fails(tmp_path):
    orch, parts = make(tmp_path, CAT_LOG, chat=FakeChat(reply=None))
    orch.router = NoRouter()
    seen = []
    r = orch.run_turn("u1", "s1", "Thanks, bye!", now=NOW, on_event=seen.append)
    assert r.answer.startswith("Goodbye") and seen[1].step == "chat" and seen[1].status == "error"
    assert r.metrics["chat_reply"] == 0.0
    orch.close()


CHIT_CHAT = {"intents": ["direct"], "confidence": 0.95, "params": {"chit_chat": True}}


class SynthRuns(FakeSynth):
    def __init__(self):
        self.runs = 0

    def run(self, state):
        self.runs += 1
        return super().run(state)


def test_routed_chit_chat_gets_one_chat_reply_and_no_writer_or_checker(tmp_path):
    orch, parts = make(tmp_path, CHIT_CHAT)
    orch.synthesiser = synth = SynthRuns()
    seen = []
    r = orch.run_turn("u1", "s1", "how are you? do you actually exist?", now=NOW, on_event=seen.append)
    assert r.answer == "I'm doing well, thanks! Who are we finding a gift for today?"
    assert [e.step for e in seen] == ["recall", "route", "chat", "save_memory", "distill"]
    assert seen[-1].status == "skipped" and r.used_facts == [] and r.products == []
    assert synth.runs == 0 and parts["reflector"].calls == [] and parts["distiller"].runs == 0
    assert parts["chat"].calls == ["how are you? do you actually exist?"]
    orch.close()


def test_routed_chit_chat_uses_fixed_text_when_the_chat_call_fails(tmp_path):
    orch, parts = make(tmp_path, CHIT_CHAT, chat=FakeChat(reply=None))
    r = orch.run_turn("u1", "s1", "are you a real person?", now=NOW)
    assert r.answer.startswith("Hello! I'm your gift concierge") and parts["reflector"].calls == []
    orch.close()


def test_chit_chat_flag_with_a_recipient_or_another_intent_takes_the_full_path(tmp_path):
    for decision in ({"intents": ["direct"], "confidence": 0.9, "params": {"chit_chat": True, "recipient": "wife"}},
                     {"intents": ["direct", "faq"], "confidence": 0.9, "params": {"chit_chat": True}}):
        orch, parts = make(tmp_path, decision)
        orch.run_turn("u1", "s1", "how is my wife's gift going, and can I pay by card?", now=NOW)
        orch.wait_for_background()
        assert parts["chat"].calls == [] and parts["reflector"].calls, decision
        orch.close()


def test_small_talk_inside_a_real_request_still_routes(tmp_path):
    orch, parts = make(tmp_path, CAT_LOG)
    r = orch.run_turn("u1", "s1", "hi, a nut-free cake to Kandy", now=NOW)
    orch.wait_for_background()
    assert [p.id for p in r.products] == ["c1"] and parts["reflector"].calls
    orch.close()


def _earlier_turn(tmp_path, sid, ids):
    from concierge.memory.short_term import ShownProduct, Turn
    st = ShortTermMemory(sid, sessions_dir=tmp_path)
    st.add_turn(Turn(user="a gift for my son", assistant="Here are two ideas.", recipients=["son"], at=NOW,
                     shown_products=[ShownProduct(id=i, name=f"Product {i}", price_lkr=11200) for i in ids]))


def test_a_follow_up_about_a_shown_product_loads_it_by_id_and_checks_its_delivery(tmp_path):
    _earlier_turn(tmp_path, "f1", ["p1", "p2"])
    orch, parts = make(tmp_path, {"intents": ["logistics_check"], "confidence": 0.9, "params": {
        "recipient": "son", "district": "Kandy", "refers_to": ["p2"]}})
    r = orch.run_turn("u1", "f1", "Can the second one reach Kandy by Friday?", now=NOW)
    orch.wait_for_background()
    assert parts["catalog"].loaded == [["p2"]] and parts["catalog"].calls == []  # no search
    assert parts["logistics"].product_calls == 1  # the per-product delivery check ran on it
    assert [p.id for p in r.products] == ["p2"]
    assert "from this chat" in next(e.summary for e in r.events if e.step == "catalog")


def test_an_id_never_shown_in_this_session_is_ignored(tmp_path):
    _earlier_turn(tmp_path, "f2", ["p1"])
    orch, parts = make(tmp_path, {"intents": ["direct"], "confidence": 0.9, "params": {"refers_to": ["ghost"]}})
    orch.run_turn("u1", "f2", "tell me about the blue gift box", now=NOW)
    orch.wait_for_background()
    assert parts["catalog"].loaded == []


def test_a_follow_up_that_asks_for_new_products_searches_and_does_not_load(tmp_path):
    _earlier_turn(tmp_path, "f3", ["p1"])
    orch, parts = make(tmp_path, {"intents": ["catalog_search"], "confidence": 0.9, "params": {
        "search_text": "graduation gift box", "refers_to": ["p1"]}})
    orch.run_turn("u1", "f3", "something like the first one but cheaper", now=NOW)
    orch.wait_for_background()
    assert parts["catalog"].loaded == [] and len(parts["catalog"].calls) == 1


def test_buying_the_product_just_shown_loads_it_with_no_new_search(tmp_path):
    # live 2026-12-14: "this is fine I need to purchase it..." came back as a new search. The router's gift brief
    # says, from the meaning, that the customer wants to buy the doll just shown.
    _earlier_turn(tmp_path, "f4", ["p1"])
    orch, parts = make(tmp_path, {"intents": ["logistics_check", "catalog_search"], "confidence": 0.9, "params": {
        "district": "Kandy", "delivery_date": "2026-12-19", "search_text": "doll"},
        "brief": {"recipient": "son", "district": "Kandy", "chosen_ids": ["p1"], "wants": "buy"}})
    r = orch.run_turn("u1", "f4", "this is fine I need to purchase it and deliver before 20th december", now=NOW)
    orch.wait_for_background()
    assert parts["catalog"].loaded == [["p1"]] and parts["catalog"].calls == []  # no new search
    assert parts["logistics"].product_calls == 1 and [p.id for p in r.products] == ["p1"]


def test_the_brief_keeps_the_person_and_place_of_the_chat(tmp_path):
    # live 2026-12-14: "I want to gift her a doll" after "my cousin in Anuradhapura" became the saved wife.
    # The router read "her" right in its brief; its params still guessed the wife: the brief wins.
    from concierge.memory.short_term import Turn
    from concierge.state import GiftBrief
    ShortTermMemory("g1", sessions_dir=tmp_path).add_turn(Turn(
        user="a gift to my cousin, she is in anuradhapura", assistant="ok", at=NOW,
        brief=GiftBrief(recipient="cousin", recipient_gender="female", district="Anuradhapura")))
    orch, parts = make(tmp_path, {"intents": ["catalog_search"], "confidence": 0.9, "params": {
        "recipient": "wife", "search_text": "doll"}, "brief": {
        "recipient": "cousin", "recipient_gender": "female", "district": "Anuradhapura", "gift_kind": "doll",
        "budget_max_lkr": 4999}})
    r = orch.run_turn("u1", "g1", "I want to gift her a doll", now=NOW)
    orch.wait_for_background()
    assert parts["router"].brief_in.district == "Anuradhapura"  # the router read the chat's brief
    assert r.route.params.recipient == "cousin" and r.route.params.district == "Anuradhapura"
    saved = ShortTermMemory("g1", sessions_dir=tmp_path).turns[-1].brief
    assert saved is not None and saved.gift_kind == "doll"
    orch.close()


VAGUE = {"intents": ["catalog_search"], "confidence": 0.9, "params": {"recipient": "son", "search_text": "gift for son"},
         "brief": {"recipient": "son", "recipient_gender": "male"}}


def test_a_vague_gift_request_gets_one_question_and_no_search(tmp_path):
    orch, parts = make(tmp_path, VAGUE)
    r = orch.run_turn("u1", "c1", "I want to buy a gift for my son, he is an undergraduate", now=NOW)
    orch.wait_for_background()
    assert "budget" in r.answer.lower() and "what is he into" in r.answer.lower() and r.products == []
    steps = [e.step for e in r.events]
    assert "clarify" in steps and "catalog" not in steps and "synthesise" not in steps and "reflect" not in steps
    assert parts["catalog"].calls == [] and parts["reflector"].calls == []
    assert ShortTermMemory("c1", sessions_dir=tmp_path).turns[-1].clarify_for == "son"
    assert parts["distiller"].runs == 1  # "he is an undergraduate" may still hold a fact

    parts["router"].decision = {**VAGUE, "brief": {"recipient": "son", "likes": ["tech"], "budget_max_lkr": 10000}}
    r2 = orch.run_turn("u1", "c1", "around 10000, he likes tech", now=NOW)  # the answer is searched
    orch.wait_for_background()
    assert len(parts["catalog"].calls) == 1 and "clarify" not in [e.step for e in r2.events]


def test_a_delivery_question_with_a_vague_request_is_answered_and_the_question_asked(tmp_path):
    # "a gift to my cousin in Anuradhapura, can you deliver?": no products yet, the delivery part still answered
    orch, parts = make(tmp_path, {"intents": ["catalog_search", "logistics_check"], "confidence": 0.9, "params": {
        "recipient": "cousin", "district": "Anuradhapura"}, "brief": {"recipient": "cousin",
                                                                       "district": "Anuradhapura"}})
    r = orch.run_turn("u1", "c2", "hi i need a gift for my cousin in anuradhapura, can you deliver", now=NOW)
    orch.wait_for_background()
    assert parts["catalog"].calls == [] and r.route.intents == ["logistics_check"]
    assert "budget" in (r.route.clarify or "").lower()
    steps = [e.step for e in r.events]
    assert "logistics" in steps and "synthesise" in steps and "clarify" in steps
    assert ShortTermMemory("c2", sessions_dir=tmp_path).turns[-1].clarify_for == "cousin"


def test_buying_one_of_several_products_asks_which_one(tmp_path):
    _earlier_turn(tmp_path, "w1", ["p1", "p2"])
    orch, parts = make(tmp_path, {"intents": ["direct"], "confidence": 0.9, "params": {},
                                  "brief": {"recipient": "son", "chosen_ids": ["p1", "p2"], "wants": "buy"}})
    r = orch.run_turn("u1", "w1", "ok I will buy it", now=NOW)
    orch.wait_for_background()
    assert (r.route.clarify or "").startswith("Which one would you like to buy")
    assert parts["catalog"].loaded == [["p1", "p2"]] and parts["catalog"].calls == []
    assert ShortTermMemory("w1", sessions_dir=tmp_path).turns[-1].asked_which


def test_a_chat_turn_keeps_the_brief_for_the_next_turn(tmp_path):
    from concierge.memory.short_term import Turn
    from concierge.state import GiftBrief
    ShortTermMemory("k1", sessions_dir=tmp_path).add_turn(Turn(user="a doll for my cousin", assistant="ok", at=NOW,
                                                               brief=GiftBrief(recipient="cousin", gift_kind="doll")))
    orch, parts = make(tmp_path, {"intents": ["direct"], "confidence": 0.9, "params": {"chit_chat": True}})
    orch.run_turn("u1", "k1", "are you a real person?", now=NOW)
    orch.run_turn("u1", "k1", "ok", now=NOW)
    orch.wait_for_background()
    assert parts["router"].brief_in is not None and parts["router"].brief_in.gift_kind == "doll"


def test_how_can_i_purchase_gets_the_steps_and_the_product_links(tmp_path):
    # user test 2026-12-14: "how can i purchase?" went to the FAQ search and got "I couldn't confirm the answer"
    from concierge.agents.purchase import HOW_TO_BUY_SOURCES
    from concierge.memory.short_term import ShownProduct, Turn
    ShortTermMemory("h1", sessions_dir=tmp_path).add_turn(Turn(user="watches for my dad", assistant="Here.", at=NOW,
        shown_products=[ShownProduct(id=i, name=f"Watch {i}", price_lkr=10990, url=f"https://www.kapruka.com/p/{i}")
                        for i in ("w1", "w2")]))
    orch, parts = make(tmp_path, {"intents": ["faq"], "confidence": 0.9, "params": {},
                                  "brief": {"wants": "buy", "chosen_ids": ["w1", "w2"], "asks_how_to_buy": True}})
    r = orch.run_turn("u1", "h1", "how can i purchase?", now=NOW)
    orch.wait_for_background()
    assert r.answer.startswith("Here's how to buy one of them on Kapruka:")
    assert "https://www.kapruka.com/p/w1" in r.answer and "https://www.kapruka.com/p/w2" in r.answer
    assert "1337" in r.answer and "couldn't confirm" not in r.answer
    assert parts["faq"].calls == [] and parts["reflector"].calls == []  # code text from Kapruka's pages
    assert r.faq is not None and r.faq.sources == HOW_TO_BUY_SOURCES
    assert "purchase" in [e.step for e in r.events]


def test_wanting_to_buy_a_shown_product_adds_the_steps_under_the_answer(tmp_path):
    _earlier_turn(tmp_path, "h2", ["p1"])
    orch, parts = make(tmp_path, {"intents": ["logistics_check"], "confidence": 0.9, "params": {"district": "Kandy"},
                                  "brief": {"recipient": "son", "district": "Kandy", "chosen_ids": ["p1"],
                                            "wants": "buy"}})
    r = orch.run_turn("u1", "h2", "ok I'll take it, deliver it to Kandy", now=NOW)
    orch.wait_for_background()
    assert r.answer.startswith("Here you go.") and "How to buy it on Kapruka:" in r.answer
    assert "delivery address in Kandy" in r.answer and [p.id for p in r.products] == ["p1"]


def test_no_steps_when_the_customer_only_wants_ideas(tmp_path):
    orch, parts = make(tmp_path, {**CAT_LOG, "brief": {"recipient": "wife", "gift_kind": "cake",
                                                       "budget_max_lkr": 8000}})
    r = orch.run_turn("u1", "h3", "a cake for my wife", now=NOW)
    orch.wait_for_background()
    assert "How to buy" not in r.answer


def test_constraints_log_shows_families_price_range_and_skipped_products():
    from concierge.orchestrator import _constraints_summary
    from concierge.state import TurnConstraints
    text = _constraints_summary(TurnConstraints(families=["electronics"], budget_min_lkr=8000, budget_max_lkr=10000,
                                                exclude_ids=["a", "b", "c"]))
    assert "electronics" in text and "LKR 8,000 to 10,000" in text and "3 shown product(s) skipped" in text
    assert "min LKR 8,000" in _constraints_summary(TurnConstraints(budget_min_lkr=8000))


def test_a_district_the_customer_never_said_is_not_used(tmp_path):
    # live 2026-12-14: a watch for the father was "delivered to Colombo"; nobody said Colombo
    decision = {"intents": ["catalog_search"], "confidence": 0.9, "params": {"district": "Colombo",
                                                                             "search_text": "watch"}}
    orch, parts = make(tmp_path, decision)
    r = orch.run_turn("u1", "s1", "a watch for my father please", now=NOW)
    assert r.route.params.district is None
    orch.close()


def test_a_faq_answer_shaped_by_this_chats_gift_is_not_cached(tmp_path):
    # live 2026-12-15: after a watch chat, "can I pay cash on delivery?" was cached as "... high-value items like
    # watches", and every later customer got the watch line
    decision = {"intents": ["faq"], "confidence": 0.9,
                "brief": {"wants": "info", "recipient": "father", "gift_kind": "watch"}}
    orch, parts = make(tmp_path, decision)
    orch.run_turn("u1", "s1", "can I pay cash on delivery?", now=NOW)
    assert parts["faq"].saved == 0
    orch.close()


def test_a_plain_faq_question_in_a_chat_with_no_gift_is_still_cached(tmp_path):
    orch, parts = make(tmp_path, {"intents": ["faq"], "confidence": 0.9, "brief": {"wants": "info"}})
    orch.run_turn("u1", "s1", "can I pay cash on delivery?", now=NOW)
    assert parts["faq"].saved == 1
    orch.close()
