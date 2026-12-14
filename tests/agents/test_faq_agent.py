"""FAQ agent: CAG → RAG → rewrite → Tavily. Fakes only."""
from __future__ import annotations

from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from concierge.agents.faq_agent import FaqAgent
from concierge.agents.types import AgentState, CatalogResult, Draft, FaqResult, WebHit
from concierge.memory.long_term import CatalogHit, FaqHit
from concierge.memory.semantic import UserProfile
from concierge.state import RouteDecision
from concierge.tools.cag_cache import CagEntry

NOW = datetime(2026, 12, 9, 9, tzinfo=ZoneInfo("Asia/Colombo"))
URL = "https://www.kapruka.com/shop/faq"


def hit(score):
    return FaqHit(score=score, url=URL, title="FAQ", section="Returns", text="Returns within 7 days.")


class Cag:
    def __init__(self, entry=None):
        self.entry, self.lookups, self.saved = entry, 0, []

    def lookup(self, q):
        self.lookups += 1
        return self.entry

    def save(self, q, a, s, kind):
        self.saved.append((q, a, s, kind))
        return True


class Web:
    def __init__(self, hits=None, reason=None):
        self.hits, self.calls, self.last_reason, self._reason = hits or [], 0, None, reason

    def search(self, q):
        self.calls += 1
        self.last_reason = self._reason
        return self.hits


class Rag:
    def __init__(self, *scores):
        self.scores, self.calls = list(scores), []

    def __call__(self, q, k):
        self.calls.append((q, k))
        s = self.scores.pop(0) if self.scores else 0.0
        return [hit(s)] if s else []


def state(intents=("faq",), profile=None, catalog=None, flag=False) -> AgentState:
    return AgentState(user_id="u", session_id="s", message="can I return a cake?", now=NOW, profile=profile, catalog=catalog,
                      route=RouteDecision.model_validate({"intents": list(intents), "confidence": 0.9,
                                                          "params": {"time_sensitive": flag}}))


def agent(cag, web, rag, rewrites=None):
    rewrites = rewrites if rewrites is not None else []
    return FaqAgent(cag, web, rag_fn=rag, rewrite_fn=lambda q: rewrites.append(q) or "Kapruka return policy")


def test_cache_hit_skips_rag():
    entry = CagEntry(question="q", answer="Within 7 days.", sources=[URL], kind="stable",
                     created_at=datetime(2026, 12, 9, tzinfo=timezone.utc), expires_at=datetime(2026, 12, 16, tzinfo=timezone.utc))
    rag = Rag(0.9)
    r = agent(Cag(entry), Web(), rag).run(state())
    assert r.cag_hit and r.cached_answer == "Within 7 days." and r.sources == [URL] and rag.calls == []


def test_strong_rag_no_rewrite_no_tavily():
    web, rewrites = Web(), []
    r = agent(Cag(), web, Rag(0.95), rewrites).run(state())
    assert r.chunks and not r.crag_triggered and web.calls == 0 and rewrites == [] and r.sources == [URL]


def test_weak_twice_calls_tavily_once():
    web = Web([WebHit(url="https://www.kapruka.com/x", title="X", content="c", score=0.5)])
    rag = Rag(0.05, 0.05)
    r = agent(Cag(), web, rag).run(state())
    assert r.crag_triggered and r.tavily_called and web.calls == 1 and r.web
    assert rag.calls[1][0] == "Kapruka return policy"
    assert "https://www.kapruka.com/x" in r.sources


def test_low_confidence_mode_no_web_no_cag():
    cag, web = Cag(), Web()
    r = agent(cag, web, Rag(0.05, 0.05)).run(state(), allow_cag=False, allow_web=False)
    assert cag.lookups == 0 and web.calls == 0 and not r.tavily_called


def test_mixed_intents_never_use_cag():
    cag = Cag()
    agent(cag, Web(), Rag(0.95)).run(state(intents=("faq", "catalog_search")))
    assert cag.lookups == 0


def test_limit_reached_is_incomplete():
    r = agent(Cag(), Web([], reason="daily limit reached"), Rag(0.05, 0.05)).run(state())
    assert r.incomplete and not r.web


def test_save_to_cag_rules():
    profile = UserProfile.model_validate({"recipients": {"wife": {"relation": "wife", "name": "Nimali", "aliases": ["sudu"]}}})
    res = FaqResult(chunks=[hit(0.9)], sources=[URL])
    cag = Cag()
    a = agent(cag, Web(), Rag())
    assert not a.save_to_cag(state(profile=profile), Draft(answer="Nimali can return it within 7 days."), res)
    assert not a.save_to_cag(state(profile=profile), Draft(answer="Sudu can return it."), res)
    cat = CatalogResult(hits=[CatalogHit(id="c1", score=1, ingredients_verified=True, payload={"name": "Choco Bomb"})])
    assert not a.save_to_cag(state(catalog=cat), Draft(answer="The Choco Bomb can be returned."), res)
    assert a.save_to_cag(state(flag=True), Draft(answer="Cakes can be returned within 7 days."), res)
    assert cag.saved[-1][3] == "time_sensitive"
    assert not a.save_to_cag(state(), Draft(answer="Cakes can be returned."), FaqResult(cag_hit=True, sources=[URL]))


def test_save_to_cag_refuses_non_answers():
    """Final review I5: an incomplete, fallback or question answer is never cached."""
    a = agent(Cag(), Web(), Rag())
    ok = FaqResult(chunks=[hit(0.9)], sources=[URL])
    assert not a.save_to_cag(state(), Draft(answer="It may be incomplete."), FaqResult(chunks=[hit(0.9)], sources=[URL], incomplete=True))
    assert not a.save_to_cag(state(), Draft(answer="Which order do you mean?", asked_question=True), ok)
    assert not a.save_to_cag(state(), Draft(answer="Returns within 7 days.", from_fallback=True), ok)
    assert a.save_to_cag(state(), Draft(answer="Returns within 7 days."), ok)


def test_two_questions_in_one_message_are_split():
    from concierge.tools.faq_search import split_questions
    assert split_questions("What payment methods can I use, and what is your return policy?") == [
        "What payment methods can I use", "what is your return policy"]
    assert split_questions("How does delivery work? Which areas do you deliver to?") == [
        "How does delivery work", "Which areas do you deliver to"]
    assert split_questions("can I return a cake?") == ["can I return a cake?"]
    assert split_questions("Do you sell cakes and flowers?") == ["Do you sell cakes and flowers?"]


def test_each_part_of_a_two_part_question_is_searched():
    # live 2026-12-14: "payment methods ... and return policy" found only return pages, so the answer failed
    def rag(q, k):
        rag.calls.append(q)
        if "payment" in q:
            return [FaqHit(score=0.8, url=URL, title="FAQ", section="Payments", text="Cards are accepted.")]
        return [FaqHit(score=0.9, url=URL, title="FAQ", section="Returns", text="Returns within 7 days."),
                FaqHit(score=0.85, url=URL, title="FAQ", section="Refunds", text="Refunds in 5-7 days.")]
    rag.calls = []
    st = state()
    st.message = "What payment methods can I use, and what is your return policy?"
    r = agent(Cag(), Web(), rag).run(st)
    assert len(rag.calls) == 2
    assert {c.section for c in r.chunks} == {"Payments", "Returns", "Refunds"}
    assert r.chunks[0].section == "Returns" and not r.crag_triggered  # best leader first; strong, so no CRAG
