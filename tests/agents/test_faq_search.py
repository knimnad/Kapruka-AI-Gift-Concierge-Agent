"""FAQ RAG helpers: weak check and query rewrite (design §5.6). No LLM calls."""
from __future__ import annotations

from concierge.config import get_settings
from concierge.llm.client import LLMError
from concierge.memory.long_term import FaqHit
from concierge.tools.faq_search import RewriteOut, faq_rag, is_weak_faq, rewrite_query


def hit(score: float) -> FaqHit:
    return FaqHit(score=score, url="https://www.kapruka.com/shop/faq", title="FAQ", section="Returns", text="t")


def test_is_weak_faq():
    m = get_settings().crag.faq_min_score
    assert is_weak_faq([])
    assert is_weak_faq([hit(m - 0.01)])
    assert not is_weak_faq([hit(m + 0.01), hit(0.1)])


def test_faq_rag_passes_k():
    seen = {}

    def fake(q, k):
        seen.update(q=q, k=k)
        return [hit(0.9)]
    assert faq_rag("returns?", 7, search_fn=fake)[0].score == 0.9 and seen == {"q": "returns?", "k": 7}


def test_faq_rag_error_is_empty():
    def boom(q, k):
        raise RuntimeError("qdrant down")
    assert faq_rag("returns?", 5, search_fn=boom) == []


def test_rewrite_query_uses_llm_and_falls_back():
    calls = {}

    def ok(messages, schema, **kw):
        calls.update(kw)
        return RewriteOut(query="Kapruka refund and return policy")
    assert rewrite_query("can i send it back?", chat_json_fn=ok) == "Kapruka refund and return policy"
    assert calls["name"] == "faq_query_rewrite"

    def bad(messages, schema, **kw):
        raise LLMError("down")
    assert rewrite_query("can i send it back?", chat_json_fn=bad) == "can i send it back?"


def test_faq_rag_drops_the_brand_word():
    """Every FAQ page is Kapruka's, so the brand word only inflates similarity (notebook 04 finding)."""
    seen = []
    faq_rag("Who founded Kapruka.com and when? kapruka", 5, search_fn=lambda q, k: seen.append(q) or [])
    assert seen == ["Who founded and when?"]
    faq_rag("Kapruka", 5, search_fn=lambda q, k: seen.append(q) or [])
    assert seen[-1] == "Kapruka"  # nothing else left: keep the original
