"""CAG cache: FAQ answers only, with expiry and strict save rules."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
from qdrant_client import QdrantClient, models

from concierge.config import get_settings
from concierge.memory.vector_store import CAG
from concierge.tools.cag_cache import CagCache, cacheable, is_time_sensitive

VECS = {"how do i return an item?": [1, 0, 0, 0], "how can i return an item?": [0.99, 0.141, 0, 0],
        "what payment methods do you accept?": [0, 1, 0, 0], "can i pay by card?": [0, 0.8, 0.6, 0]}


def fake_embed(texts, kind="passage"):
    assert kind == "passage"
    out = [np.array(VECS.get(t.lower().strip(), [0, 0, 0, 1]), dtype=np.float32) for t in texts]
    return np.stack([v / np.linalg.norm(v) for v in out])


def make(now: list[datetime]) -> CagCache:
    c = QdrantClient(location=":memory:")
    c.create_collection(CAG, vectors_config={"text": models.VectorParams(size=4, distance=models.Distance.COSINE)})
    return CagCache(client=c, embed_fn=fake_embed, now_fn=lambda: now[0])


T0 = datetime(2026, 12, 9, 9, tzinfo=timezone.utc)
SRC = ["https://www.kapruka.com/shop/faq"]


def test_hit_above_threshold_and_miss_below():
    cache = make([T0])
    assert cache.save("How do I return an item?", "Within 7 days.", SRC, "stable")
    hit = cache.lookup("How can I return an item?")
    assert hit and hit.answer == "Within 7 days." and hit.sources == SRC
    assert cache.lookup("Can I pay by card?") is None


def test_expired_entry_ignored_and_removed():
    now = [T0]
    cache = make(now)
    cache.save("How do I return an item?", "Within 7 days.", SRC, "time_sensitive")
    now[0] = T0 + timedelta(hours=get_settings().cag.ttl_time_sensitive_hours + 0.1)
    assert cache.lookup("How do I return an item?") is None
    assert cache.client.count(CAG).count == 0


def test_ttl_by_kind():
    cache = make([T0])
    cache.save("How do I return an item?", "a", SRC, "stable")
    cache.save("What payment methods do you accept?", "b", SRC, "time_sensitive")
    s = get_settings().cag
    assert cache.lookup("How do I return an item?").expires_at == T0 + timedelta(hours=s.ttl_stable_hours)
    assert cache.lookup("What payment methods do you accept?").expires_at == T0 + timedelta(hours=s.ttl_time_sensitive_hours)


def test_ttl_zero_not_saved(monkeypatch):
    cache = make([T0])
    s = get_settings()
    s0 = s.model_copy(update={"cag": s.cag.model_copy(update={"ttl_time_sensitive_hours": 0})})
    monkeypatch.setattr("concierge.tools.cag_cache.get_settings", lambda: s0)
    assert cache.save("How do I return an item?", "a", SRC, "time_sensitive") is False
    assert cache.client.count(CAG).count == 0


def test_purge_expired():
    now = [T0]
    cache = make(now)
    cache.save("How do I return an item?", "a", SRC, "time_sensitive")
    cache.save("What payment methods do you accept?", "b", SRC, "stable")
    now[0] = T0 + timedelta(hours=10)
    assert cache.purge_expired() == 1 and cache.client.count(CAG).count == 1


def test_time_sensitive_detection():
    assert is_time_sensitive("Do you deliver on Poya day?", False)
    assert is_time_sensitive("Will it arrive by tomorrow", False)
    assert is_time_sensitive("Open on 12/25?", False) and is_time_sensitive("deliver on the 25th?", False)
    assert is_time_sensitive("deliveries on December 25", False)
    assert is_time_sensitive("what is your return policy?", True)
    assert not is_time_sensitive("what is your return policy?", False)
    assert not is_time_sensitive("do you know about nowhere?", False)


OK = dict(intents=["faq"], answer="You can return items within 7 days.", sources=SRC,
          personal_terms=["Nimali", "wife"], product_names=["Simple Joy Chocolate Cake 1KG"], shown_products=0)


def test_cacheable_accepts_plain_faq():
    assert cacheable(**OK) == (True, "")


def test_cacheable_rejections():
    cases = [dict(intents=["faq", "catalog_search"]), dict(sources=["https://example.com/faq"]), dict(sources=[]),
             dict(answer="Delivery costs Rs 4,500."), dict(answer="Delivery costs 450 LKR."), dict(answer="It is $12."),
             dict(answer="Nimali will love it."), dict(answer="Your wife can return it."),
             dict(answer="The Simple Joy Chocolate Cake 1KG can be returned."), dict(shown_products=1),
             dict(answer="That item is out of stock.")]
    for change in cases:
        ok, why = cacheable(**{**OK, **change})
        assert not ok and why, change


def test_cag_cache_uses_its_collection():
    c = QdrantClient(location=":memory:")
    vec = models.VectorParams(size=4, distance=models.Distance.COSINE)
    c.create_collection("cag_eval", vectors_config={"text": vec})
    now = [T0]
    cache = CagCache(client=c, embed_fn=fake_embed, now_fn=lambda: now[0], collection="cag_eval")
    assert cache.save("What is your return policy?", "Returns within 7 days.", SRC, "stable")
    assert cache.lookup("What is your return policy?") is not None
    assert not c.collection_exists(CAG) and c.count("cag_eval").count == 1


def test_an_answer_from_an_older_writer_prompt_is_dropped(monkeypatch):
    # live 2026-12-14: "can I pay cash on delivery?" got an old cached answer about cakes only, written before
    # the writer learned to give the general rule first
    import concierge.tools.cag_cache as cag
    cache = make([T0])
    monkeypatch.setattr(cag, "writer_version", lambda: 7)
    cache.save("How do I return an item?", "Within 7 days.", SRC, "stable")
    monkeypatch.setattr(cag, "writer_version", lambda: 8)
    assert cache.lookup("How do I return an item?") is None
    assert cache.client.count(CAG).count == 0


def test_an_entry_saved_before_versions_existed_is_dropped():
    cache = make([T0])
    old = {"question": "How do I return an item?", "answer": "Old.", "sources": SRC, "kind": "stable",
           "created_at": T0.isoformat(), "expires_at": (T0 + timedelta(days=7)).isoformat()}
    cache.client.upsert(CAG, points=[models.PointStruct(id=1, vector={"text": [1, 0, 0, 0]}, payload=old)])
    assert cache.lookup("How do I return an item?") is None
