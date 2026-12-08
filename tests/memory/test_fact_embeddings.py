"""Fact embedding cache (CLAUDE.md §6 format): only taste facts, re-embed on model/template change, rebuild."""
from __future__ import annotations

import json
from datetime import date

import numpy as np
import pytest

from concierge.memory.fact_embeddings import FactEmbeddingCache, fact_key
from concierge.memory.semantic import Fact, Recipient, Safety, Sender, Taste, UserProfile


class CountingEmbed:
    def __init__(self, dim: int = 4) -> None:
        self.calls: list[tuple[list[str], str]] = []
        self.dim = dim

    def __call__(self, texts: list[str], kind: str) -> np.ndarray:
        self.calls.append((list(texts), kind))
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            out[i, hash(t) % self.dim] = 1.0
        return out

    @property
    def texts(self) -> list[str]:
        return [t for batch, _ in self.calls for t in batch]


def fact(v: str, topic: str | None = None) -> Fact:
    return Fact(value=v, source="seed", added_at=date(2026, 1, 1), last_confirmed=date(2026, 1, 1), topic=topic)


@pytest.fixture
def profiles() -> dict[str, UserProfile]:
    wife = Recipient(relation="wife",
                     safety=Safety(allergies=[fact("nuts")]),
                     taste=Taste(likes=[fact("dark chocolate", "chocolates_sweets")],
                                 notes=[fact("prefers small elegant gifts", "general")]))
    return {"u1": UserProfile(user=Sender(name="K"), recipients={"wife": wife})}


def cache(tmp_path, emb, model="m1", template="{value}") -> FactEmbeddingCache:
    return FactEmbeddingCache(tmp_path / "c.json", model=model, template=template, embed_fn=emb)


def test_sync_embeds_only_taste_facts(tmp_path, profiles):
    emb = CountingEmbed()
    stats = cache(tmp_path, emb).sync(profiles)
    assert sorted(emb.texts) == ["dark chocolate", "prefers small elegant gifts"]
    assert all(kind == "passage" for _, kind in emb.calls)
    assert stats == {"added": 2, "removed": 0, "reembedded": 0}


def test_second_sync_embeds_nothing(tmp_path, profiles):
    emb = CountingEmbed()
    cache(tmp_path, emb).sync(profiles)
    n = len(emb.texts)
    stats = cache(tmp_path, emb).sync(profiles)
    assert len(emb.texts) == n and stats == {"added": 0, "removed": 0, "reembedded": 0}


def test_model_change_reembeds_everything(tmp_path, profiles):
    emb = CountingEmbed()
    cache(tmp_path, emb, model="m1").sync(profiles)
    stats = cache(tmp_path, emb, model="m2").sync(profiles)
    assert stats["reembedded"] == 2
    assert json.loads((tmp_path / "c.json").read_text())["model"] == "m2"


def test_template_change_reembeds(tmp_path, profiles):
    emb = CountingEmbed()
    cache(tmp_path, emb).sync(profiles)
    c2 = cache(tmp_path, emb, template="{topic}: {value}")
    stats = c2.sync(profiles)
    assert stats["reembedded"] == 2
    assert "chocolates_sweets: dark chocolate" in emb.texts
    assert {f.embed_text for f in c2.facts_for("u1", "wife")} == {
        "chocolates_sweets: dark chocolate", "general: prefers small elegant gifts"}


def test_removed_fact_is_dropped_from_cache(tmp_path, profiles):
    emb = CountingEmbed()
    cache(tmp_path, emb).sync(profiles)
    profiles["u1"].recipients["wife"].taste.notes = []
    stats = cache(tmp_path, emb).sync(profiles)
    assert stats["removed"] == 1
    assert [f.text for f in cache(tmp_path, emb).facts_for("u1", "wife")] == ["dark chocolate"]


def test_missing_or_corrupt_cache_is_rebuilt(tmp_path, profiles):
    emb = CountingEmbed()
    (tmp_path / "c.json").write_text("{bad")
    stats = cache(tmp_path, emb).sync(profiles)
    assert stats["added"] == 2


def test_file_matches_guide_format(tmp_path, profiles):
    cache(tmp_path, CountingEmbed()).sync(profiles)
    data = json.loads((tmp_path / "c.json").read_text())
    assert set(data) == {"model", "dim", "vectors"} and data["dim"] == 4
    key = fact_key("u1", "wife", "likes", "dark chocolate")
    assert set(data["vectors"][key]) == {"user_id", "recipient", "field", "topic", "text", "embed_text", "embedding"}


def test_upsert_remove_and_matrix(tmp_path, profiles):
    emb = CountingEmbed()
    c = cache(tmp_path, emb)
    c.sync(profiles)
    c.upsert("u1", "wife", "likes", fact("orchids", "flowers_plants"))
    c.remove("u1", "wife", "likes", "dark chocolate")
    facts = c.facts_for("u1", "wife")
    assert sorted(f.text for f in facts) == ["orchids", "prefers small elegant gifts"]
    assert c.matrix(facts).shape == (2, 4)
    assert c.matrix([]).shape == (0, 4)


def test_key_ignores_case_and_spaces():
    assert fact_key("u1", "wife", "likes", " Dark Chocolate ") == fact_key("u1", "wife", "likes", "dark chocolate")


def test_reads_while_other_threads_sync_never_crash(tmp_path, profiles):
    # final review I3: Distill syncs in a background thread while Recall reads facts_for
    import sys
    import threading
    c = cache(tmp_path, CountingEmbed())
    c.save = lambda: None  # keep the test about the dict, not the disk
    errors: list[BaseException] = []
    old = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)

    def writer(n: int) -> None:
        try:
            for i in range(150):
                ps = {f"u{n}_{i}": profiles["u1"]}
                c.sync({**profiles, **ps})
        except BaseException as err:  # noqa: BLE001
            errors.append(err)

    def reader() -> None:
        try:
            for _ in range(3000):
                c.facts_for("u1", "wife")
        except BaseException as err:  # noqa: BLE001
            errors.append(err)
    ts = [threading.Thread(target=writer, args=(n,)) for n in range(3)] + [threading.Thread(target=reader)]
    try:
        for t in ts:
            t.start()
        for t in ts:
            t.join()
    finally:
        sys.setswitchinterval(old)
    assert errors == []
