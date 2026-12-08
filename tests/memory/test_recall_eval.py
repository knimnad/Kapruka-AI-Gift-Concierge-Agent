"""2e labelled recall test: the case file is valid and the scorer and topic-first switch behave."""
from __future__ import annotations

import json
from datetime import date

import numpy as np

from concierge.config import PROJECT_ROOT
from concierge.ingest.rules_config import get_profile_mapping
from concierge.memory.fact_embeddings import FactEmbeddingCache
from concierge.memory.recall import Recall
from concierge.memory.semantic import ProfileStore, UserProfile
from concierge.memory.short_term import ShortTermMemory
from eval.recall_eval import SETUPS, load_cases, score_cases

SEED = PROJECT_ROOT / "data" / "seed_profiles.json"


def seeds() -> dict[str, UserProfile]:
    return {k: UserProfile.model_validate(v) for k, v in json.loads(SEED.read_text("utf-8")).items()}


def test_recall_set_has_20_cases_over_seed_users_with_general_specific_and_followup():
    cases = load_cases()
    assert len(cases) >= 20
    assert {c.id.split("-")[0] for c in cases} == {"gen", "spec", "fup"}
    s = seeds()
    taste = get_profile_mapping().taste_fields
    for c in cases:
        assert c.expected, c.id
        for rec, field, value in c.expected:
            assert field in taste, c.id
            assert value in [f.value for f in getattr(s[c.user_id].recipients[rec].taste, field)], (c.id, value)


def test_setups_are_the_2x2x2_grid():
    assert len(SETUPS) == 8
    assert {(s.template, s.use_prefix, s.topic_first) for s in SETUPS} == {
        (t, p, f) for t in ("{value}", "{topic}: {value}") for p in (True, False) for f in (True, False)}


def test_score_cases_perfect_and_zero():
    cases = load_cases()[:3]
    perfect = [set(map(tuple, c.expected)) for c in cases]
    assert score_cases(perfect, cases) == {"recall_at_k": 1.0, "precision": 1.0}
    assert score_cases([set() for _ in cases], cases) == {"recall_at_k": 0.0, "precision": 0.0}
    half = [set(map(tuple, c.expected)) | {("x", "likes", f"noise{i}") for i in range(len(c.expected))}
            for c in cases]
    assert score_cases(half, cases) == {"recall_at_k": 1.0, "precision": 0.5}


def test_topic_first_flag_off_skips_topic_step(tmp_path, settings):
    def emb(texts, kind):
        out = np.zeros((len(texts), 256), dtype=np.float32)
        for i, t in enumerate(texts):
            out[i, hash(t) % 256] = 1.0
        return out
    store = ProfileStore(tmp_path / "p.json")
    store.replace_all(seeds())
    cache = FactEmbeddingCache(tmp_path / "c.json", model="m", template="{value}", embed_fn=emb)
    cache.sync(store.load())
    s = settings.model_copy(update={"recall": settings.recall.model_copy(update={"recall_min_score": 2.0})})
    recall = Recall(store, cache, embed_fn=emb, settings=s, today_fn=lambda: date(2026, 12, 9))
    st = ShortTermMemory("s", sessions_dir=tmp_path)
    on = recall.run("u001", "find a birthday cake for my wife", st)
    off = recall.run("u001", "find a birthday cake for my wife", st, topic_first=False)
    assert any(f.how == "topic" for f in on.recalled_soft)
    assert off.recalled_soft == []
