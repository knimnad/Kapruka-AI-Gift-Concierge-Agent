"""Labelled recall test (CLAUDE.md 2e): compare Recall setups with Recall@k and precision.

Every case lists the taste facts a message SHOULD recall. To measure retrieval itself, the load-all shortcut is
switched off (`recall_load_all_threshold = 0`), so every recipient goes through topic-first and similarity.
"""
from __future__ import annotations

import json
import tempfile
from datetime import date
from pathlib import Path

import numpy as np
from pydantic import BaseModel

from concierge.config import PROJECT_ROOT, Settings, get_settings
from concierge.llm.client import embed
from concierge.memory.fact_embeddings import EmbedFn, FactEmbeddingCache
from concierge.memory.recall import Recall
from concierge.memory.semantic import ProfileStore, UserProfile
from concierge.memory.short_term import ShortTermMemory, Turn

CASES_PATH = PROJECT_ROOT / "eval" / "recall_set.json"
SEED_PATH = PROJECT_ROOT / "data" / "seed_profiles.json"
Fact3 = tuple[str, str, str]


class RecallCase(BaseModel):
    id: str
    user_id: str
    message: str
    history: list[Turn] = []
    expected: list[Fact3]


class RecallSetup(BaseModel):
    name: str
    template: str
    use_prefix: bool
    topic_first: bool


SETUPS = [RecallSetup(name=f"{'topic+value' if '{topic}' in t else 'value'} | {'prefix' if p else 'no prefix'} | "
                           f"{'topic-first' if f else 'similarity only'}", template=t, use_prefix=p, topic_first=f)
          for t in ("{value}", "{topic}: {value}") for p in (True, False) for f in (True, False)]


def load_cases(path: Path = CASES_PATH) -> list[RecallCase]:
    return [RecallCase.model_validate(c) for c in json.loads(path.read_text(encoding="utf-8"))]


def score_cases(retrieved: list[set[Fact3]], cases: list[RecallCase]) -> dict[str, float]:
    """Mean recall (share of expected facts found) and mean precision (share of found facts that were expected)."""
    recalls, precisions = [], []
    for got, case in zip(retrieved, cases):
        want = set(map(tuple, case.expected))
        hit = len(got & want)
        recalls.append(hit / len(want))
        precisions.append(hit / len(got) if got else 0.0)
    return {"recall_at_k": round(float(np.mean(recalls)), 4), "precision": round(float(np.mean(precisions)), 4)}


def _seeds(path: Path) -> dict[str, UserProfile]:
    return {k: UserProfile.model_validate(v) for k, v in json.loads(path.read_text(encoding="utf-8")).items()}


def score_setup(setup: RecallSetup, cases: list[RecallCase], *, k: int, min_score: float,
                embed_fn: EmbedFn = embed, settings: Settings | None = None,
                seeds_path: Path = SEED_PATH) -> dict[str, float]:
    base = settings or get_settings()
    s = base.model_copy(update={"recall": base.recall.model_copy(update={
        "recall_top_k": k, "recall_min_score": min_score, "fact_embed_template": setup.template,
        "recall_load_all_threshold": 0, "use_query_prefix": setup.use_prefix})})

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        store = ProfileStore(tmp_dir / "profiles.json")
        store.replace_all(_seeds(seeds_path))
        cache = FactEmbeddingCache(tmp_dir / "cache.json", model=s.env.embed_model, template=setup.template,
                                   embed_fn=embed_fn)
        cache.sync(store.load())
        recall = Recall(store, cache, embed_fn=embed_fn, settings=s, today_fn=lambda: date(2026, 12, 9))
        retrieved: list[set[Fact3]] = []
        for i, case in enumerate(cases):
            st = ShortTermMemory(f"case{i}", sessions_dir=tmp_dir / "sessions", max_turns=10)
            for turn in case.history:
                st.add_turn(turn)
            res = recall.run(case.user_id, case.message, st, topic_first=setup.topic_first)
            retrieved.append({(f.recipient, f.field, f.value) for f in res.recalled_soft})
    return score_cases(retrieved, cases)
