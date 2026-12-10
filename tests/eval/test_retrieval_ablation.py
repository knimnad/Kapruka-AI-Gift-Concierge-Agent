"""Phase 5 retrieval ablation: Recall@5 / MRR math, labels from rules, one branch set per config."""
import json

import pytest

from concierge.memory.long_term import CatalogHit
from eval.retrieval_ablation import CONFIGS, load_retrieval_set, mrr, recall_at_k, relevant_for, run_ablation

CAT = {"a": {"family": "flowers_plants", "colours": ["red"], "flower_types": ["rose"], "name": "Red Rose Bouquet"},
       "b": {"family": "flowers_plants", "colours": ["pink"], "flower_types": ["rose"], "name": "Pink Rose Box"},
       "c": {"family": "cakes_bakery", "colours": ["red"], "name": "Red Velvet Cake"}}


def test_recall_at_5_and_mrr_math():
    assert recall_at_k(["x", "a", "y"], {"a", "b"}) == 0.5
    assert recall_at_k(["a", "b"], {"a", "b"}) == 1.0
    assert recall_at_k(list("pqrstab"), set("ab")) == 0.0
    assert recall_at_k(["a"] + list("pqrs"), set("abcdefgh")) == 0.2  # divided by min(k, |relevant|)
    assert mrr(["x", "y", "a"], {"a"}) == pytest.approx(1 / 3) and mrr(["x"], {"a"}) == 0.0


def test_relevant_matches_rule_fields():
    assert relevant_for({"families": ["flowers_plants"], "colours": ["red"]}, CAT) == ["a"]
    assert relevant_for({"flower_types": ["rose"]}, CAT) == ["a", "b"]
    assert relevant_for({"name_any": ["velvet"]}, CAT) == ["c"]


def test_retrieval_set_rejects_empty_relevant(tmp_path):
    p = tmp_path / "set.json"
    p.write_text(json.dumps([{"id": "Q1", "query": "blue cake", "rule": {"colours": ["blue"]}, "relevant": []}]))
    with pytest.raises(ValueError):
        load_retrieval_set(p)


def test_ablation_uses_only_the_branches_of_each_config():
    seen = []

    def search(text, c, top_k=None, branches=None):
        seen.append(branches)
        return [CatalogHit(id="a", score=1.0, ingredients_verified=True, payload={})]

    rows = [{"id": "Q1", "query": "red roses", "rule": {}, "relevant": ["a"], "visual": True}]
    out = run_ablation(rows, search_fn=search)
    assert seen == list(CONFIGS.values()) and all(set(b) == {"text", "image", "sparse"} for b in seen)
    assert out["text"]["recall_at_5"] == 1.0 and out["text+image+bm25"]["mrr"] == 1.0
    assert out["text"]["per_query"]["Q1"] == {"recall_at_5": 1.0, "rr": 1.0}


def test_the_saved_set_matches_its_rules():
    from eval.judge import load_catalog
    rows = load_retrieval_set()
    assert len(rows) >= 25 and sum(1 for r in rows if r["visual"]) >= 8
    cat = load_catalog()
    for r in rows:
        assert r["relevant"] == relevant_for(r["rule"], cat), r["id"]
