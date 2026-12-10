"""Phase 5 retrieval ablation (CLAUDE.md §7 Phase 5): text vs text + image vs text + image + BM25
(+ text + BM25, to see what the image branch adds on top of the other two).

25 labelled queries (eval/retrieval_set.json, ≥ 8 visual). The label is a rule over the enriched product fields; the
relevant set is every catalog product that matches it. Searches run with no filters, so only the branches differ.
Writes Recall@5 and MRR into reports/metrics.json under `retrieval_ablation`. No LLM calls (local embeddings).

Usage: python eval/retrieval_ablation.py
"""
from __future__ import annotations

import json
import sys
from collections.abc import Callable
from pathlib import Path
from statistics import mean

if __package__ in (None, ""):  # `python eval/retrieval_ablation.py`: make the project root importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from concierge.state import TurnConstraints  # noqa: E402
from eval.scenarios import EVAL_DIR  # noqa: E402

K = 5
CONFIGS: dict[str, dict[str, bool]] = {
    "text": {"text": True, "image": False, "sparse": False},
    "text+image": {"text": True, "image": True, "sparse": False},
    "text+image+bm25": {"text": True, "image": True, "sparse": True},
    "text+bm25": {"text": True, "image": False, "sparse": True},  # isolates what the image branch adds on top
}
RULE_FIELDS = {"families": "family", "product_types": "product_type", "colours": "colours",
               "flower_types": "flower_types", "occasions": "occasions"}


def recall_at_k(ranked: list[str], relevant: set[str], k: int = K) -> float:
    if not relevant:
        return 0.0
    return len(set(ranked[:k]) & relevant) / min(k, len(relevant))


def mrr(ranked: list[str], relevant: set[str]) -> float:
    return next((1.0 / i for i, pid in enumerate(ranked, 1) if pid in relevant), 0.0)


def _matches(rule: dict, p: dict) -> bool:
    for key, field in RULE_FIELDS.items():
        if key in rule:
            value = p.get(field)
            have = set(value) if isinstance(value, list) else {value}
            if not have & set(rule[key]):
                return False
    if "name_any" in rule:
        name = str(p.get("name") or "").lower()
        if not any(w.lower() in name for w in rule["name_any"]):
            return False
    return True


def relevant_for(rule: dict, catalog: dict[str, dict]) -> list[str]:
    return [pid for pid, p in catalog.items() if _matches(rule, p)]


def load_retrieval_set(path: Path = EVAL_DIR / "retrieval_set.json") -> list[dict]:
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    for r in rows:
        if not r.get("relevant"):
            raise ValueError(f"{r.get('id')}: no relevant products for its rule")
    return rows


def run_ablation(rows: list[dict], search_fn: Callable | None = None) -> dict:
    if search_fn is None:
        from concierge.memory.long_term import search_catalog
        search_fn = search_catalog
    out = {}
    for name, branches in CONFIGS.items():
        per = {}
        for r in rows:
            ranked = [h.id for h in search_fn(r["query"], TurnConstraints(), top_k=K, branches=branches)]
            rel = set(r["relevant"])
            per[r["id"]] = {"recall_at_5": recall_at_k(ranked, rel), "rr": mrr(ranked, rel)}
        visual = [r["id"] for r in rows if r.get("visual")]
        out[name] = {"recall_at_5": mean(v["recall_at_5"] for v in per.values()),
                     "mrr": mean(v["rr"] for v in per.values()),
                     "visual_recall_at_5": mean(per[q]["recall_at_5"] for q in visual) if visual else None,
                     "per_query": per}
    return out


def main() -> int:
    from concierge.config import PROJECT_ROOT
    from concierge.memory.vector_store import close_qdrant
    rows = load_retrieval_set()
    try:
        result = run_ablation(rows)
    finally:
        close_qdrant()
    path = PROJECT_ROOT / "reports" / "metrics.json"
    metrics = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    metrics["retrieval_ablation"] = result
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    for name, r in result.items():
        vis = r["visual_recall_at_5"]
        print(f"{name:16s} Recall@5 {r['recall_at_5']:.3f}  MRR {r['mrr']:.3f}  visual Recall@5 "
              f"{'n/a' if vis is None else f'{vis:.3f}'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
