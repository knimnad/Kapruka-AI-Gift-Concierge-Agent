"""Phase 5 metrics: pure functions over the saved eval rows (design 2026-12-10). No LLM, no network."""
from __future__ import annotations

from collections import Counter, defaultdict
from statistics import mean

import numpy as np


def percentile(values: list[float], q: float) -> float | None:
    return float(np.percentile(values, q)) if values else None


def _pct(part: int, whole: int) -> float | None:
    return 100.0 * part / whole if whole else None


def _avg(values: list[float]) -> float | None:
    return float(mean(values)) if values else None


def _p50_p95(values: list[float]) -> dict:
    return {"p50": percentile(values, 50), "p95": percentile(values, 95), "n": len(values)}


def _yes_pct(rows: list[dict], key: str) -> float | None:
    votes = [r["soft"].get(key) for r in rows if r.get("soft") and r["soft"].get(key) in ("yes", "no")]
    return _pct(votes.count("yes"), len(votes))


def _system(rows: list[dict]) -> dict:
    """Error turns count as failed turns: they stay in the denominator."""
    ok = [r for r in rows if not r.get("error")]
    kinds = Counter(i["kind"] for r in ok for i in r.get("issues", []))
    def without(kind: str) -> int:
        return sum(1 for r in ok if all(i["kind"] != kind for i in r.get("issues", [])))
    return {
        "turns": len(rows), "error_turns": len(rows) - len(ok),
        "zero_violation_pct": _pct(sum(1 for r in ok if not r.get("issues")), len(rows)),
        "no_forbidden_allergen_pct": _pct(without("forbidden_allergen"), len(rows)),
        # the base of the figures above: an answer that names no catalog product gives the checks nothing to read
        "answers_naming_catalog_products": sum(1 for r in ok if r.get("checked_products")),
        "allergen_checked_answers": sum(1 for r in ok if r.get("allergen_check_applied")),
        "no_invented_price_pct": _pct(without("invented_price"), len(rows)),
        "no_known_fact_asked_pct": _pct(without("asked_known_fact"), len(rows)),
        "issues_by_kind": dict(sorted(kinds.items())),
        "uses_memory_pct": _yes_pct(ok, "uses_memory"),
        "delivery_correct_pct": _yes_pct(ok, "delivery_correct"),
        "avg_cost_usd": _avg([r["usage"].get("cost_usd", 0.0) for r in ok]),
        "end_to_end_ms": _p50_p95([r["wall_ms"] for r in ok]),
    }


def _metric(rows: list[dict], key: str) -> list[float]:
    return [r["metrics"][key] for r in rows if key in r.get("metrics", {})]


def _agent(rows: list[dict]) -> dict:
    ok = [r for r in rows if not r.get("error")]
    exact = sum(1 for r in ok if set(r["intents"]) == set(r["expected_intents"]))
    partial = sum(1 for r in ok if set(r["intents"]) & set(r["expected_intents"]))
    stages: dict[str, list[float]] = defaultdict(list)
    for r in ok:
        for e in r.get("events", []):
            stages[e["step"]].append(float(e["latency_ms"]))
    faq = [r for r in ok if "cag_hit" in r.get("metrics", {})]
    hits = [r for r in faq if r["metrics"]["cag_hit"]]
    misses = [r for r in faq if not r["metrics"]["cag_hit"]]
    def saved(key) -> float | None:
        if not hits or not misses:
            return None
        return _avg([key(r) for r in misses]) - _avg([key(r) for r in hits])
    crag = [r for r in ok if r.get("metrics", {}).get("catalog_crag_triggered")]
    improved = sum(1 for r in crag if r["metrics"].get("catalog_hits_after_crag", 0)
                   > r["metrics"].get("catalog_hits_before_crag", 0))
    return {
        "router_exact_pct": _pct(exact, len(ok)), "router_partial_pct": _pct(partial, len(ok)),
        "reflection": {
            "pass_pct": _pct(int(sum(_metric(ok, "reflection_pass"))), len(_metric(ok, "reflection_pass"))),
            "avg_iterations": _avg(_metric(ok, "reflection_iterations")),
            "by_critic": sum(_metric(ok, "violations_caught_by_critic")),
            "by_safety_check": sum(_metric(ok, "violations_caught_by_safety_check")),
            "missed_by_critic": sum(_metric(ok, "violations_missed_by_critic")),
            "critic_errors": sum(_metric(ok, "critic_errors")),
            "avg_preference_score": _avg(_metric(ok, "preference_score")),
        },
        "latency_ms": {step: _p50_p95(v) for step, v in sorted(stages.items())},
        "cag": {"faq_turns": len(faq), "hit_rate": len(hits) / len(faq) if faq else None,
                "saved_ms": saved(lambda r: r["wall_ms"]),
                "saved_usd": saved(lambda r: r["usage"].get("cost_usd", 0.0))},
        "crag": {"catalog_triggered": len(crag), "catalog_improved": improved,
                 "faq_triggered": int(sum(_metric(ok, "faq_crag_triggered"))),
                 "tavily_calls": int(sum(_metric(ok, "tavily_called")))},
        "cost": {"avg_usd_per_turn": _avg([r["usage"].get("cost_usd", 0.0) for r in ok]),
                 "avg_tokens_per_turn": _avg([r["usage"].get("input_tokens", 0) + r["usage"].get("output_tokens", 0)
                                              for r in ok]),
                 "total_usd": sum(r["usage"].get("cost_usd", 0.0) for r in ok)},
    }


def _crawl(report: dict) -> dict:
    pages = {}
    for kind, p in (report.get("pages") or {}).items():
        if "attempted" in p:
            pages[kind] = {"attempted": p["attempted"], "succeeded": p["succeeded"],
                           "success_pct": _pct(p["succeeded"], p["attempted"])}
    return {**pages, "catalog_products": report.get("catalog_products"),
            "field_completeness_pct": (report.get("field_completeness") or {}).get("overall", {})}


def summarise(rows: list[dict], crawl_report: dict, previous: dict | None = None) -> dict:
    """The body of reports/metrics.json. A retrieval ablation saved earlier is kept (it has its own runner)."""
    by_system: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_system[r["system"]].append(r)
    out = {"crawl": _crawl(crawl_report), "per_system": {s: _system(v) for s, v in by_system.items()},
           "agent": _agent(by_system.get("agent", []))}
    if previous and "retrieval_ablation" in previous:
        out["retrieval_ablation"] = previous["retrieval_ablation"]
    return out
