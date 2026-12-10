"""Phase 5 metrics summary: pure functions over saved rows (no LLM)."""
from eval.metrics import percentile, summarise

CRAWL = {"pages": {"products": {"attempted": 10, "succeeded": 9}}, "catalog_products": 9,
         "field_completeness": {"overall": {"price_lkr": 100.0}}}


def row(system="agent", sid="S1", tags=(), intents=("catalog_search",), expected=("catalog_search",), issues=(),
        metrics=None, wall=1000.0, cost=0.002, soft=None, error=None, events=()):
    return {"system": system, "scenario_id": sid, "tags": list(tags), "intents": list(intents),
            "expected_intents": list(expected), "issues": [{"kind": k, "detail": ""} for k in issues],
            "metrics": metrics or {}, "wall_ms": wall, "usage": {"cost_usd": cost, "input_tokens": 100,
                                                                 "output_tokens": 10},
            "soft": soft or {"uses_memory": "n/a", "delivery_correct": "n/a"}, "error": error,
            "events": [{"step": s, "latency_ms": ms} for s, ms in events], "answer": "x", "product_ids": []}


def test_percentiles_small_inputs():
    assert percentile([], 50) is None and percentile([5.0], 95) == 5.0
    assert percentile([1.0, 2.0, 3.0, 4.0], 50) == 2.5


def test_summary_router_exact_and_partial():
    rows = [row(), row(sid="S2", intents=["catalog_search", "logistics_check"]), row(sid="S3", intents=["faq"])]
    a = summarise(rows, CRAWL)["agent"]
    assert round(a["router_exact_pct"], 1) == 33.3 and round(a["router_partial_pct"], 1) == 66.7


def test_summary_zero_violation_pct_per_system():
    rows = [row(), row(sid="S2", issues=["invented_price"]), row(sid="S3", error="boom"),
            row(system="baseline"), row(system="baseline", sid="S2", issues=["forbidden_allergen", "invented_price"])]
    m = summarise(rows, CRAWL)["per_system"]
    assert round(m["agent"]["zero_violation_pct"], 1) == 33.3 and m["agent"]["error_turns"] == 1
    assert m["baseline"]["zero_violation_pct"] == 50.0
    assert m["baseline"]["issues_by_kind"] == {"forbidden_allergen": 1, "invented_price": 1}


def test_summary_counts_the_answers_the_allergen_check_could_read():
    rows = [{**row(), "checked_products": ["a"], "allergen_check_applied": True},
            {**row(sid="S2"), "checked_products": ["b"], "allergen_check_applied": False},
            {**row(system="baseline"), "checked_products": [], "allergen_check_applied": False},
            {**row(system="baseline", sid="S2"), "checked_products": [], "allergen_check_applied": False}]
    m = summarise(rows, CRAWL)["per_system"]
    assert m["agent"]["answers_naming_catalog_products"] == 2 and m["agent"]["allergen_checked_answers"] == 1
    assert m["baseline"]["answers_naming_catalog_products"] == 0 and m["baseline"]["allergen_checked_answers"] == 0


def test_summary_cag_saved_time():
    rows = [row(sid="F1", tags=["faq"], metrics={"cag_hit": 0.0}, wall=3000.0, cost=0.003),
            row(sid="F2", tags=["faq"], metrics={"cag_hit": 1.0}, wall=500.0, cost=0.001),
            row(sid="F3", tags=["faq"], metrics={"cag_hit": 1.0}, wall=700.0, cost=0.001)]
    cag = summarise(rows, CRAWL)["agent"]["cag"]
    assert round(cag["hit_rate"], 3) == 0.667 and cag["saved_ms"] == 2400.0 and round(cag["saved_usd"], 4) == 0.002


def test_summary_latency_and_crawl():
    rows = [row(events=[("route", 800), ("synthesise", 1200)]), row(sid="S2", events=[("route", 1000)])]
    m = summarise(rows, CRAWL)
    assert m["agent"]["latency_ms"]["route"]["p50"] == 900.0
    assert m["crawl"]["products"] == {"attempted": 10, "succeeded": 9, "success_pct": 90.0}


def test_summary_keeps_a_previous_retrieval_ablation():
    m = summarise([row()], CRAWL, previous={"retrieval_ablation": {"text": {"recall_at_5": 0.5}}})
    assert m["retrieval_ablation"] == {"text": {"recall_at_5": 0.5}}


def test_charts_are_written(tmp_path):
    from eval.charts import make_charts
    rows = [row(events=[("route", 800)]), row(system="baseline", issues=["invented_price"])]
    m = summarise(rows, CRAWL, previous={"retrieval_ablation": {"text": {"recall_at_5": 0.5, "mrr": 0.4}}})
    names = sorted(p.name for p in make_charts(m, rows, tmp_path))
    assert names == ["baseline_vs_agent.png", "cost_per_turn.png", "issues_by_kind.png", "latency_by_stage.png",
                     "retrieval_ablation.png"]


def test_comparison_chart_shows_na_when_the_allergen_check_read_nothing():
    from eval.charts import comparison_values
    per = {"baseline": {"no_forbidden_allergen_pct": 100.0, "allergen_checked_answers": 0},
           "agent": {"no_forbidden_allergen_pct": 100.0, "allergen_checked_answers": 6}}
    labels, values = comparison_values(per)
    i = labels.index("no forbidden\nallergen")
    assert values["baseline"][i] is None and values["agent"][i] == 100.0
