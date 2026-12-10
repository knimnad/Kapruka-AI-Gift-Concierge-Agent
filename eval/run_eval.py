"""Phase 5 evaluation runner (CLAUDE.md §7 Phase 5, design 2026-12-10).

Runs the full agent and the naive baseline on every scenario, judges both the same way, saves one JSON row per judged
turn to reports/eval_runs/<run>.jsonl, then writes reports/metrics.json and the charts in reports/figures/.

Usage:
  python eval/run_eval.py                      # prints the cost estimate, spends nothing
  python eval/run_eval.py --yes                # the real run (paid)
  python eval/run_eval.py --only S01,S19 --yes # a cheap subset: rows only, metrics and charts stay
  python eval/run_eval.py --rescore reports/eval_runs/<run>.jsonl   # rebuild metrics + charts, no LLM calls

The eval never touches real data: profiles, fact embeddings and sessions live in a temp folder, and the FAQ cache
uses its own Qdrant collection (`cag_cache_eval`, emptied at the start).
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

if __package__ in (None, ""):  # `python eval/run_eval.py`: make the project root importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from loguru import logger  # noqa: E402

from concierge.config import PROJECT_ROOT, get_settings  # noqa: E402
from concierge.llm.client import usage_tracker  # noqa: E402
from eval.judge import checked_products, code_checks, load_catalog, profile_facts, soft_judge  # noqa: E402
from eval.metrics import summarise  # noqa: E402
from eval.scenarios import Scenario, load_scenarios  # noqa: E402

EVAL_CAG = "cag_cache_eval"
RUNS_DIR = PROJECT_ROOT / "reports" / "eval_runs"
METRICS_PATH = PROJECT_ROOT / "reports" / "metrics.json"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
CRAWL_REPORT = PROJECT_ROOT / "data" / "crawl_report.json"
META_KEY = "_meta"  # the last line of a rows file: the run's details (models, cost), so a rescore needs nothing else
# Per judged turn, from the LangFuse medians of 2026-12-10 (critic on claude-haiku-5.5); a set-up turn costs the same.
EST_USD = {"agent": 0.0019, "baseline": 0.0001, "judge": 0.0006}

TurnFn = Callable[[Scenario, str], dict]


# ---------- isolated agent ----------

def reset_eval_cag(client=None) -> None:
    """Recreate the eval FAQ cache empty, with the real cache's vector config.

    Local Qdrant on Windows can bring a deleted collection's points back when it is created again, so every point is
    also deleted and the count is checked."""
    from qdrant_client import models

    from concierge.memory.vector_store import CAG, get_qdrant
    client = client or get_qdrant()
    vectors = client.get_collection(CAG).config.params.vectors
    if client.collection_exists(EVAL_CAG):
        client.delete_collection(EVAL_CAG)
    client.create_collection(EVAL_CAG, vectors_config=vectors)
    client.delete(EVAL_CAG, points_selector=models.FilterSelector(filter=models.Filter()))
    left = client.count(EVAL_CAG).count
    if left:
        raise RuntimeError(f"the eval FAQ cache still holds {left} entries")


def _seed_profiles() -> dict:
    from concierge.memory.semantic import UserProfile
    seeds = json.loads((PROJECT_ROOT / "data" / "seed_profiles.json").read_text(encoding="utf-8"))
    return {u: UserProfile.model_validate(p) for u, p in seeds.items()}


def eval_orchestrator(work: Path, reset_cag: Callable[[], None] = reset_eval_cag):
    """The real agent on copies: seeded profiles and fact cache in `work`, sessions in `work`, its own CAG."""
    from concierge.agents.catalog_agent import CatalogAgent
    from concierge.agents.direct_agent import DirectAgent
    from concierge.agents.faq_agent import FaqAgent
    from concierge.agents.logistics_agent import LogisticsAgent
    from concierge.agents.router import Router
    from concierge.agents.synthesiser import Synthesiser
    from concierge.memory.distill import Distiller
    from concierge.memory.fact_embeddings import FactEmbeddingCache
    from concierge.memory.recall import Recall
    from concierge.memory.semantic import ProfileStore
    from concierge.memory.short_term import ShortTermMemory
    from concierge.orchestrator import Orchestrator
    from concierge.tools.cag_cache import CagCache

    reset_cag()
    store = ProfileStore(work / "recipient_profiles.json")
    store.replace_all(_seed_profiles())
    cache = FactEmbeddingCache(work / "profile_embeddings.json")
    cache.sync(store.load())
    sessions = work / "sessions"
    sessions.mkdir(exist_ok=True)
    return Orchestrator(store=store, recall=Recall(store, cache), router=Router(), catalog=CatalogAgent(),
                        logistics=LogisticsAgent(), faq=FaqAgent(cag=CagCache(collection=EVAL_CAG)),
                        direct=DirectAgent(), synthesiser=Synthesiser(), distiller=Distiller(store, cache),
                        st_factory=lambda sid: ShortTermMemory(sid, sessions_dir=sessions))


def _usage_since(before: dict) -> dict:
    after = usage_tracker.totals()
    return {k: round(after.get(k, 0) - before.get(k, 0), 6) for k in after}


def agent_turn_fn(orch) -> TurnFn:
    seeds = _seed_profiles()

    def run_one(sc: Scenario, run_id: str) -> dict:
        orch.store.replace_all(seeds)  # every scenario starts from the seeded profiles
        orch.recall.cache.sync(orch.store.load())
        session = f"eval-{run_id}-{sc.id}"
        for msg in sc.turns[:-1]:
            orch.run_turn(sc.user_id, session, msg, tags=["eval", "setup"])
            orch.wait_for_background()
        before, t0 = usage_tracker.totals(), time.perf_counter()
        r = orch.run_turn(sc.user_id, session, sc.message, tags=["eval", sc.id])
        wall = (time.perf_counter() - t0) * 1000
        orch.wait_for_background()  # Distill's cost belongs to this turn; its time does not (it runs after the reply)
        return {"answer": r.answer, "product_ids": [p.id for p in r.products], "intents": list(r.route.intents),
                "metrics": r.metrics, "events": [{"step": e.step, "latency_ms": e.latency_ms} for e in r.events],
                "wall_ms": round(wall, 1), "usage": _usage_since(before), "trace_url": r.trace_url}
    return run_one


def baseline_turn_fn(baseline) -> Callable[[Scenario], dict]:
    def run_one(sc: Scenario) -> dict:
        history: list[tuple[str, str]] = []
        for msg in sc.turns[:-1]:
            history.append((msg, baseline.run(history, msg)))
        before, t0 = usage_tracker.totals(), time.perf_counter()
        answer = baseline.run(history, sc.message)
        return {"answer": answer, "product_ids": [], "intents": [], "metrics": {}, "events": [],
                "wall_ms": round((time.perf_counter() - t0) * 1000, 1), "usage": _usage_since(before)}
    return run_one


# ---------- the run ----------

def judge_row(row: dict, sc: Scenario, catalog: dict[str, dict]) -> dict:
    issues = code_checks(row["answer"], row["product_ids"], sc, profile_facts(sc.user_id, sc.recipient), catalog,
                         sc.message)
    checked = checked_products(row["answer"], row["product_ids"], catalog, sc.message)
    return {**row, "issues": [i.model_dump() for i in issues], "checked_products": checked,
            "allergen_check_applied": bool(sc.forbidden_allergens and checked)}  # the base of the allergen figure


def run(scenarios: list[Scenario], systems: list[str], out_path: Path, *, agent_fn: TurnFn | None = None,
        baseline_fn: Callable[[Scenario], dict] | None = None, judge_fn=soft_judge,
        catalog: dict[str, dict] | None = None, run_id: str = "run") -> list[dict]:
    """One judged row per scenario and system, appended to `out_path` as it goes. A crash is a row with `error`."""
    catalog = load_catalog() if catalog is None else catalog
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for sc in scenarios:
        for system in systems:
            base = {"run_id": run_id, "system": system, "scenario_id": sc.id, "user_id": sc.user_id,
                    "recipient": sc.recipient, "message": sc.message, "tags": sc.tags,
                    "expected_intents": sc.expected_intents, "error": None}
            try:
                turn = agent_fn(sc, run_id) if system == "agent" else baseline_fn(sc)
                row = judge_row({**base, **turn}, sc, catalog)
                row["soft"] = judge_fn(sc, row["answer"]).model_dump()
            except Exception as exc:  # recorded and counted as a failed turn; the run goes on
                logger.error("{} {} failed: {}", system, sc.id, exc)
                row = {**base, "answer": "", "product_ids": [], "intents": [], "metrics": {}, "events": [],
                       "wall_ms": 0.0, "usage": {}, "issues": [], "soft": {}, "error": f"{type(exc).__name__}: {exc}"}
            rows.append(row)
            with out_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
            logger.info("{} {}: {} issue(s){}", system, sc.id, len(row["issues"]),
                        f" ERROR {row['error']}" if row["error"] else "")
    return rows


def estimate(scenarios: list[Scenario], systems: list[str]) -> float:
    turns = sum(len(s.turns) for s in scenarios)
    judged = sum(1 for s in scenarios if s.memory_facts or s.expected_feasible is not None) * len(systems)
    return sum(EST_USD[s] * turns for s in systems) + EST_USD["judge"] * judged


def write_outputs(rows: list[dict], meta: dict) -> dict:
    from eval.charts import make_charts
    crawl = json.loads(CRAWL_REPORT.read_text(encoding="utf-8"))
    previous = json.loads(METRICS_PATH.read_text(encoding="utf-8")) if METRICS_PATH.exists() else None
    metrics = {"run": meta, **summarise(rows, crawl, previous)}
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    make_charts(metrics, rows, FIGURES_DIR)
    return metrics


def append_meta(path: Path, meta: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({META_KEY: meta}, ensure_ascii=False, default=str) + "\n")


def save_rows(path: Path, rows: list[dict], meta: dict) -> None:
    """Rewrite a rows file (rows, then the meta line) through a temp file, so a crash never leaves half a file."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    lines = [json.dumps(r, ensure_ascii=False, default=str) for r in rows]
    if meta:
        lines.append(json.dumps({META_KEY: meta}, ensure_ascii=False, default=str))
    tmp.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    tmp.replace(path)


def read_rows(path: Path) -> tuple[list[dict], dict]:
    rows, meta = [], {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            obj = json.loads(line)
            if META_KEY in obj:
                meta = obj[META_KEY]
            else:
                rows.append(obj)
    return rows, meta


def rescore(path: Path) -> dict:
    """Re-run the free code checks on saved rows and rebuild metrics + charts (no LLM call)."""
    by_id = {s.id: s for s in load_scenarios()}
    catalog = load_catalog()
    path = path.resolve()
    rows, meta = read_rows(path)
    rows = [judge_row(r, by_id[r["scenario_id"]], catalog) if not r.get("error") else r for r in rows]
    save_rows(path, rows, meta)  # the file and metrics.json must tell the same story
    return write_outputs(rows, {**meta, "rows_file": path.relative_to(PROJECT_ROOT).as_posix(), "rescored": True})


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Phase 5 evaluation runner")
    ap.add_argument("--only", help="comma-separated scenario ids")
    ap.add_argument("--systems", default="agent,baseline")
    ap.add_argument("--yes", action="store_true", help="spend: run the paid LLM calls")
    ap.add_argument("--rescore", type=Path, help="rebuild metrics + charts from a saved rows file")
    args = ap.parse_args(argv)
    if args.rescore:
        rescore(args.rescore)
        print(f"metrics rebuilt from {args.rescore} -> {METRICS_PATH}")
        return 0
    scenarios = load_scenarios()
    if args.only:
        wanted = set(args.only.split(","))
        scenarios = [s for s in scenarios if s.id in wanted]
    systems = [s for s in args.systems.split(",") if s]
    cost = estimate(scenarios, systems)
    env = get_settings().env
    print(f"{len(scenarios)} scenario(s), systems {systems}: estimated cost ${cost:.3f} "
          f"(agent {env.llm_model}, critic {env.critic_model or env.llm_model})")
    if not args.yes:
        print("Nothing spent. Add --yes to run.")
        return 0
    from eval.baseline import NaiveBaseline
    run_id = datetime.now(ZoneInfo("Asia/Colombo")).strftime("%Y%m%d-%H%M")
    out = RUNS_DIR / f"{run_id}.jsonl"
    usage_tracker.reset()
    with tempfile.TemporaryDirectory(prefix="kapruka_eval_") as tmp:
        orch = eval_orchestrator(Path(tmp)) if "agent" in systems else None
        try:
            rows = run(scenarios, systems, out, agent_fn=agent_turn_fn(orch) if orch else None,
                       baseline_fn=baseline_turn_fn(NaiveBaseline()), run_id=run_id)
        finally:
            if orch:
                orch.close()
            from concierge.memory.vector_store import close_qdrant
            close_qdrant()
    spent = usage_tracker.totals()
    meta = {"run_id": run_id, "rows_file": out.relative_to(PROJECT_ROOT).as_posix(), "scenarios": len(scenarios),
            "systems": systems, "llm_model": env.llm_model, "critic_model": env.critic_model or env.llm_model,
            "total_cost_usd": round(spent.get("cost_usd", 0.0), 4), "by_call": usage_tracker.by_name()}
    append_meta(out, meta)
    print(f"done: {len(rows)} rows -> {out}; total cost ${meta['total_cost_usd']:.4f}")
    if args.only:  # a subset must not replace the full run's metrics and charts
        print(f"subset run: metrics and charts left as they were (rebuild from this file with --rescore {out})")
        return 0
    write_outputs(rows, meta)
    print(f"metrics -> {METRICS_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
