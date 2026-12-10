"""Phase 5 runner: crashes become rows, nothing is spent without --yes, real data is never touched."""
import json

from eval import run_eval
from eval.judge import SoftVerdict
from eval.scenarios import Scenario


def sc(i, **kw):
    return Scenario(id=f"S{i:02d}", user_id="u001", recipient="wife", turns=["a cake for my wife"],
                    expected_intents=["catalog_search"], forbidden_allergens=["nuts"], **kw)


def turn(answer="Here is a cake.", ids=()):
    return {"answer": answer, "product_ids": list(ids), "intents": ["catalog_search"], "metrics": {},
            "events": [], "wall_ms": 10.0, "usage": {"cost_usd": 0.0}}


def test_runner_records_a_crashing_turn(tmp_path):
    def agent(s, run_id):
        if s.id == "S02":
            raise RuntimeError("LLM timeout")
        return turn()

    out = tmp_path / "rows.jsonl"
    rows = run_eval.run([sc(1), sc(2), sc(3)], ["agent"], out, agent_fn=agent, judge_fn=lambda s, a: SoftVerdict(),
                        catalog={}, run_id="t")
    assert [r["scenario_id"] for r in rows] == ["S01", "S02", "S03"]
    assert rows[1]["error"] == "RuntimeError: LLM timeout" and rows[2]["error"] is None
    assert len(out.read_text(encoding="utf-8").splitlines()) == 3


def test_runner_judges_both_systems_the_same_way(tmp_path):
    cat = {"nut": {"id": "nut", "name": "Chocolate Almond Delight Cake", "price_lkr": 5200.0, "allergens": ["nuts"]}}
    rows = run_eval.run([sc(1)], ["agent", "baseline"], tmp_path / "r.jsonl",
                        agent_fn=lambda s, r: turn(ids=["nut"]),
                        baseline_fn=lambda s: turn("The Chocolate Almond Delight Cake is lovely."),
                        judge_fn=lambda s, a: SoftVerdict(), catalog=cat, run_id="t")
    assert [r["system"] for r in rows] == ["agent", "baseline"]
    assert all([i["kind"] for i in r["issues"]] == ["forbidden_allergen"] for r in rows)


def test_judged_row_records_the_products_the_checks_read(tmp_path):
    cat = {"nut": {"id": "nut", "name": "Chocolate Almond Delight Cake", "price_lkr": 5200.0, "allergens": ["nuts"]}}
    rows = run_eval.run([sc(1), sc(2, tags=[])], ["agent", "baseline"], tmp_path / "r.jsonl",
                        agent_fn=lambda s, r: turn(ids=["nut"]), baseline_fn=lambda s: turn("Any cake is fine."),
                        judge_fn=lambda s, a: SoftVerdict(), catalog=cat, run_id="t")
    agent, baseline = rows[0], rows[1]
    assert agent["checked_products"] == ["nut"] and agent["allergen_check_applied"] is True
    assert baseline["checked_products"] == [] and baseline["allergen_check_applied"] is False


def test_a_subset_run_keeps_the_full_report(tmp_path, monkeypatch):
    import eval.baseline
    monkeypatch.setattr(eval.baseline, "NaiveBaseline", lambda: None)
    monkeypatch.setattr(run_eval, "baseline_turn_fn", lambda b: (lambda s: turn()))
    real_run = run_eval.run
    monkeypatch.setattr(run_eval, "run", lambda *a, **k: real_run(*a, **{**k, "judge_fn": lambda s, x: SoftVerdict()}))
    for name, path in [("PROJECT_ROOT", tmp_path), ("RUNS_DIR", tmp_path / "runs"),
                       ("METRICS_PATH", tmp_path / "metrics.json"), ("FIGURES_DIR", tmp_path / "figures")]:
        monkeypatch.setattr(run_eval, name, path)
    assert run_eval.main(["--only", "S01", "--systems", "baseline", "--yes"]) == 0
    rows, meta = run_eval.read_rows(next((tmp_path / "runs").glob("*.jsonl")))
    assert len(rows) == 1 and meta["scenarios"] == 1
    assert not (tmp_path / "metrics.json").exists() and not (tmp_path / "figures").exists()


def test_runner_needs_yes_before_spending(monkeypatch, capsys):
    def boom(*a, **k):
        raise AssertionError("must not build the agent without --yes")

    monkeypatch.setattr(run_eval, "eval_orchestrator", boom)
    assert run_eval.main(["--only", "S01"]) == 0
    assert "--yes" in capsys.readouterr().out


def test_eval_orchestrator_never_uses_the_real_profile_file(tmp_path):
    orch = run_eval.eval_orchestrator(tmp_path, reset_cag=lambda: None)
    try:
        assert orch.store.path.parent == tmp_path
        assert orch.faq.cag.collection == run_eval.EVAL_CAG
        seeds = json.loads((run_eval.PROJECT_ROOT / "data" / "seed_profiles.json").read_text(encoding="utf-8"))
        assert set(orch.store.load()) == set(seeds)
    finally:
        orch.close()


def test_rescore_reads_the_run_details_from_the_rows_file(tmp_path, monkeypatch):
    rows_file = tmp_path / "run.jsonl"
    rows = run_eval.run([sc(1)], ["agent"], rows_file, agent_fn=lambda s, r: turn(),
                        judge_fn=lambda s, a: SoftVerdict(), catalog={}, run_id="t")
    run_eval.append_meta(rows_file, {"run_id": "t", "total_cost_usd": 0.01})
    monkeypatch.setattr(run_eval, "METRICS_PATH", tmp_path / "metrics.json")
    monkeypatch.setattr(run_eval, "FIGURES_DIR", tmp_path / "figures")
    monkeypatch.setattr(run_eval, "PROJECT_ROOT", tmp_path)
    m = run_eval.rescore(rows_file)
    assert m["run"]["run_id"] == "t" and m["run"]["total_cost_usd"] == 0.01 and m["run"]["rescored"] is True
    assert m["per_system"]["agent"]["turns"] == len(rows) == 1


def test_rescore_saves_the_new_judgement_back_to_the_rows_file(tmp_path, monkeypatch):
    rows_file = tmp_path / "run.jsonl"
    run_eval.run([sc(1)], ["agent"], rows_file, agent_fn=lambda s, r: turn(),
                 judge_fn=lambda s, a: SoftVerdict(), catalog={}, run_id="t")
    run_eval.append_meta(rows_file, {"run_id": "t", "total_cost_usd": 0.01})
    old, _ = run_eval.read_rows(rows_file)
    stale = [{**old[0], "issues": [{"kind": "invented_price", "detail": "from an older judge"}]}]
    rows_file.write_text(json.dumps(stale[0]) + "\n", encoding="utf-8")
    run_eval.append_meta(rows_file, {"run_id": "t", "total_cost_usd": 0.01})
    monkeypatch.setattr(run_eval, "METRICS_PATH", tmp_path / "metrics.json")
    monkeypatch.setattr(run_eval, "FIGURES_DIR", tmp_path / "figures")
    monkeypatch.setattr(run_eval, "PROJECT_ROOT", tmp_path)
    run_eval.rescore(rows_file)
    saved, meta = run_eval.read_rows(rows_file)
    assert saved[0]["issues"] == old[0]["issues"]  # the stale issue is gone from the file, not only from metrics
    assert meta["run_id"] == "t" and meta["total_cost_usd"] == 0.01


def test_reset_eval_cag_leaves_it_empty():
    from qdrant_client import QdrantClient, models
    from concierge.memory.vector_store import CAG
    c = QdrantClient(location=":memory:")
    vec = {"text": models.VectorParams(size=3, distance=models.Distance.COSINE)}
    c.create_collection(CAG, vectors_config=vec)
    c.create_collection(run_eval.EVAL_CAG, vectors_config=vec)
    c.upsert(run_eval.EVAL_CAG, points=[models.PointStruct(id=1, vector={"text": [1.0, 0.0, 0.0]}, payload={})])

    real_delete = c.delete_collection
    c.delete_collection = lambda name: real_delete(name) and False or True  # deletes, as local mode reports
    original = c.create_collection

    def create_keeping_old_points(name, vectors_config):  # local mode on Windows brings the old points back
        original(name, vectors_config=vectors_config)
        c.upsert(name, points=[models.PointStruct(id=1, vector={"text": [1.0, 0.0, 0.0]}, payload={})])
    c.create_collection = create_keeping_old_points

    run_eval.reset_eval_cag(client=c)
    assert c.count(run_eval.EVAL_CAG).count == 0 and c.count(CAG).count == 0
