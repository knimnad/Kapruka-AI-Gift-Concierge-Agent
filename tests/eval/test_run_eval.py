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
