"""CAG threshold sweep: pure counting over scored pairs (no model)."""
import json

from eval.cag_threshold import PAIRS_PATH, sweep


def test_sweep_counts_right_and_wrong_hits():
    scored = [(0.95, True), (0.80, True), (0.87, False), (0.60, False)]
    out = {r["threshold"]: r for r in sweep(scored, [0.85, 0.90])}
    assert (out[0.85]["right_hits"], out[0.85]["wrong_hits"]) == (1, 1)
    assert (out[0.90]["right_hits"], out[0.90]["wrong_hits"]) == (1, 0)
    assert out[0.90]["same_pairs"] == 2 and out[0.90]["different_pairs"] == 2


def test_the_pair_set_has_both_kinds():
    pairs = json.loads(PAIRS_PATH.read_text(encoding="utf-8"))
    assert sum(p["same"] for p in pairs) >= 15 and sum(not p["same"] for p in pairs) >= 15
