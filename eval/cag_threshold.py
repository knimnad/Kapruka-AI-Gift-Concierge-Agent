"""CAG threshold check: cosine of labelled FAQ question pairs (same meaning / different meaning), local model, free.

Usage:
  python eval/cag_threshold.py

A cached answer is reused when a new question scores >= `cag.threshold` against a cached question (same embedding
model, `passage` on both sides, CLAUDE.md §4). A wrong hit gives the customer another question's answer, so the
threshold must stay above every "different meaning" pair.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

if __package__ in (None, ""):  # `python eval/cag_threshold.py`: make the project root importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

PAIRS_PATH = Path(__file__).resolve().parent / "cag_pairs.json"
THRESHOLDS = [0.75, 0.80, 0.85, 0.88, 0.90, 0.92, 0.95]


def sweep(scored: list[tuple[float, bool]], thresholds: list[float]) -> list[dict]:
    """Per threshold: right hits (same meaning, score >= t) and wrong hits (different meaning, score >= t)."""
    same = sum(1 for _, s in scored if s)
    return [{"threshold": t, "right_hits": sum(1 for c, s in scored if s and c >= t), "same_pairs": same,
             "wrong_hits": sum(1 for c, s in scored if not s and c >= t), "different_pairs": len(scored) - same}
            for t in thresholds]


def score_pairs(pairs: list[dict]) -> list[tuple[float, bool, str, str]]:
    from concierge.llm.client import embed
    qs = sorted({p[k] for p in pairs for k in ("a", "b")})
    v = np.asarray(embed(qs, "passage"), dtype=float)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    at = {q: i for i, q in enumerate(qs)}
    return [(float(v[at[p["a"]]] @ v[at[p["b"]]]), bool(p["same"]), p["a"], p["b"]) for p in pairs]


def main() -> int:
    from concierge.config import get_settings
    rows = score_pairs(json.loads(PAIRS_PATH.read_text(encoding="utf-8")))
    worst_wrong = max(c for c, s, *_ in rows if not s)
    print(f"current cag.threshold: {get_settings().cag.threshold}; highest different-meaning pair: {worst_wrong:.3f}")
    for r in sweep([(c, s) for c, s, *_ in rows], THRESHOLDS):
        print(f"  {r['threshold']:.2f}: right hits {r['right_hits']}/{r['same_pairs']}, "
              f"wrong hits {r['wrong_hits']}/{r['different_pairs']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
