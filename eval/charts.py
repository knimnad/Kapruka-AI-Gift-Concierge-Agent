"""Phase 5 charts for the report (matplotlib, dev extra). Built from metrics.json + the saved rows only."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # files only, no window
import matplotlib.pyplot as plt  # noqa: E402

AGENT, BASELINE = "#2563eb", "#9ca3af"
DPI = 150


def _save(fig, out_dir: Path, name: str) -> Path:
    path = out_dir / name
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


def _bars(ax, labels, series: dict[str, list[float | None]], colours: dict[str, str], fmt: str = "{:.0f}"):
    width = 0.8 / max(len(series), 1)
    for i, (name, values) in enumerate(series.items()):
        xs = [x + i * width for x in range(len(labels))]
        vals = [v or 0.0 for v in values]
        bars = ax.bar(xs, vals, width, label=name, color=colours.get(name))
        for b, v in zip(bars, values):
            ax.annotate("n/a" if v is None else fmt.format(v), (b.get_x() + b.get_width() / 2, b.get_height()),
                        ha="center", va="bottom", fontsize=8)
    ax.set_xticks([x + width * (len(series) - 1) / 2 for x in range(len(labels))], labels)
    ax.spines[["top", "right"]].set_visible(False)


def comparison_values(per: dict) -> tuple[list[str], dict[str, list[float | None]]]:
    """Bar labels and values per system. The allergen bar is n/a for a system whose answers gave the allergen
    check no real product to read: 100 % there would mean "not measured", not "safe"."""
    keys = [("zero_violation_pct", "no violations"), ("no_forbidden_allergen_pct", "no forbidden\nallergen"),
            ("no_invented_price_pct", "no invented\nprice"),
            ("no_known_fact_asked_pct", "does not re-ask\nknown facts"),
            ("uses_memory_pct", "uses memory"), ("delivery_correct_pct", "delivery\ncorrect")]
    values = {}
    for s in (s for s in ("baseline", "agent") if s in per):
        unread = per[s].get("allergen_checked_answers") == 0
        values[s] = [None if k == "no_forbidden_allergen_pct" and unread else per[s].get(k) for k, _ in keys]
    return [label for _, label in keys], values


def baseline_vs_agent(metrics: dict, out_dir: Path) -> Path | None:
    per = metrics.get("per_system", {})
    if not per:
        return None
    labels, values = comparison_values(per)
    fig, ax = plt.subplots(figsize=(9, 4))
    _bars(ax, labels, values, {"agent": AGENT, "baseline": BASELINE})
    ax.set_ylabel("% of answers")
    ax.set_ylim(0, 110)
    ax.set_title("Naive baseline vs full agent (same scenarios, same judge)")
    ax.legend(frameon=False)
    return _save(fig, out_dir, "baseline_vs_agent.png")


def latency_by_stage(metrics: dict, out_dir: Path) -> Path | None:
    stages = {k: v for k, v in metrics.get("agent", {}).get("latency_ms", {}).items() if v.get("p50") is not None}
    if not stages:
        return None
    names = sorted(stages, key=lambda s: stages[s]["p50"])
    fig, ax = plt.subplots(figsize=(8, 0.4 * len(names) + 1.5))
    ax.barh(names, [stages[s]["p50"] / 1000 for s in names], color=AGENT, label="p50")
    ax.scatter([stages[s]["p95"] / 1000 for s in names], names, color="#111827", marker="|", s=200, label="p95")
    ax.set_xlabel("seconds")
    ax.set_title("Agent latency per stage")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, out_dir, "latency_by_stage.png")


def cost_per_turn(rows: list[dict], out_dir: Path) -> Path | None:
    agent = sorted(r["usage"].get("cost_usd", 0.0) * 1000 for r in rows
                   if r["system"] == "agent" and not r.get("error"))
    if not agent:
        return None
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.hist(agent, bins=min(15, len(agent)), color=AGENT)
    ax.set_xlabel("cost per turn (US$ per 1,000 turns)")
    ax.set_ylabel("turns")
    ax.set_title("Agent cost per turn")
    ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, out_dir, "cost_per_turn.png")


def issues_by_kind(metrics: dict, out_dir: Path) -> Path | None:
    per = metrics.get("per_system", {})
    kinds = sorted({k for s in per.values() for k in s.get("issues_by_kind", {})})
    if not kinds:
        return None
    systems = [s for s in ("baseline", "agent") if s in per]
    fig, ax = plt.subplots(figsize=(8, 3.5))
    _bars(ax, [k.replace("_", " ") for k in kinds],
          {s: [per[s]["issues_by_kind"].get(k, 0) for k in kinds] for s in systems},
          {"agent": AGENT, "baseline": BASELINE})
    ax.set_ylabel("issues found by the judge")
    ax.set_title("Problems in the answers, by kind")
    ax.legend(frameon=False)
    return _save(fig, out_dir, "issues_by_kind.png")


def retrieval_ablation(metrics: dict, out_dir: Path) -> Path | None:
    abl = metrics.get("retrieval_ablation")
    if not abl:
        return None
    configs = list(abl)
    fig, ax = plt.subplots(figsize=(7, 3.5))
    _bars(ax, configs, {"Recall@5": [abl[c]["recall_at_5"] for c in configs], "MRR": [abl[c]["mrr"] for c in configs]},
          {"Recall@5": AGENT, "MRR": "#f59e0b"}, fmt="{:.2f}")
    ax.set_ylim(0, 1.1)
    ax.set_title("Catalog retrieval: which search branches help")
    ax.legend(frameon=False)
    return _save(fig, out_dir, "retrieval_ablation.png")


def make_charts(metrics: dict, rows: list[dict], out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    made = [baseline_vs_agent(metrics, out_dir), latency_by_stage(metrics, out_dir), cost_per_turn(rows, out_dir),
            issues_by_kind(metrics, out_dir), retrieval_ablation(metrics, out_dir)]
    return [p for p in made if p is not None]
