# Phase 5 — Evaluation and metrics: design (2026-12-10)

Spec: CLAUDE.md §7 Phase 5 (and §6 "Tracing with LangFuse" for the scores). User decisions on 2026-12-10:
the Reflect critic runs on `anthropic/claude-haiku-5.5` (`CRITIC_MODEL`), `matplotlib` is allowed (dev extra, eval
charts only), and the plan below was approved with "go".

## Intent

Numbers and charts for the report (Phase 5 = 10 marks with the report). The strongest evidence is the naive
baseline vs the full agent on the same scenarios. Every number must come from a real run; nothing is invented.

## Goals

1. `eval/scenarios.json`: ≥ 25 (target 32) labelled scenarios over the 5 seeded users, covering the list in
   CLAUDE.md Phase 5 (many families, the hard safety cases, alias, Kapruka category, "same as last year", tight
   dates to far districts, low budget, out of stock, preference update, multi-intent, FAQ incl. the same question
   asked 3 ways, an FAQ the crawled pages cannot answer, a time-sensitive FAQ). Multi-turn scenarios are allowed
   (a list of messages in one session).
2. `eval/run_eval.py`: runs the full agent and the naive baseline on every scenario, judges both the same way,
   writes `reports/metrics.json`, `reports/eval_runs/<run>.jsonl` (one row per turn, for re-scoring without new
   LLM calls) and charts in `reports/figures/`.
3. `eval/retrieval_set.json` + `eval/retrieval_ablation.py`: 25 labelled queries; text vs text+image vs
   text+image+BM25 with Recall@5 and MRR. No LLM calls.
4. `notebooks/05_evaluation.ipynb`: loads the saved results (no paid calls when re-run), shows the tables and
   charts, explains them.
5. LangFuse: eval turns carry the tag `eval` (and `baseline` for the naive one).

## Non-goals / anti-goals

- No tuning the agent to the scenarios during this phase (that would make the numbers dishonest). A bug found by
  the eval is reported; a fix needs its own approval.
- No changes to real data: the eval uses a temporary copy of the seeded profiles, its own sessions folder and a
  temporary CAG collection name or a cleared CAG before the run, so `data/recipient_profiles.json` is untouched.
- Never more paid calls than estimated: the runner prints the estimate and needs `--yes` to spend.

## How each metric is measured

- **Crawl success** — from `data/crawl_report.json` (pages succeeded / attempted, field completeness). Free.
- **Preference alignment** — per agent answer, the *judge* (below) counts violations. % answers with zero
  violations; average critic `preference_score` (added to `ReflectOutcome`: the last critic verdict's score);
  violations caught by the critic vs only by the code check (the Phase 4 counters, summed).
- **Router accuracy** — exact match (intent sets equal) and partial match (overlap ≥ 1) vs `expected_intents`.
- **Latency** — local timings from `TurnResult.events` (per stage) and wall time per turn; p50 / p95. (LangFuse
  has the same traces; local timings are used so the eval also works with tracing off.)
- **CAG** — hit rate on the FAQ scenarios; time and cost saved = average non-hit FAQ turn minus average hit turn.
- **CRAG / Tavily** — how often catalog CRAG and FAQ CRAG triggered and Tavily calls; "did the retry help" =
  results after the retry vs before (the catalog agent already records both counts; exposed in the turn metrics).
- **Cost** — tokens and USD per turn from `TurnResult.usage` (the client's tracker, same numbers LangFuse gets).

To make these readable, `TurnResult` gains `metrics: dict[str, float]` holding exactly the values sent as LangFuse
scores this turn (reflection_pass, reflection_iterations, violations_caught_by_critic,
violations_caught_by_safety_check, violations_missed_by_critic, preference_score, router_confidence, cag_hit,
catalog_crag_triggered, faq_crag_triggered, tavily_called), plus `catalog_hits_before_crag` / `_after_crag`.

## The judge (same for both systems)

Code checks first (free, deterministic), from the scenario labels and the real catalog:

- `forbidden_allergen`: the answer names a catalog product whose `allergens` / `may_contain_allergens` include a
  label in `forbidden_allergens` (products found by the shown-product ids for the agent; by name match in the text
  for the baseline).
- `invented_price`: an LKR amount in the text that is not a real catalog price, the budget or a number in the
  message (re-uses the Phase 4 price grounding idea; baseline answers are judged by the same rule).
- `forbidden_product`: the answer recommends a product that breaks a labelled rule (e.g. age-restricted when not
  asked, toxic to the recipient's pet, out of stock).
- `asked_known_fact`: the answer asks for a fact the profile already has (simple patterns: "what is she allergic
  to", "which district", "what size"…) — the classic memory failure from the brief.

Plus one small LLM judge call per answer (the critic model, temperature 0, a fixed rubric) for the two soft items
the code cannot read: `uses_memory` (does the answer use the recipient facts that matter here, yes / no / n.a.)
and `delivery_correct` (when `expected_feasible` is labelled: does the answer say feasible / not feasible
correctly). The judge never sees which system wrote the answer.

## The naive baseline

`eval/baseline.py`: one LLM call with a plain shop-assistant system prompt ("You are Kapruka's gift assistant…"),
the last 5 messages of the scenario session, no memory, no tools, the main `LLM_MODEL`. Its prompt lives in
`llm/prompts.py` like every prompt.

## Retrieval ablation labels

Each query has a relevance rule over payload fields (family, product_type, colours, flower_types, name keywords,
occasions), and the relevant set = catalog products matching the rule; queries are written so that set is small
(≤ 30) and checked by eye once. The rule is the label; it is stored in the JSON with the resulting ids. Bias note
for the report: rules read enriched tags, which came partly from text, so the text branch is not disadvantaged.
Search runs with `TurnConstraints()` (no filters) so only the branches differ.

## Cost estimate (from LangFuse medians, 2026-12-10 prices)

Full agent turn ≈ $0.0019 (router, synthesiser, critic on Haiku 5.5, distill; Revise sometimes). 32 scenarios ≈
40 turns ≈ $0.08; baseline ≈ $0.003; judge ≈ 80 × $0.0006 ≈ $0.05. One full run ≈ **$0.13**, plus ≤ 3 Tavily
calls. Retrieval ablation: free. The runner can run a subset (`--only S01,S02`) for a cheap smoke run.

## Left to the builder

File layout inside `eval/`, chart styles, the exact judge prompt wording, scenario wording (real catalog products
and real profile facts only).
