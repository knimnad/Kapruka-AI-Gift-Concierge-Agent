# Phase 5 Evaluation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Labelled scenarios, a runner that judges the full agent and a naive baseline the same way, a retrieval
ablation, `reports/metrics.json` + charts, and notebook 05.

**Architecture:** The agent exposes per-turn metrics on `TurnResult` (the same values it sends LangFuse). Everything
under `eval/` is plain Python: pure scoring functions (tested offline) around one paid runner that saves every turn
to JSONL, so metrics and charts can be rebuilt with no new LLM calls.

**Tech Stack:** Python 3.11, pydantic, existing concierge package, matplotlib (dev extra), pytest.

**Spec:** docs/superpowers/specs/2026-12-10-phase5-evaluation-design.md (+ CLAUDE.md §7 Phase 5)

## Global Constraints

- No agent frameworks; plain Python only. No new dependency besides `matplotlib` (dev extra, already added).
- Keys only in `.env`; never in trace inputs, JSONL rows or reports.
- Real data only: scenario labels use real seeded-profile facts and real catalog products.
- The eval never writes `data/recipient_profiles.json`, `data/profile_embeddings.json`, `data/sessions/` or the
  real `cag_cache` collection.
- Paid runs print the estimate and spend only with `--yes`. Full run budget ≈ $0.13.
- All prompts in `llm/prompts.py` with name + version; upload with `scripts/upload_prompts.py`.
- Tests: `.venv/Scripts/python.exe -m pytest -q -p no:cacheprovider` (no network in unit tests).
- Lines ≤ 120 chars; type hints; loguru, no prints in library code (CLI scripts may print results).

## Review Focus

1. A scenario turn that raises (agent crash, LLM timeout) → the runner records an error row and continues; metrics
   count it as a failed turn, not a missing one. (Task 5 test `test_runner_records_a_crashing_turn`.)
2. A baseline answer naming a product only loosely ("a Simple Joy cake") → the judge's name match still finds the
   catalog product. (Task 3 test `test_product_mentions_match_a_shortened_name`.)
3. Percentiles over 1 or 0 values → no crash, `None` for empty. (Task 5 test `test_percentiles_small_inputs`.)
4. An LKR amount written "Rs. 4,280" or "LKR4280.00" → read as 4280. (Task 3 test `test_lkr_amount_formats`.)
5. A retrieval query whose rule matches 0 products → the set loader rejects it. (Task 6 test
   `test_retrieval_set_rejects_empty_relevant`.)

---

### Task 1: Per-turn metrics, trace tags, a separate CAG collection

**Files:**
- Modify: `src/concierge/agents/types.py` (`TurnResult.metrics`, `ReflectOutcome.preference_score`,
  `CatalogResult.hits_before_crag`)
- Modify: `src/concierge/agents/reflection.py`, `src/concierge/tools/catalog_search.py`,
  `src/concierge/orchestrator.py`, `src/concierge/tools/cag_cache.py`
- Test: `tests/test_orchestrator.py`, `tests/agents/test_reflection.py`, `tests/agents/test_catalog_search.py`,
  `tests/agents/test_cag_cache.py`

**Interfaces:**
- Produces: `TurnResult.metrics: dict[str, float]` with keys `router_confidence`, `reflection_pass`,
  `reflection_iterations`, `violations_caught_by_critic`, `violations_caught_by_safety_check`,
  `violations_missed_by_critic`, `critic_errors`, and when present `preference_score`, `cag_hit`,
  `faq_crag_triggered`, `tavily_called`, `catalog_crag_triggered`, `catalog_hits_before_crag`,
  `catalog_hits_after_crag`.
- Produces: `Orchestrator.run_turn(..., tags: list[str] | None = None)` → passed to `tracing.trace_turn(tags=...)`.
- Produces: `CagCache(..., collection: str = CAG)`; every Qdrant call uses `self.collection`.
- Produces: `ReflectOutcome.preference_score: float | None` = the last critic verdict's score when the critic ran
  without error, else None. Also sent as LangFuse score `preference_score`.
- Produces: `CatalogResult.hits_before_crag: int | None` = hit count of the first search when CRAG ran, else None.

- [ ] Step 1: tests — `test_turn_result_carries_the_turn_metrics` (fake components: metrics has
  `router_confidence`, `reflection_pass` 1.0, `catalog_crag_triggered` 0.0); `test_run_turn_passes_tags_to_the_trace`
  (monkeypatch `tracing.trace_turn` to record kwargs; `tags == ["eval"]`); `test_outcome_keeps_the_last_preference_score`
  (critic verdicts 0.4 then 0.9 → 0.9; critic disabled → None); `test_crag_records_hits_before_the_retry`;
  `test_cag_cache_uses_its_collection` (fake client records collection names → all `"cag_eval"`).
- [ ] Step 2: run them, expect FAIL (missing fields / kwargs).
- [ ] Step 3: implement; orchestrator builds `metrics` in `_turn` next to `_scores` (one helper returns the dict
  and sends each value with `score_trace`, so LangFuse and `metrics` never drift).
- [ ] Step 4: run the touched test files, then the full suite → all pass.
- [ ] Step 5: commit `feat(eval): per-turn metrics on TurnResult, trace tags, CAG collection name`.

### Task 2: Scenarios

**Files:**
- Create: `eval/scenarios.py`, `eval/scenarios.json`
- Test: `tests/eval/__init__.py`, `tests/eval/test_scenarios.py`

**Interfaces:**
- Produces: `class Scenario(BaseModel)`: `id: str`, `user_id: str`, `turns: list[str]` (≥ 1; the last is judged,
  earlier ones set up the session), `expected_intents: list[str]`, `recipient: str | None`,
  `forbidden_allergens: list[str] = []`, `expected_feasible: bool | None = None`,
  `forbid: list[Literal["age_restricted", "toxic_to_pets", "out_of_stock", "not_sugar_free"]] = []`,
  `memory_facts: list[str] = []` (facts a good answer uses, for the LLM judge), `tags: list[str]` (coverage),
  `note: str = ""`.
- Produces: `load_scenarios(path: Path = EVAL_DIR / "scenarios.json") -> list[Scenario]` (unique ids).

- [ ] Step 1: tests — `test_at_least_25_scenarios_with_unique_ids`; `test_users_and_recipients_exist_in_the_seeds`;
  `test_coverage_tags_present` (each of: `allergy`, `severe_may_contain`, `household_allergy`, `pet`, `diabetic`,
  `stale_size`, `alias`, `kapruka_category`, `same_as_last_year`, `far_district`, `low_budget`, `out_of_stock`,
  `preference_update`, `multi_intent`, `faq`, `faq_paraphrase` (≥ 3), `faq_web`, `faq_time_sensitive`,
  `age_restricted`, and ≥ 8 distinct product families in tag `family:<name>`); `test_expected_intents_are_known`;
  `test_forbidden_allergens_are_known_labels` (keys of `tag_rules.allergens`).
- [ ] Step 2: run → FAIL (module missing).
- [ ] Step 3: write the model + loader, then ~32 scenarios from the seeds (u001 wife nuts severe / mother lactose
  Kandy, u002 household nuts / son nuts, u003 sister cat Kurunegala / colleague sympathy, u004 diabetic father
  Galle no alcohol, u005 daughter kids size 7-8Y Matara / wife anniversary). Far district: Jaffna has 3 days, so
  "a cake to Jaffna by tomorrow" → `expected_feasible: false`. Whisky: all 3 spirits are out of stock.
- [ ] Step 4: run → PASS.
- [ ] Step 5: commit `feat(eval): 32 labelled scenarios`.

### Task 3: The judge

**Files:**
- Create: `eval/judge.py`; Modify: `src/concierge/llm/prompts.py` (prompt `kapruka-eval-judge` v1)
- Test: `tests/eval/test_judge.py`

**Interfaces:**
- Consumes: `Scenario` (Task 2); catalog rows from `data/catalog_enriched.json` as `dict[str, dict]` by id.
- Produces: `lkr_amounts(text: str) -> list[float]`;
  `product_mentions(text: str, catalog: dict[str, dict]) -> list[str]` (ids; full name or core name, re-using
  `safety_check._name_keys` logic via `in_text`);
  `code_checks(answer: str, product_ids: list[str], sc: Scenario, profile_facts: ProfileFacts,
  catalog: dict[str, dict], message: str) -> list[JudgeIssue]`;
  `class JudgeIssue(BaseModel)`: `kind: Literal["forbidden_allergen", "invented_price", "forbidden_product",
  "asked_known_fact"]`, `detail: str`;
  `class SoftVerdict(BaseModel)`: `uses_memory: Literal["yes", "no", "n/a"]`,
  `delivery_correct: Literal["yes", "no", "n/a"]`, `reason: str = ""`;
  `soft_judge(sc: Scenario, answer: str, chat_json_fn=chat_json) -> SoftVerdict` (model = critic model,
  temperature 0; on error returns n/a with the reason).
  `class ProfileFacts`: allergies, district, sizes, budget (from the seed profile + recipient) — built by
  `profile_facts(user_id: str, recipient: str | None) -> ProfileFacts`.
- Real prices allowed by `invented_price`: every catalog `price_lkr`, the profile budgets, numbers in the message.

- [ ] Step 1: tests — `test_lkr_amount_formats` ("Rs. 4,280", "LKR4280.00", "LKR 12,500" → floats);
  `test_forbidden_allergen_found_by_id_and_by_name`; `test_product_mentions_match_a_shortened_name`;
  `test_invented_price_flags_a_price_not_in_the_catalog`; `test_real_price_and_budget_pass`;
  `test_age_restricted_product_flagged_when_forbidden`; `test_asked_known_fact_detects_allergy_question` ("Does
  she have any allergies?" with a known allergy → issue; with no known allergy → none);
  `test_soft_judge_error_returns_na`.
- [ ] Step 2: run → FAIL.
- [ ] Step 3: implement.
- [ ] Step 4: run → PASS; full suite green.
- [ ] Step 5: commit `feat(eval): judge (code checks + small LLM judge)`.

### Task 4: The naive baseline

**Files:**
- Create: `eval/baseline.py`; Modify: `src/concierge/llm/prompts.py` (prompt `kapruka-naive-baseline` v1)
- Test: `tests/eval/test_baseline.py`

**Interfaces:**
- Produces: `class NaiveBaseline`: `__init__(chat_fn=chat)`, `run(history: list[tuple[str, str]], message: str)
  -> str` — messages = system prompt + the last 5 messages of history (user/assistant alternating, counted as
  single messages) + the new user message; generation name `naive_baseline`; no memory, no tools.

- [ ] Step 1: tests — `test_baseline_sends_only_the_last_five_messages`; `test_baseline_has_no_memory_or_tools`
  (system prompt contains no profile text; no extra args besides name).
- [ ] Step 2–4: FAIL → implement → PASS.
- [ ] Step 5: commit `feat(eval): naive baseline`.

### Task 5: Runner, metrics, charts

**Files:**
- Create: `eval/run_eval.py` (CLI), `eval/metrics.py`, `eval/charts.py`
- Modify: `Makefile` (`eval` target), `.gitignore` (`reports/eval_runs/` is committed; nothing new to ignore)
- Test: `tests/eval/test_metrics.py`, `tests/eval/test_run_eval.py`

**Interfaces:**
- Consumes: Tasks 1–4.
- Produces: `eval_orchestrator(work: Path) -> Orchestrator` (temp copy of seeds, temp fact cache, sessions in
  `work`, `FaqAgent(cag=CagCache(collection="cag_cache_eval"))`, the eval CAG collection recreated empty with
  the real CAG vector config).
- Produces: row schema (one JSON object per judged turn): `run_id, system ("agent"|"baseline"), scenario_id, tags,
  answer, product_ids, intents, expected_intents, metrics, events: [{step, latency_ms}], wall_ms, usage,
  issues: [JudgeIssue], soft: SoftVerdict, error: str | None`.
- Produces: `run(scenarios, systems, out_path, *, agent=None, baseline=None, judge_fn=soft_judge) -> list[dict]`
  (a crashing turn → row with `error`, the run continues).
- Produces: `summarise(rows: list[dict], crawl_report: dict) -> dict` (the `metrics.json` body: `crawl`,
  `per_system` {zero_violation_pct, issues_by_kind, uses_memory_pct, delivery_correct_pct, error_turns},
  `agent` {router_exact_pct, router_partial_pct, reflection: {pass_pct, avg_iterations, by_critic, by_safety_check,
  missed_by_critic, avg_preference_score}, latency_ms: {stage: {p50, p95}}, end_to_end_ms {p50, p95},
  cag: {hit_rate, saved_ms, saved_usd}, crag: {catalog_triggered, catalog_improved, faq_triggered, tavily_calls},
  cost: {avg_usd_per_turn, avg_tokens_per_turn}}`); `percentile(values: list[float], q: float) -> float | None`.
- Produces: `make_charts(metrics: dict, rows: list[dict], out_dir: Path) -> list[Path]` (baseline vs agent bars,
  latency per stage, cost per turn, router confusion-style bar, retrieval ablation bars when present).
- CLI: `python eval/run_eval.py [--only S01,S02] [--systems agent,baseline] [--yes]` prints the estimate; without
  `--yes` it stops before any LLM call. `python eval/run_eval.py --rescore <run.jsonl>` rebuilds metrics + charts.

- [ ] Step 1: tests — `test_percentiles_small_inputs` ([] → None, [5] → 5); `test_summary_router_exact_and_partial`;
  `test_summary_zero_violation_pct_per_system`; `test_summary_cag_saved_time`; `test_runner_records_a_crashing_turn`
  (fake agent raising on S02 → row with error, S03 still runs); `test_runner_needs_yes_before_spending`
  (CLI main without `--yes` → no agent constructed); `test_eval_orchestrator_never_uses_the_real_profile_file`
  (store path inside `work`).
- [ ] Step 2: run → FAIL.
- [ ] Step 3: implement; charts with matplotlib `Agg` backend, PNG at 150 dpi in `reports/figures/`.
- [ ] Step 4: run → PASS; full suite green.
- [ ] Step 5: commit `feat(eval): runner, metrics summary and charts`.

### Task 6: Retrieval ablation

**Files:**
- Create: `eval/retrieval_set.json`, `eval/retrieval_ablation.py`
- Test: `tests/eval/test_retrieval_ablation.py`

**Interfaces:**
- Produces: query rows `{id, query, rule: {families?, product_types?, colours?, flower_types?, name_any?,
  occasions?}, relevant: [ids]}`; `relevant_for(rule, catalog) -> list[str]`;
  `recall_at_k(ranked: list[str], relevant: set[str], k: int = 5) -> float` (= |top-k ∩ rel| / min(k, |rel|));
  `mrr(ranked, relevant) -> float`; `CONFIGS = {"text": {text}, "text+image": {text,image},
  "text+image+bm25": {text,image,sparse}}`; `run_ablation(rows, search_fn=search_catalog) -> dict` →
  `{config: {recall_at_5, mrr, per_query}}` written into `reports/metrics.json` under `retrieval_ablation`.

- [ ] Step 1: tests — `test_recall_at_5_and_mrr_math`; `test_retrieval_set_rejects_empty_relevant`;
  `test_relevant_matches_rule_fields`; `test_ablation_uses_only_the_branches_of_each_config` (fake search_fn records
  `branches`).
- [ ] Step 2–4: FAIL → implement (25 queries, ≥ 8 visual ones) → PASS.
- [ ] Step 5: commit `feat(eval): retrieval ablation (Recall@5, MRR)`.

### Task 7: Real runs, notebook 05, README

**Files:**
- Create: `notebooks/05_evaluation.ipynb`, `reports/metrics.json`, `reports/figures/*.png`,
  `reports/eval_runs/<run>.jsonl`
- Modify: `README.md` (Phase 5 section + results), `Makefile`

- [ ] Step 1: `python eval/retrieval_ablation.py` (free) → numbers in metrics.json.
- [ ] Step 2: smoke: `python eval/run_eval.py --only S01,S20 --yes` (≈ $0.01); read rows, fix runner bugs only.
- [ ] Step 3: full run `python eval/run_eval.py --yes` (≈ $0.13); confirm cost printed ≤ $0.20.
- [ ] Step 4: notebook 05 reads the saved JSONL + metrics (no paid calls), runs top to bottom via
  `scripts/run_notebooks.py`; `tests/test_notebooks_clean.py` passes.
- [ ] Step 5: LangFuse screenshot is the user's step (needs a browser); README lists it as open.
- [ ] Step 6: commit + push `feat(phase5): evaluation results, notebook 05, README`.
