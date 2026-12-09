# Phase 4 Reflection Loop Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Every draft passes an LLM critic and a code safety check before the user sees it; failures are revised (max 3 Reflect rounds) or replaced by a safe honest answer.

**Architecture:** `agents/safety_check.py` (pure code), `agents/reflection.py` (`Critic`, `Reviser`, `Reflector` loop, safe fallback), result models in `agents/types.py`; the orchestrator calls `Reflector.run` in the Phase 3 Reflect slot and gives it a re-search hook.

**Tech Stack:** Python 3.11, pydantic, the project's `chat_json` wrapper (OpenAI gpt-4o-mini), LangFuse via `concierge.tracing`, pytest.

**Spec:** `docs/superpowers/specs/2026-12-09-phase4-reflection-design.md` + CLAUDE.md §6 steps 6–7, §7 Phase 4, §8.

## Global Constraints

- No agent frameworks (LangChain, LangGraph, CrewAI, LlamaIndex, AutoGen, Semantic Kernel). Plain Python only.
- No new dependencies.
- All prompts in `llm/prompts.py` with name + version; thresholds and sizes in `config/settings.yaml`.
- Every LLM JSON output is a pydantic model; LLM calls go through `chat_json(messages, Schema, name=...)`.
- LangFuse names: generations `reflection_critic`, `reflection_revise`; span `safety_check`; scores `reflection_pass`, `reflection_iterations`, `violations_caught_by_critic`, `violations_caught_by_safety_check`.
- Never invent a product, price or availability; the final answer never contains a product the code check fails.
- Tracing and a failing critic never break a turn. No API keys in trace inputs.
- Tests use fakes for every LLM; run with `.venv/Scripts/python.exe -m pytest -q -p no:cacheprovider`.

## Review Focus

1. A product named only in the answer text (not in `product_ids`) is still checked by the safety check.
2. Revise returns an id outside the allowed set, or keeps an unsafe product every round → the final answer still never contains it.
3. The critic LLM fails or returns invalid JSON → the turn still answers, checked by code alone.
4. A draft with no products (FAQ, direct, preference update) → Reflect does not invent violations or loop.
5. Re-search returns products the code check fails, or the same removed ids → they are never offered to Revise.

---

### Task 1: Code safety check

**Files:**
- Create: `src/concierge/agents/safety_check.py`
- Modify: `src/concierge/agents/types.py` (add `Violation`), `src/concierge/agents/catalog_agent.py` (import moved helpers), `config/settings.yaml` + `src/concierge/config.py` (`reflection.research_top_k: 15`, `reflection.critic_enabled: true`)
- Test: `tests/agents/test_safety_check.py`

**Interfaces:**
- Produces: `Violation(product_id: str | None, type: str, detail: str, source: Literal["critic","safety_check"], blocking: bool = True)`;
  `safety_reason(p: dict, c: TurnConstraints) -> tuple[str, str] | None` (type, detail) and `text_allergen_reason(p, c) -> str | None` (moved from catalog_agent; catalog_agent keeps working);
  `recommended_ids(state: AgentState, draft: Draft) -> list[str]` (ids + hits named in the text, order kept, no duplicates);
  `check_draft(state: AgentState, draft: Draft) -> list[Violation]` (span `safety_check`; `[]` when `reflection.safety_check_enabled` is false).

- [ ] **Step 1: Write the failing tests** — one per design §4.3 row, each building an `AgentState` with a `CatalogResult` of hand-made `CatalogHit`s and a `Draft`:
  `test_named_allergen_fails`, `test_severe_allergy_fails_on_may_contain`, `test_mild_allergy_passes_may_contain`, `test_household_allergy_fails_shared_cake_not_teddy`, `test_untagged_allergy_word_in_text_fails` ("strawberry"), `test_unknown_allergen_needs_warning_line` (fails without `UNVERIFIED_INGREDIENTS_WARNING.format(url=...)`, passes with it), `test_diabetic_needs_sugar_free`, `test_ingredient_flag_fails`, `test_lilies_fail_for_cat_owner`, `test_fragrant_fails_for_pollen`, `test_age_restricted_fails_unless_allowed`, `test_toy_age_range_above_child_age_fails` (recipient birth_year → age 3, toy min 5), `test_excluded_family_fails`, `test_over_budget_fails`, `test_out_of_stock_fails`, `test_infeasible_delivery_fails` (`state.logistics.per_product[id].feasible=False`), `test_intolerance_is_non_blocking` (mother lactose, product dairy → `blocking=False`, type `intolerance`), `test_product_named_only_in_text_is_checked`, `test_switched_off_returns_nothing`, `test_no_products_no_violations`. Every violation has `source == "safety_check"`.
- [ ] **Step 2: Run** `pytest tests/agents/test_safety_check.py -q` — Expected: FAIL (module missing).
- [ ] **Step 3: Implement** `safety_check.py`. Recipients come from `resolve_recipients(state.route, state.recall or RecallResult(), state.profile, state.message)`; age in years = `state.now.year - birth_year`; intolerances normalised with `normalise(value, get_tag_rules())` against `allergens ∪ may_contain`. Move `_text_allergen_reason`/`_safety_reason` bodies (types per the design table); `catalog_agent._past_gift` uses `safety_reason(...)[1]`.
- [ ] **Step 4: Run** the new tests and `tests/agents/test_catalog_agent.py` — Expected: PASS.
- [ ] **Step 5: Commit** `feat(phase4): code safety check for Reflect`.

### Task 2: Critic and Reviser

**Files:**
- Modify: `src/concierge/agents/types.py` (`CriticVerdict`), `src/concierge/llm/prompts.py` (`kapruka-reflection-critic` v1, `kapruka-reflection-revise` v1)
- Create: `src/concierge/agents/reflection.py` (replace the Phase 3 stub)
- Test: `tests/agents/test_reflection.py`

**Interfaces:**
- Consumes: `Violation`, `recommended_ids` (Task 1); `Synthesiser._inputs`, `Synthesiser.enforce_rules`.
- Produces: `CriticVerdict(passed: bool = Field(alias="pass"), violations: list[CriticViolation], preference_score: float = 1.0, suggestions: list[str] = [], error: str | None = None)` with `populate_by_name=True`; `CriticViolation(product_id: str | None = None, type: str, detail: str)`;
  `Critic(chat_json_fn=chat_json).run(state, draft) -> CriticVerdict` (generation `reflection_critic`; `LLMError` → `CriticVerdict(passed=True, error=...)`);
  `Reviser(chat_json_fn=chat_json, synthesiser: Synthesiser | None = None).run(state, draft, violations: list[Violation], allowed_ids: list[str]) -> Draft` (generation `reflection_revise`; ids outside `allowed_ids` stripped; then `enforce_rules` on a state whose hits are the allowed hits; `LLMError` → the old draft).

- [ ] **Step 1: Write the failing tests:** `test_critic_parses_pass_alias`, `test_critic_inputs_hold_products_and_memory_not_keys` (fake records messages; JSON has the recommended product's allergens and the recipient's allergies; no `sk-` / `.env` values), `test_critic_llm_error_passes_with_error`, `test_reviser_strips_ids_outside_allowed`, `test_reviser_adds_warning_through_enforce_rules`, `test_reviser_llm_error_returns_old_draft`.
- [ ] **Step 2: Run** — Expected: FAIL (names missing).
- [ ] **Step 3: Implement** prompts (critic: priorities of design §4.4, fail only for real violations of the listed types, suggestions never fail; revise: fix every violation, use only `allowed_products`, keep the synthesiser's rules 1–10, never add prices or products not in the inputs) and the two classes.
- [ ] **Step 4: Run** — Expected: PASS.
- [ ] **Step 5: Commit** `feat(phase4): reflection critic and reviser`.

### Task 3: The Reflector loop

**Files:**
- Modify: `src/concierge/agents/reflection.py`, `src/concierge/agents/types.py` (`ReflectOutcome`; remove `ReflectResult` and `reflect` if unused)
- Test: `tests/agents/test_reflection.py`

**Interfaces:**
- Produces: `ReflectOutcome(draft: Draft, passed: bool, iterations: int, violations: list[Violation], by_critic: int, by_safety_check: int, missed_by_critic: int, critic_errors: int)`;
  `Reflector(critic=None, reviser=None, settings=None).run(state, draft, emit: Callable[[str, str, str, float], None] | None = None, research: Callable[[AgentState, set[str]], list[CatalogHit]] | None = None) -> ReflectOutcome` — loop of design §4.6; emits `("reflect", status, summary, t0)` per round and `("revise", ...)` per revision; sends the four trace scores (+ `violations_missed_by_critic`); appends intolerance notes on pass; `critic_enabled: false` skips the critic.
  `safe_fallback(state, violations, allowed_ids, max_products) -> Draft`.

- [ ] **Step 1: Write the failing tests:**
  - `test_nut_cake_caught_by_code_and_replaced` — hits: nut cake (allergens nuts) + safe cake; draft recommends the nut cake; critic fake passes; reviser fake returns the safe cake → outcome passed, iterations 2, answer has no nut cake, `by_safety_check == 1`, `missed_by_critic == 1`.
  - `test_unsafe_product_kept_every_round_never_reaches_answer` — reviser always returns the nut cake → passed False, iterations 3, fallback answer lacks the nut cake name and id, `asked_question` and `from_fallback` true.
  - `test_critic_preference_violation_fixed_in_round_two`, `test_pass_first_round_no_revise_call`, `test_critic_error_still_runs_code_check`, `test_research_called_once_and_filtered` (hook returns a removed id, an unsafe product and a safe one → only the safe one offered; called once over 3 rounds), `test_no_products_draft_passes_without_loop`, `test_events_and_scores_per_round` (monkeypatch `tracing.score_trace`), `test_intolerance_note_added_on_pass`, `test_critic_disabled_skips_llm`.
- [ ] **Step 2: Run** — Expected: FAIL.
- [ ] **Step 3: Implement** the loop. Allowed ids = current hits minus ids with blocking violations so far (cumulative) minus ids the code check fails; re-search when a product was removed and fewer than `synthesiser.max_products` allowed remain, once per turn; new hits appended to `state.catalog.hits`.
- [ ] **Step 4: Run** — Expected: PASS.
- [ ] **Step 5: Commit** `feat(phase4): Reflect/Revise loop with safe fallback`.

### Task 4: Orchestrator integration

**Files:**
- Modify: `src/concierge/orchestrator.py`, `tests/test_orchestrator.py`

**Interfaces:**
- Consumes: `Reflector.run` (Task 3).
- Produces: `Orchestrator(..., reflector=None)`; `_research(state, exclude_ids) -> list[CatalogHit]` using `self.catalog.tool.search(text, state.constraints, top_k=settings.reflection.research_top_k)` (absent tool → `[]`).

- [ ] **Step 1: Write the failing tests:** `test_reflector_draft_is_the_answer`, `test_cag_not_saved_when_reflect_fails`, `test_reflect_and_revise_events_in_order`, `test_research_hook_uses_catalog_tool`; `make()` passes a pass-through reflector fake.
- [ ] **Step 2: Run** — Expected: FAIL.
- [ ] **Step 3: Implement** — replace the slot; answer, shown products, short-term memory and Distill use `outcome.draft`; CAG save needs `outcome.passed`.
- [ ] **Step 4: Run the full suite** — Expected: all pass.
- [ ] **Step 5: Commit** `feat(phase4): orchestrator runs the Reflect loop`.

### Task 5: Notebook, prompts upload, docs

**Files:**
- Modify: `notebooks/04_orchestration_and_reflection.ipynb` (via the build script), `README.md`, `docs/superpowers/plans/2026-12-06-00-roadmap.md`

- [ ] **Step 1:** Upload prompts (`scripts/upload_prompts.py`).
- [ ] **Step 2:** Notebook Phase 4 section: (a) a real turn where Reflect passes (events + scores); (b) an injected unsafe draft (real nut product from Qdrant for the nut-allergic wife) → which check caught it → revised answer without it; (c) a critic-only catch (a disliked colour / occasion mismatch); (d) Revise forced to fail → safe fallback; (e) a table of violations by check. Run it top to bottom.
- [ ] **Step 3:** README Phase 4 section, roadmap row 4 done, assumptions.
- [ ] **Step 4:** Full suite; commit `docs(phase4): notebook 04 reflection section, README` and push.
