# Phase 3 — Specialist Orchestration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** One user turn runs Recall → Router → turn constraints → Catalog / Logistics / FAQ / Direct (parallel) → Synthesiser → Reflect slot → answer → short-term save → background Distill, on the real catalog and seeded profiles.

**Architecture:** Plain Python. Small agent classes with one `run` method, tools as plain functions/classes, one `Orchestrator` that owns the loop and a `ThreadPoolExecutor`. Every LLM call goes through `llm/client.chat_json`; every prompt lives in `llm/prompts.py`; every threshold in `config/settings.yaml`.

**Tech Stack:** Python 3.11, pydantic v2, qdrant-client (local), fastembed, OpenRouter `openai/gpt-4o-mini`, `tavily-python` (new, allowed list), langfuse, pytest.

**Spec:** `docs/superpowers/specs/2026-12-09-phase3-orchestration-design.md` (approved 2026-12-09) + the local `CLAUDE.md` §6, §7 Phase 3, §8.

## Global Constraints

- No agent frameworks (LangChain, LangGraph, CrewAI, LlamaIndex, AutoGen, Semantic Kernel): 50 % penalty.
- Only new dependency: `tavily-python`. Add it to `pyproject.toml`; nothing else.
- Keys only from `.env` via the existing settings; never log or trace a key or raw `.env` value.
- Products, prices, stock and delivery facts come only from Qdrant and `data/delivery_rules.json`. A product question never calls Tavily.
- `search_text` never contains negative words; negative requirements go to `TurnConstraints`.
- CRAG never relaxes: allergens (all three lists), dietary, exclude_ingredients, exclude_toxic_to_pets, exclude_fragrant, exclude_flower_types, exclude_families, allow_age_restricted, in_stock_only.
- CAG only for turns whose intents are exactly `["faq"]`; never cache personal data, products, prices or stock; sources must all be on kapruka.com.
- Unverified product + allergic recipient (or household allergy on shared food) → the fixed `UNVERIFIED_INGREDIENTS_WARNING` line + the product URL, added by code.
- Time zone Asia/Colombo (`zoneinfo.ZoneInfo("Asia/Colombo")`) for today, dates and cut-off hours.
- Prompts: `register(Prompt(name="kapruka-…", version=1, text=…))`, read with `get_prompt_text(name)`.
- Tests never call the real LLM, Tavily or the network: inject fakes (`chat_json_fn`, `client_factory`, `search_fn`). Live checks only in notebook 04.
- Use `.venv/Scripts/python.exe`; run `make test` before every commit; commit trailer `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. A district outside the 25 ("Negombo", "Kandyy") → not feasible with reason "unknown district" and the answer asks; never a delivery promise. Test in Task 2.
2. A router recipient that is not in the profile ("my sister", not stored) → no profile constraints, only the message's own; no invented facts. Test in Task 3.
3. Zero products after every relaxation step → `CatalogResult(hits=[], weak=True)`, the answer says nothing matched, Tavily counter unchanged. Test in Task 5.
4. Tavily raises, returns non-kapruka URLs, or the key is empty → treated like the daily limit; no crash; non-kapruka URLs dropped. Test in Task 7.
5. A second turn in the same session while the previous Distill is still running → the turn waits (≤ `orchestrator.distill_wait_s`) so a just-stated allergy is in the profile. Test in Task 11.

## Rulings made while planning (record them in the ledger)

- **Result models live in `src/concierge/agents/types.py`, not `state.py`.** `state.py` is imported by `memory/long_term.py`; putting `AgentState` (which holds `RecallResult`) there would create an import cycle. `state.py` gets only `RouteParams` and `RouteDecision` next to `TurnConstraints`.
- **CRAG "siblings" are computed from the catalog's own `category_prefixes`**, not from node names in `taxonomy_raw.json`: tree names come from menus and do not always equal breadcrumb names, and the filter matches breadcrumb strings. The structure is the same Kapruka tree. A new field `TurnConstraints.kapruka_categories: list[str]` (any-of) carries the sibling list; `kapruka_category` stays the single user-named category.
- **Weak catalog result** uses the dense text cosine of the best filtered hit (new `top_text_cosine`), because the fused RRF score is always ≥ 0.5 (design §5.4).

---

### Task 1: State models, settings, filters, seed fix

**Files:**
- Modify: `src/concierge/state.py`, `src/concierge/memory/long_term.py` (`build_filter`), `src/concierge/config.py`, `config/settings.yaml`, `data/seed_profiles.json`, `tests/memory/test_seeds.py`, `pyproject.toml`
- Create: `src/concierge/agents/types.py`
- Test: `tests/test_state.py`, `tests/memory/test_long_term.py`, `tests/test_config.py`

**Interfaces:**
- Produces in `state.py`:
  - `Intent = Literal["catalog_search", "faq", "logistics_check", "preference_update", "direct"]`
  - `TurnConstraints` + `exclude_colours: list[str] = []`, `kapruka_categories: list[str] = []`
  - `RouteParams(recipient: str|None=None, district: str|None=None, occasion: str|None=None, delivery_date: date|None=None, search_text: str="", constraints: TurnConstraints=TurnConstraints(), time_sensitive: bool=False, repeat_past_gift: bool=False, perishable: bool|None=None)`
  - `RouteDecision(intents: list[Intent] (min 1), confidence: float (0..1), reasoning: str="", params: RouteParams=RouteParams(), clarify: str|None=None)`
- Produces in `agents/types.py` (pydantic): `StepEvent(step, status: Literal["ok","skipped","error"], summary, latency_ms: int)`, `DeliveryResult(district: str|None, feasible: bool, earliest_date: date|None, same_day: bool, reason: str, source: str|None, assumed: list[str])`, `LogisticsResult(general: DeliveryResult|None, per_product: dict[str, DeliveryResult], error: str|None)`, `PastGiftOutcome(product_id, name, status: Literal["available","not_in_catalog","out_of_stock","over_budget","unsafe"], detail: str)`, `CatalogResult(hits: list[CatalogHit], weak: bool, crag_triggered: bool, relaxations: list[str], past_gift: PastGiftOutcome|None, error: str|None)`, `WebHit(url, title, content, score: float)`, `FaqResult(cached_answer: str|None, chunks: list[FaqHit], web: list[WebHit], sources: list[str], cag_hit, crag_triggered, tavily_called, incomplete: bool, error: str|None)`, `DirectResult(note: str)`, `Draft(answer: str, product_ids: list[str], asked_question: bool=False)`, `ReflectResult(passed: bool, violations: list[dict])`, `AgentState(user_id, session_id, message, now: datetime, recall: RecallResult|None, profile: UserProfile|None, route: RouteDecision|None, constraints: TurnConstraints, catalog: CatalogResult|None, logistics: LogisticsResult|None, faq: FaqResult|None, direct: DirectResult|None)` (arbitrary types allowed), `TurnResult(answer, products: list[ShownProduct], route: RouteDecision, constraints: TurnConstraints, events: list[StepEvent], usage: dict[str, float], trace_url: str|None)`.
- Produces settings: `cag.time_sensitive_keywords: list[str]`, `crag.catalog_relax_steps: list[Literal["budget","category","colours"]]`, `synthesiser.max_products: int` (3), `orchestrator.max_workers: int` (3), `orchestrator.distill_in_background: bool` (true), `orchestrator.distill_wait_s: float` (20), `tavily.max_results: int` (3), `tavily.usage_path: str` (`data/tavily_usage.json`). Values exactly as design §6.

- [ ] **Step 1: Write failing tests**
  - `test_route_decision_validates`: `RouteDecision.model_validate({"intents": ["faq"], "confidence": 0.9, "params": {"delivery_date": "2026-12-13"}})` parses the date; `intents: []` and `confidence: 1.5` raise `ValidationError`.
  - `test_build_filter_excludes_disliked_colours`: `build_filter(TurnConstraints(exclude_colours=["black"]))` has a must-not condition on `colours` with `["black"]`.
  - `test_build_filter_kapruka_categories_any_of`: `TurnConstraints(kapruka_categories=["Cakes > A", "Cakes > B"])` → a must condition `MatchAny` on `category_prefixes`.
  - `test_phase3_settings_load`: `get_settings().orchestrator.distill_wait_s == 20` and `"poya" in get_settings().cag.time_sensitive_keywords`.
  - `tests/memory/test_seeds.py`: the wife's first past gift is `cake00ka002136` and that product in `catalog_enriched.json` has no `nuts` in `allergens` or `may_contain_allergens`.
- [ ] **Step 2: Run** `.venv/Scripts/python.exe -m pytest tests/test_state.py tests/memory/test_long_term.py tests/test_config.py tests/memory/test_seeds.py -q` — Expected: the new tests FAIL.
- [ ] **Step 3: Implement** the models, settings classes (`SynthesiserSettings`, `OrchestratorSettings`, new fields on `CagSettings`, `CragSettings`, `TavilySettings`), YAML values, the two `build_filter` conditions; change the seeded wife's past gift to `{"product_id": "cake00ka002136", "name": "Simple Joy Chocolate Cake 1KG", "category_path": ["Cakes", "Kapruka Cakes", "General"], …}` keeping occasion/date/outcome; add `tavily-python` to `pyproject.toml` dependencies and install it.
- [ ] **Step 4: Run** `make test` — Expected: all pass. Run `make seed`.
- [ ] **Step 5: Commit** `feat(phase3): state models, settings, colour and sibling filters, seed fix`.

### Task 2: Delivery tool and Logistics agent

**Files:** Create `src/concierge/tools/delivery_check.py`, `src/concierge/agents/logistics_agent.py`; Test `tests/agents/test_delivery_check.py`, `tests/agents/test_logistics_agent.py` (create `tests/agents/__init__.py`).

**Interfaces:**
- Consumes: `DeliveryResult`, `LogisticsResult`, `AgentState` (Task 1).
- Produces: `load_delivery_rules(path: Path = DELIVERY_RULES_PATH) -> dict[str, dict]`; `normalise_district(text: str | None, rules: dict) -> str | None` (case-insensitive, matches a district name contained in the text, e.g. "Colombo 07" → "Colombo"); `delivery_check(district: str | None, *, perishable: bool, target_date: date | None, now: datetime, rules: dict | None = None) -> DeliveryResult`; `LogisticsAgent(rules: dict | None = None).run(state) -> LogisticsResult` (general check) and `.check_products(state, hits: list[CatalogHit]) -> dict[str, DeliveryResult]` (perishable from `payload["is_perishable"]`). District source order: `route.params.district` → recipient's `logistics.district` → sender's `district`.

- [ ] **Step 1: Write failing tests** with a small in-test rules dict (Colombo same-day, cutoff 11, 1 day; Jaffna 3 days, `perishables_allowed: false`):
  - Colombo, now 10:00 Asia/Colombo, target today → feasible, `same_day=True`, earliest today.
  - Colombo, now 12:00 (past the same-day cut-off) → earliest = tomorrow (today + 1 standard day).
  - A 2-day district with no same-day: before the cut-off → today + 2; after the cut-off → today + 3.
  - Jaffna, perishable → not feasible, reason mentions perishables; non-perishable by tomorrow → not feasible, earliest = today + 3.
  - `"Negombo"` → `feasible=False`, `reason == "unknown district"`, `district is None` (Review Focus 1).
  - No target date → feasible with earliest date set.
  - Agent: district from the profile when the router gave none; per-product checks keyed by product id.
- [ ] **Step 2: Run** `pytest tests/agents -q` — Expected: FAIL (module missing).
- [ ] **Step 3: Implement.** Earliest date rule (design §5.5): `today` if `same_day_available and now.hour < order_cutoff_hour`, else `today + standard_delivery_days`, plus one day when `now.hour >= order_cutoff_hour` and the district is not same-day. `source` and `assumed` copied from the rule.
- [ ] **Step 4: Run** the tests — Expected: PASS; `make test` passes.
- [ ] **Step 5: Commit** `feat(phase3): delivery_check tool and logistics agent`.

### Task 3: Turn constraint builder

**Files:** Create `src/concierge/agents/constraints.py`; Test `tests/agents/test_constraints.py`.

**Interfaces:**
- Consumes: `RouteDecision`, `TurnConstraints` (Task 1); `RecallResult` (`memory/recall.py`); `UserProfile`, `Recipient` (`memory/semantic.py`); `get_profile_mapping()`.
- Produces: `resolve_recipients(route: RouteDecision, recall: RecallResult, profile: UserProfile | None) -> list[str]` (router's recipient resolved through keys/relations/aliases first, then Recall matches; unknown names dropped); `build_constraints(route: RouteDecision, recall: RecallResult, profile: UserProfile | None) -> TurnConstraints`.

- [ ] **Step 1: Write failing tests**, one per row of design §5.3 using a hand-built `UserProfile`:
  - severe and unknown-severity allergy → in `exclude_allergens` and `exclude_allergens_strict`; mild → only `exclude_allergens`.
  - household nut allergy → `household_exclude_allergens == ["nuts"]`, not in `exclude_allergens`.
  - `avoid_ingredients: alcohol` → `"alcohol" in exclude_ingredients` and `"wine_spirits" in exclude_families`.
  - diabetic → `"sugar_free" in dietary`; pregnant → alcohol + wine_spirits excluded.
  - pollen sensitive → `exclude_fragrant` and `"flowers_plants" in exclude_families`.
  - cat → `exclude_toxic_to_pets == ["cat"]`; disliked black → `exclude_colours == ["black"]`.
  - child recipient + router `allow_age_restricted=True` → stays False; adult → True.
  - occasion budget: router occasion `birthday`, profile `budget_lkr.birthday.max = 10000`, router budget None → 10000; router budget 6000 → 6000.
  - two recipients (wife severe nuts, son mild sesame) → union, strictest severity wins, youngest age group; budget from the main recipient only.
  - router names "sister" not in profile and Recall matched none → only the router's own constraints (Review Focus 2).
  - an allergen the router put in `exclude_allergens` this turn survives the merge (stated in the same message).
- [ ] **Step 2: Run** — Expected: FAIL.
- [ ] **Step 3: Implement** with the roles from `profile_mapping.yaml`; sizes and language are not turned into filters.
- [ ] **Step 4: Run** — Expected: PASS; `make test`.
- [ ] **Step 5: Commit** `feat(phase3): turn constraint builder`.

### Task 4: Catalog search tool and catalog CRAG

**Files:** Modify `src/concierge/memory/long_term.py` (add `top_text_cosine`); Create `src/concierge/tools/catalog_search.py`; Test `tests/agents/test_catalog_search.py`.

**Interfaces:**
- Consumes: `search_catalog`, `build_filter`, `CatalogHit` (Phase 2); `CatalogResult` (Task 1).
- Produces:
  - `top_text_cosine(search_text: str, constraints: TurnConstraints, *, client=None, emb=None) -> float | None` — dense `text` query, `query_filter=build_filter(...)`, limit 1, raw cosine.
  - `sibling_prefixes(prefix: str, all_prefixes: set[str]) -> list[str]` — prefixes with the same parent and the same depth, excluding `prefix`.
  - `relaxations(c: TurnConstraints, steps: list[str], all_prefixes: set[str], families_of: Callable[[str], list[str]]) -> Iterator[tuple[str, TurnConstraints]]` — yields `("budget", …)` (budget × (1 + `budget_relax_pct`/100), only if a budget is set), then for a `kapruka_category`: `("siblings", kapruka_category=None, kapruka_categories=[siblings])`, `("parent", kapruka_category=parent)`, `("family", kapruka_category=None, families=families_of(category))`, then `("colours", colours=[], product_types=[])`. Each yielded constraint is a `model_copy` that leaves every safety field from Global Constraints untouched.
  - `CatalogSearchTool(search_fn=search_catalog, cosine_fn=top_text_cosine, all_prefixes: set[str] | None = None, clock=time.monotonic)`; `.search(text, c, top_k) -> list[CatalogHit]` (in-process cache, key = text + `c.model_dump_json()` + top_k, TTL `catalog_search.result_cache_ttl_s`); `.is_weak(hits, cosine) -> bool`; `.search_with_crag(text, c) -> CatalogResult`.

- [ ] **Step 1: Write failing tests** with a fake `search_fn` / `cosine_fn`:
  - `test_weak_when_few_hits_or_low_cosine`.
  - `test_crag_stops_at_first_strong_step`: fake returns 1 hit until the budget is relaxed → `relaxations == ["budget"]`, `crag_triggered`.
  - `test_crag_never_relaxes_safety`: for every constraint the fake receives during CRAG, each safety field equals the original (field by field over the Global Constraints list).
  - `test_siblings_from_catalog_prefixes`: `sibling_prefixes("Cakes > Kapruka Cakes > Loaf Cakes", {...})` returns the other `Cakes > Kapruka Cakes > …` leaves only.
  - `test_zero_hits_after_all_steps_is_honest`: always empty → `CatalogResult(hits=[], weak=True)` (Review Focus 3).
  - `test_result_cache_hits_within_ttl` (fake clock).
- [ ] **Step 2: Run** — Expected: FAIL.
- [ ] **Step 3: Implement.** `all_prefixes` defaults to every `category_prefixes` value in `data/catalog_enriched.json` (loaded once). The retry uses `crag.catalog_retry_k`.
- [ ] **Step 4: Run** — Expected: PASS; `make test`.
- [ ] **Step 5: Commit** `feat(phase3): catalog search tool with CRAG relaxation`.

### Task 5: Catalog agent (including "same as last year")

**Files:** Create `src/concierge/agents/catalog_agent.py`; Test `tests/agents/test_catalog_agent.py`.

**Interfaces:**
- Consumes: `CatalogSearchTool` (Task 4), `AgentState`, `PastGiftOutcome` (Task 1), `resolve_recipients` (Task 3).
- Produces: `CatalogAgent(tool: CatalogSearchTool, get_product: Callable[[str, TurnConstraints | None], dict | None])` with `.run(state) -> CatalogResult`. `get_product(id, constraints)` returns the payload if the product exists and (when constraints are given) passes `build_filter`; the default implementation uses Qdrant `retrieve` / `scroll` by the UUID5 point id.
- Past-gift status rules: in catalog and passes filter → `available` (first hit); not in catalog → `not_in_catalog`; out of stock → `out_of_stock`; price over `budget_max_lkr` → `over_budget`; otherwise → `unsafe` with `detail` naming the matched allergen / rule (compare the unfiltered payload's `allergens`, `may_contain_allergens`, `ingredient_flags`, `toxic_to_pets`, `age_restricted` with the constraints).

- [ ] **Step 1: Write failing tests**: available past gift comes first; nut cake for a nut-allergic recipient → `status == "unsafe"`, `"nuts" in detail`, and the search ran with the gift's name; out-of-stock → `out_of_stock`; the agent never imports or calls the web-search module (assert with a monkeypatched `concierge.tools.web_search.TavilySearch.search` that raises).
- [ ] **Step 2: Run** — FAIL. **Step 3: Implement.** **Step 4: Run** — PASS; `make test`.
- [ ] **Step 5: Commit** `feat(phase3): catalog agent with past-gift lookup`.

### Task 6: CAG cache

**Files:** Create `src/concierge/tools/cag_cache.py`; Test `tests/agents/test_cag_cache.py`.

**Interfaces:**
- Produces: `CagEntry(question, answer, sources: list[str], kind: Literal["stable","time_sensitive"], created_at: datetime, expires_at: datetime)`; `is_time_sensitive(question: str, flag: bool) -> bool` (keywords from settings, plus any date like `12/25`, `25th`, `December 25`); `cacheable(*, intents: list[str], answer: str, sources: list[str], personal_terms: list[str], product_names: list[str], shown_products: int) -> tuple[bool, str]`; `CagCache(client=None, embed_fn=embed, now_fn=…)` with `.lookup(question) -> CagEntry | None` (cosine ≥ `cag.threshold`, `kind="passage"` both sides, deletes expired entries it meets), `.save(question, answer, sources, kind) -> bool` (TTL from settings; TTL 0 → not saved), `.purge_expired() -> int`.

- [ ] **Step 1: Write failing tests** (in-memory `QdrantClient(":memory:")` with the `text` vector schema and a fake embedder): hit above threshold; miss below; expired entry ignored and removed; time-sensitive TTL 3 h vs stable 168 h; TTL 0 → `save` returns False; `cacheable` rejects: intents `["faq","catalog_search"]`, a non-kapruka source, `Rs 4,500`, `LKR`, `$12`, a profile name/relation ("Nimali", "your wife"), a catalog product name, any shown product.
- [ ] **Step 2: Run** — FAIL. **Step 3: Implement.** **Step 4: Run** — PASS; `make test`.
- [ ] **Step 5: Commit** `feat(phase3): CAG cache with expiry and save rules`.

### Task 7: Tavily web search and FAQ RAG helpers

**Files:** Create `src/concierge/tools/web_search.py`, `src/concierge/tools/faq_search.py`; Modify `src/concierge/llm/prompts.py` (`kapruka-faq-rewrite`); Test `tests/agents/test_web_search.py`, `tests/agents/test_faq_search.py`.

**Interfaces:**
- Produces: `TavilySearch(api_key: str | None, *, client_factory=TavilyClient, usage_path: Path, today_fn)` with `.search(query: str) -> list[WebHit]` (`include_domains=["kapruka.com"]`, `max_results=tavily.max_results`; drops results whose host is not `kapruka.com` or a subdomain; returns `[]` and does not count when the key is empty, the limit is reached or the client raises) and `.calls_today() -> int` (counter file `{date, calls}`, Asia/Colombo date, reset on a new day). `faq_rag(question: str, k: int, search_fn=search_faq) -> list[FaqHit]`; `is_weak_faq(hits: list[FaqHit]) -> bool` (empty or top score < `crag.faq_min_score`); `rewrite_query(question: str, chat_json_fn=chat_json) -> str` (schema `RewriteOut(query: str)`, generation name `faq_query_rewrite`; on `LLMError` returns the question).

- [ ] **Step 1: Write failing tests**: domain filter; counter increments, stops at the limit, resets next day; raising client → `[]`, counter unchanged (Review Focus 4); empty key → `[]` and the factory is never called; `is_weak_faq`; rewrite fallback on error.
- [ ] **Step 2: Run** — FAIL. **Step 3: Implement.** **Step 4: Run** — PASS; `make test`.
- [ ] **Step 5: Commit** `feat(phase3): Tavily search with daily limit and FAQ RAG helpers`.

### Task 8: FAQ agent

**Files:** Create `src/concierge/agents/faq_agent.py`; Test `tests/agents/test_faq_agent.py`.

**Interfaces:**
- Consumes: `CagCache` (6), `TavilySearch`, `faq_rag`, `is_weak_faq`, `rewrite_query` (7), `FaqResult`, `AgentState`, `Draft` (1).
- Produces: `FaqAgent(cag: CagCache, web: TavilySearch, rag_fn=faq_rag, rewrite_fn=rewrite_query)` with `.run(state, *, allow_cag: bool = True, allow_web: bool = True) -> FaqResult` and `.save_to_cag(state, draft: Draft, result: FaqResult) -> bool` (uses `cacheable`; personal terms = every recipient key, relation, name and alias in the profile; product names = names of this turn's catalog hits).
- Order: CAG (if allowed) → RAG k=5 → weak → rewrite + RAG k=`crag.faq_retry_k` → still weak and `allow_web` → Tavily; limit reached or empty → `incomplete=True`. Spans `cag_lookup`, `faq_search`, `faq_crag`, `web_search`.

- [ ] **Step 1: Write failing tests**: cache hit returns `cag_hit=True` and RAG is not called; strong RAG → no rewrite, no Tavily; weak twice → Tavily called once, `tavily_called`; `allow_web=False` (low-confidence mode) → no Tavily, no CAG; limit reached → `incomplete`; `save_to_cag` refuses when the answer names the recipient.
- [ ] **Step 2: Run** — FAIL. **Step 3: Implement.** **Step 4: Run** — PASS; `make test`.
- [ ] **Step 5: Commit** `feat(phase3): FAQ agent (CAG, RAG, CRAG, Tavily)`.

### Task 9: Router

**Files:** Create `src/concierge/agents/router.py`; Modify `src/concierge/llm/prompts.py` (`kapruka-router-system`); Test `tests/agents/test_router.py`.

**Interfaces:**
- Consumes: `RouteDecision` (1), `RecallResult`, `Turn`, `UserProfile`.
- Produces: `clean_search_text(text: str) -> tuple[str, list[str]]` (removes "no X", "without X", "X-free", "X free", "allergic to X", "not X", "avoid X"; returns the cleaned text and the removed words normalised by the allergen synonym map; other removed words are dropped); `memory_brief(recall: RecallResult, profile: UserProfile | None, turns: list[Turn]) -> str`; `Router(chat_json_fn=chat_json, settings=None)` with `.run(message: str, recall: RecallResult, profile: UserProfile | None, turns: list[Turn], now: datetime) -> RouteDecision` (generation `router`).
- Post-processing: clean `search_text` and add removed allergens to `exclude_allergens`; drop a `delivery_date` before today; `LLMError` → `RouteDecision(intents=["direct"], confidence=0.0, clarify="Sorry, could you say that again in a few words?")`; confidence < `router.min_confidence` and the intents are not exactly `faq`/`catalog_search` → `["direct"]` with `clarify` from the LLM's reasoning (keep `faq`+`catalog_search` for the both-free-searches mode, design §5.2).
- Prompt (version 1): today's date and weekday in Asia/Colombo; the five intents with the guide's examples plus multi-intent, "make it cheaper", "the second one", "amma", "same as last year"; rules: no negative words in `search_text`, repeat allergies/diets/avoided ingredients stated earlier in the chat (from the brief's recent turns) into `constraints`, `time_sensitive` for FAQ, `perishable` for logistics-only questions.

- [ ] **Step 1: Write failing tests** with a fake `chat_json_fn` returning prepared `RouteDecision`s: `clean_search_text("nut-free chocolate cake no eggs") == ("chocolate cake", ["nuts", "eggs"])`; LLM put "no nuts" in `search_text` → cleaned and nuts added to `exclude_allergens`; past date dropped; LLM error → direct + clarify; low confidence → direct; `faq`+`catalog_search` low confidence kept; the prompt passed to the fake contains today's date and an allergy stated in an earlier short-term turn ("she's allergic to sesame").
- [ ] **Step 2: Run** — FAIL. **Step 3: Implement.** **Step 4: Run** — PASS; `make test`.
- [ ] **Step 5: Commit** `feat(phase3): router with search_text cleaner`.

### Task 10: Direct agent and Synthesiser

**Files:** Create `src/concierge/agents/direct_agent.py`, `src/concierge/agents/synthesiser.py`; Modify `src/concierge/llm/prompts.py` (`kapruka-synthesiser-system`); Test `tests/agents/test_synthesiser.py`.

**Interfaces:**
- Consumes: `AgentState`, `Draft`, `DirectResult`, `CatalogResult`, `LogisticsResult`, `FaqResult` (1); `UNVERIFIED_INGREDIENTS_WARNING` (prompts.py).
- Produces: `DirectAgent().run(state) -> DirectResult` (no LLM; a note listing past gifts and the turn's recipients); `Synthesiser(chat_json_fn=chat_json, settings=None)` with `.run(state) -> Draft` (generation `synthesiser`), `.enforce_rules(draft: Draft, state) -> Draft`, `.fallback(state) -> Draft` (plain text from tool results when the LLM fails), and `shown_products(draft: Draft, state) -> list[ShownProduct]`.
- `enforce_rules`: drop `product_ids` not in this turn's catalog hits; keep at most `synthesiser.max_products`; for each kept unverified product when the turn has any allergen constraint (`TurnConstraints.has_allergen_constraints()`), append `UNVERIFIED_INGREDIENTS_WARNING` + its URL if the URL is not already in the answer.

- [ ] **Step 1: Write failing tests**: unknown id dropped; warning appended once with the URL for an unverified product and an allergic recipient, not appended when there are no allergen constraints; fallback answer contains real names and LKR prices and no other products; the prompt the fake receives contains the past-gift outcome detail ("contains nuts") and a stale fact's confirm hint.
- [ ] **Step 2: Run** — FAIL. **Step 3: Implement.** **Step 4: Run** — PASS; `make test`.
- [ ] **Step 5: Commit** `feat(phase3): direct agent and synthesiser with code rules`.

### Task 11: Reflect slot and Orchestrator

**Files:** Create `src/concierge/agents/reflection.py`, `src/concierge/orchestrator.py`; Test `tests/test_orchestrator.py`.

**Interfaces:**
- Consumes: everything above; `Recall`, `ProfileStore`, `FactEmbeddingCache`, `ShortTermMemory`, `Turn`, `Distiller` (Phase 2); `tracing.trace_turn`, `tracing.score_trace`, `tracing.get_trace_url`.
- Produces: `reflect(state: AgentState, draft: Draft) -> ReflectResult` (Phase 3: always `passed=True`); `Orchestrator(*, store, recall, router, catalog, logistics, faq, direct, synthesiser, distiller, st_factory=ShortTermMemory, settings=None)` and `Orchestrator.default()` (real components); `.run_turn(user_id: str, session_id: str, message: str, *, now: datetime | None = None, on_event: Callable[[StepEvent], None] | None = None) -> TurnResult`; `.wait_for_background(timeout: float | None = None) -> None`; `.close()`.
- Loop (design §5.9): wait for the same session's pending Distill (≤ `distill_wait_s`) → recall → router → `build_constraints` → dispatch in a `ThreadPoolExecutor(orchestrator.max_workers)`: catalog / faq (with `allow_cag=False, allow_web=False` in the low-confidence both-search mode) / logistics general; then `logistics.check_products` on the catalog hits → synthesiser → `reflect` → `faq.save_to_cag` when allowed → short-term `add_turn` → submit Distill to a single-worker executor (per-session future kept). Each step: `StepEvent` + `on_event`. Trace scores `router_confidence`, `cag_hit`, `catalog_crag_triggered`, `faq_crag_triggered`, `tavily_called`. A specialist exception becomes `error` on its result and a `StepEvent(status="error")`; the turn still answers.
- `preference_update` only → no specialists, Synthesiser confirms.
- Synthesiser `LLMError` → `synthesiser.fallback(state)`; router errors are already handled inside the router (Task 9).

- [ ] **Step 1: Write failing tests** with fakes for every component: a catalog+logistics turn runs both, events in order `recall, route, constraints, catalog, logistics, synthesise, reflect, save_memory`; a raising catalog agent → answer still returned, event status `error`; a `faq` turn never calls the catalog agent and a `catalog_search` turn never calls the FAQ agent's web path; Distill runs after the answer (fake distiller records that `run_turn` had returned); a second turn in the same session waits for a slow fake Distill (Review Focus 5); an allergy stated in the message reaches the catalog agent's constraints.
- [ ] **Step 2: Run** — FAIL. **Step 3: Implement.** **Step 4: Run** — PASS; `make test`.
- [ ] **Step 5: Commit** `feat(phase3): reflect slot and orchestrator`.

### Task 12: Calibration, notebook 04, prompts, docs

**Files:** Create `eval/crag_calibration.json`, `notebooks/04_orchestration_and_reflection.ipynb` (built by a builder script in the scratchpad like notebooks 02–03); Modify `config/settings.yaml` (`crag.catalog_min_score`, `crag.faq_min_score`), `README.md`, `docs/superpowers/plans/2026-12-06-00-roadmap.md`; Test `tests/test_notebooks_clean.py` (existing) covers the notebook.

- [ ] **Step 1: Calibration data.** `eval/crag_calibration.json`: ≈20 catalog queries labelled `answerable` / `not_answerable` (e.g. "chocolate birthday cake" vs "PlayStation 5 console") and ≈15 FAQ questions labelled the same (e.g. "can I pay cash on delivery" vs "do you deliver to Maldives by drone").
- [ ] **Step 2: Measure.** A notebook cell prints `top_text_cosine` (catalog, empty constraints) and the top `search_faq` score for each, per label, and the midpoint between the lowest answerable and highest not-answerable score. Write the chosen values into `settings.yaml` with a comment naming the notebook; record them in the ledger.
- [ ] **Step 3: Notebook 04** covering design §5.10 items 1–5 with the real LLM (≈40 calls, < US$0.02) and ≤ 3 Tavily calls; assert routing accuracy ≥ 80 % on ≥ 15 messages, a CAG hit on the reworded question, `tavily_called` on the unanswerable one, and an unchanged Tavily counter after the product question. No images shown.
- [ ] **Step 4: Run** `make prompts` (upload router, synthesiser, faq-rewrite prompts), then `make check` — Expected: tests pass and all 5 notebooks PASS.
- [ ] **Step 5: Docs.** README: Phase 3 section (how to run a turn, notebook 04, the assumptions: holidays not modelled, towns not mapped to districts, Tavily daily limit). Roadmap row 3 → done with the numbers.
- [ ] **Step 6: Commit and push** `feat(phase3): calibration, notebook 04, docs`.

## Final review

Whole-branch review with `superpowers:requesting-code-review` (fresh reviewer, most capable model), the spec, this plan's Review Focus, and the ledger's `Ruling:` lines.
