# Phase 3 — Specialist Orchestration: Design

**Date:** 2026-12-09
**Status:** draft, for user approval (builder check done 2026-12-09; its 4 questions are answered in §5.3 and §5.4 as decisions)
**Binding spec:** the local build guide `CLAUDE.md` §6 (architecture: orchestrator loop, retrieval paths, RAG/CRAG/CAG, tracing) and §7 Phase 3, plus §8 (coding standards, required tests). This document does not repeat those sections; it records the decisions they leave open, the interfaces to the Phase 2 code, and the order of work. Where this document and the guide disagree, the guide wins unless a line here says "decision" and gives a reason.

## 1. Intent

Phase 3 makes the agent act (30 of 100 marks). One user turn goes: Recall → Router → turn constraints → the needed specialists (Catalog, Logistics, FAQ, Direct) in parallel → Synthesiser → answer → save short-term memory → Distill in the background.

The reason it matters: the brief's customer says *"a cake for my wife's birthday this Sunday, same as last year"*. The agent must understand that one message (product + recipient + date + history), search only real Kapruka products with the wife's allergy already applied, check delivery to her district by Sunday, and write one honest answer. General questions ("can I pay cash on delivery?") go to a separate FAQ path that may use a cache and, as a last resort, Tavily on kapruka.com, but a product question never does.

## 2. Goals, non-goals, anti-goals

**Goals**
- Everything in CLAUDE.md §7 Phase 3 "Done when": notebook `04_orchestration_and_reflection.ipynb` shows correct routing for at least 15 different messages (including `faq` and multi-intent), a catalog CRAG retry, an FAQ answer from the cache, from FAQ RAG and from Tavily, and that a product question never reaches Tavily.
- The §8 tests that belong to Phase 3 (list in §10).
- `Orchestrator.run_turn(...)` works end to end on the real catalog and seeded profiles, so Phase 4 only adds Reflect/Revise and Phase 6 only adds the API and UI.

**Non-goals (later phases)**
- The LLM critic, the code safety check and Revise (Phase 4). Phase 3 leaves a **Reflect slot** (§5.9) that passes every draft.
- FastAPI, SSE and the React UI (Phase 6). Phase 3 emits the step events the API will stream.
- Evaluation scenarios and metrics (Phase 5). Phase 3 records the LangFuse scores they will read.

**Anti-goals (a failure even if it "works")**
- A product, price, stock state or delivery promise that did not come from Qdrant or `delivery_rules.json`.
- A product search that calls Tavily, or a CRAG retry that relaxes an allergy, diet, avoided ingredient, pet, pollen, age or stock rule.
- An allergy stated in the current message that is not already applied to this turn's search.
- Negative words ("no nuts", "nut-free") in `search_text`.
- A cached FAQ answer that contains personal data, a product, a price or stock, or a non-kapruka.com source; any CAG use on a product, logistics, preference or profile turn.
- An unverified-ingredient product shown to an allergic recipient without the fixed warning line and link.
- Any agent framework (hard rule, 50% penalty).

## 3. Constraints

- Plain Python: classes and functions, `concurrent.futures.ThreadPoolExecutor` for parallel specialists and for the background Distill. No framework.
- **New dependency: `tavily-python`** (on the allowed list; FAQ path only). Nothing else.
- LLM: `chat_json` from `llm/client.py` (pydantic validation + one retry) for the router, synthesiser and FAQ query rewrite. Model from `.env` (today `openai/gpt-4o-mini` through OpenRouter).
- All new thresholds in `config/settings.yaml`; all prompts in `llm/prompts.py` with name + version, uploadable to LangFuse.
- Budget: about 2 LLM calls per turn (router + synthesiser), 3 when the FAQ rewrite runs, + 1 background Distill. Notebook 04 ≈ 40 calls ≈ under US$0.02. Tavily at most `tavily.max_calls_per_day` (20); the notebook uses ≤ 3.
- Time zone: Asia/Colombo for "today", "this Sunday", cut-off hours.

## 4. Approaches

1. **One orchestrator class with small agents (chosen).** `orchestrator.py` runs the fixed loop of CLAUDE.md §6; each specialist is a small class with one `run(state) -> update` method; tools are plain functions. Matches the guide's folder structure and the course's router pattern; easy to trace, test and extend in Phase 4.
2. **LLM tool-calling loop** (the LLM decides which tools to call, repeatedly). More flexible, but less predictable, more LLM calls (cost), harder to guarantee "a product question never reaches Tavily", and it drifts towards what a framework does. Rejected.
3. **Router + one big "do everything" agent.** Fewer files, but mixes product, delivery and FAQ rules in one prompt, which makes the safety and CAG rules hard to test. Rejected.

## 5. Design

### 5.1 Files

```
src/concierge/state.py                 + RouteParams, RouteDecision, AgentState, StepEvent, TurnResult;
                                          TurnConstraints gains exclude_colours (decision, §5.3)
src/concierge/agents/router.py         Router.run(state) -> RouteDecision
src/concierge/agents/constraints.py    build_constraints(route, recall, profile) -> TurnConstraints
src/concierge/agents/catalog_agent.py  CatalogAgent.run(state) -> CatalogResult   (search + catalog CRAG)
src/concierge/agents/logistics_agent.py LogisticsAgent.run(state) -> LogisticsResult
src/concierge/agents/faq_agent.py      FaqAgent.run(state) -> FaqResult           (CAG → RAG → FAQ CRAG → Tavily)
src/concierge/agents/direct_agent.py   DirectAgent.run(state) -> DirectResult    (memory only, no LLM)
src/concierge/agents/synthesiser.py    Synthesiser.run(state) -> Draft
src/concierge/agents/reflection.py     Reflect slot: pass-through in Phase 3 (Phase 4 fills it)
src/concierge/tools/catalog_search.py  cached search + relaxation steps (uses memory/long_term.search_catalog)
src/concierge/tools/delivery_check.py  delivery_check(...) -> DeliveryResult      (pure code)
src/concierge/tools/faq_search.py      FAQ RAG + rewrite retry (uses memory/long_term.search_faq)
src/concierge/tools/cag_cache.py       lookup / save / purge on the existing `cag_cache` collection
src/concierge/tools/web_search.py      Tavily, include_domains=["kapruka.com"], daily counter
src/concierge/orchestrator.py          Orchestrator.run_turn(...) -> TurnResult
notebooks/04_orchestration_and_reflection.ipynb
```

### 5.2 Router

- One `chat_json` call (generation `router`) returning `RouteDecision` exactly as in CLAUDE.md §7 Phase 3, with these **additions to `params`** (decision: the guide's shape cannot express them):
  - `time_sensitive: bool` (FAQ, from the guide's text),
  - `repeat_past_gift: bool` — "same as last year / the same one again",
  - `perishable: bool | null` — for a logistics-only question ("can a cake reach Jaffna tomorrow?"), so delivery can be checked with no product.
- Prompt input: today's date and weekday in Asia/Colombo; the user message; recalled memory in short form (recipient keys, relations, aliases, districts, budgets, allergy names, past gifts with dates, the last shown products with prices); the guide's examples plus multi-intent, "make it cheaper", "the second one" and alias ("amma") examples.
- `search_text` is cleaned by code after the LLM (backstop, decision): phrases like "no X", "without X", "X-free", "allergic to X", "not X" are removed; the removed allergen words are added to `exclude_allergens` if the LLM missed them.
- Fallbacks: invalid JSON after the client's one retry → `direct` with one short clarifying question. Confidence < `router.min_confidence`: if the top two intents are `faq` and `catalog_search`, run **both free searches** (catalog + FAQ Qdrant; no CAG, no Tavily) and let the Synthesiser use what is relevant or ask; otherwise → `direct` + one clarifying question.
- Relative dates are resolved by the router into `delivery_date` (YYYY-MM-DD); code checks it parses and is not in the past (else it is dropped and the answer asks).

### 5.3 Turn constraints

`build_constraints(route, recall, profile) -> TurnConstraints` merges the router's constraints with the matched recipient's profile, using the roles in `config/profile_mapping.yaml`. The current message wins for this turn (e.g. a new allergy stated now is in the router's `exclude_allergens`). Nothing is written to disk.

| Profile fact | Becomes |
|---|---|
| allergies, severity severe or unknown | `exclude_allergens` + `exclude_allergens_strict` |
| allergies, severity mild | `exclude_allergens` |
| household_allergies | `household_exclude_allergens` (shared food only, via `build_filter`) |
| dietary | `dietary` (all required) |
| avoid_ingredients | `exclude_ingredients`; `alcohol` also adds `wine_spirits` to `exclude_families` |
| health_flags: diabetic | `dietary += sugar_free` (food only — see below) |
| health_flags: pregnant | `exclude_ingredients += alcohol`, `exclude_families += wine_spirits` |
| pollen_or_fragrance_sensitive | `exclude_fragrant = true` and `exclude_families += flowers_plants` (decision: pollen comes from any flower, scented or not) |
| pets | `exclude_toxic_to_pets` |
| birth_year / age_group | `age_group`; `allow_age_restricted` only if the router set it **and** the recipient is not a child |
| gender | `gender` (products tagged `any` still pass) |
| disliked_colours | **new field `exclude_colours`** (decision: profile_mapping gives it the filter role, but `TurnConstraints` had no field for it; `build_filter` adds a must-not on `colours`) |
| avoid_families | `exclude_families` |
| budget_lkr for the route's occasion, else default | `budget_max_lkr` unless the router set one |
| sizes, language | not filters (critic-only after the alignment); passed to the Synthesiser |

- Diets apply only to food (already true in `build_filter` via `contains_food`).
- **Several recipients in one turn** (decision, builder check): the safety fields of **every** recipient named this turn (router's recipient + every Recall match + any alias the router resolved) are merged as a union: allergies (strictest severity wins), household allergies, diets, avoided ingredients, pets, pollen, and the youngest age group. Fit fields (budget, gender, colours) come from the router's main recipient only. `build_constraints(route, recall, profile)` takes all of them from `recall.recipients` + `route.params.recipient`.
- **Facts said earlier in this chat, not yet saved** (decision, builder check; CLAUDE.md §6 step 3): two guards. (1) The orchestrator waits for the previous turn's background Distill of the **same session** before Recall (it usually finishes during the user's typing time; a timeout of `orchestrator.distill_wait_s`, 20 s, then continues). (2) The router sees the recent short-term turns and is told to repeat in `constraints` any allergy, diet or avoided ingredient stated earlier in the chat; a test covers it.
- Recipient: `route.params.recipient` resolved through aliases; else the first recipient Recall matched. **Summary mode** (no recipient found): every recipient's allergies are **not** applied as filters (it may not be for them), but the Synthesiser is told they exist and asks who the gift is for when the request is for food (decision: applying every family member's allergies to every search would hide most of the catalog; asking is safer and still honest).

### 5.4 Catalog agent and catalog CRAG

- `search_catalog(search_text, constraints, top_k=catalog_search.top_k)` from Phase 2, behind a small in-process result cache keyed by `search_text` + the constraints' JSON (TTL `catalog_search.result_cache_ttl_s`).
- **Weak** = fewer than `crag.catalog_min_results` hits, **or** the best dense `text` cosine among the filtered results is below `crag.catalog_min_score` (decision, builder check: the fused RRF score cannot be used — qdrant-client scores rank 1 as 1/(1+k) with k=2, so the top fused score is always ≥ 0.5 and a 0.30 test never fires). The text cosine comes from one extra text-only query with the same filter and limit 1 (cheap, no LLM).
- **Calibration (in scope, decision):** both `crag.catalog_min_score` and `crag.faq_min_score` were set in Phase 0 before the bge-small index existed. The plan includes a small calibration step: about 20 catalog queries and 15 FAQ questions labelled "answerable / not answerable", their top cosines printed, and the thresholds in `settings.yaml` set between the two groups. The table goes into notebook 04.
- **CRAG retry (one retry pass, no LLM)**: k = `crag.catalog_retry_k`, then relaxation steps in this order, each a new search, stopping at the first result that is not weak:
  1. budget + `crag.budget_relax_pct` %,
  2. Kapruka category: siblings under the same parent (from `taxonomy_raw.json`) → the whole parent → drop the category but keep the family,
  3. drop `colours` (and `product_types`).
  Allergens, strict and household allergens, dietary, ingredients, pets, fragrance, excluded families, age rules and stock are **copied unchanged** into every step (a test checks this field by field).
- Still weak → return what exists with `weak=True`; the Synthesiser says so honestly ("I found only one nut-free cake in your budget").
- **Same as last year**: when `repeat_past_gift`, take the recipient's latest past gift for the occasion (else any latest). Look it up by product id in Qdrant **with the turn's filter**. If it passes (in stock, safe), it is the first result. If not, a second lookup **without the filter** finds the reason: `not_in_catalog`, `out_of_stock`, `over_budget` or `unsafe: <allergen / rule>` (decision, builder check: "not available" would be untrue for a cake that is on sale but now unsafe). Then search with its name + product type under the turn's filter; the reason goes to the Synthesiser ("Last year's cake contains nuts, so here is a nut-free chocolate cake instead").
- **Seed fix (decision, builder check):** the seeded wife's past birthday gift (`cake00ka002186`, Signature Opera Chocolate Cake) is tagged `nuts` in the enriched catalog, which contradicts the brief ("the nut-free chocolate one"). The seed is changed to a verified nut-free chocolate cake in stock, `cake00ka002136` "Simple Joy Chocolate Cake 1KG" (allergens gluten, dairy, eggs; ingredients verified), so the brief's headline scenario works. The nut cake stays available as a test of the `unsafe` reason.
- **"Make it cheaper / the second one"** is solved by the router from the last shown products (budget below the cheapest shown, or the referenced product's id/name in `search_text`).
- Returns `CatalogResult{hits, weak, crag_triggered, relaxations: list[str]}`. Never calls Tavily (test).

### 5.5 Logistics agent

`delivery_check(district, *, perishable, target_date, now) -> DeliveryResult{district, feasible, earliest_date, same_day, reason, source, assumed}` on `data/delivery_rules.json` (25 districts; 11 from Kapruka pages, 14 marked `assumption`):
- unknown district → not feasible, reason "unknown district" (the answer asks for it); district names are matched case-insensitively with a few spelling variants (decision: towns → districts is not attempted in Phase 3; "Colombo 07" maps to Colombo because the district name is in it).
- not deliverable, or perishable and `perishables_allowed` false → not feasible.
- earliest date = today if `same_day_available` and now (Asia/Colombo) is before `order_cutoff_hour`, else today + `standard_delivery_days` (one more day if past the cut-off). Holidays and Poya days are not modelled (assumption, listed in the README).
- feasible = earliest ≤ target date (no target → feasible, earliest date given).
- The agent runs it per shown product (perishable from the payload) when there are products, else once with the router's `perishable`. District comes from the router, else the recipient's profile, else the sender's. The Catalog and Logistics agents run in parallel; per-product checks run after the catalog result (cheap, pure code).

### 5.6 FAQ agent (CAG → RAG → CRAG → Tavily)

1. **CAG lookup** (span `cag_lookup`): embed the question (`kind="passage"`, symmetric), search `cag_cache`, cosine ≥ `cag.threshold` and not expired → return the cached answer and sources, no LLM. Expired entries found on the way are deleted.
2. **RAG** (span `faq_search`): `search_faq(question, k=5)`.
3. **FAQ CRAG** (span `faq_crag`): top score < `crag.faq_min_score` → one rewrite (generation `faq_query_rewrite`) and search with k = `crag.faq_retry_k`; still weak → **Tavily** (span `web_search`) with `include_domains=["kapruka.com"]`, `max_results=3`; results whose URL is not on kapruka.com are dropped.
4. Tavily daily limit: a counter in `data/tavily_usage.json` (`{date, calls}`, Asia/Colombo date). At the limit → no call; answer from the chunks and say it may be incomplete.
5. **CAG save** (span `cag_save`) after Reflect passes, only when **all** hold: intents are exactly `[faq]`; every source URL is on kapruka.com; the answer has no price/currency pattern (`Rs`, `LKR`, `USD`, `$` + digits), no product id or catalog product name, no recipient name/relation/alias from the profile, no shown products. `kind` = `time_sensitive` if the router flag is set or the question matches `cag.time_sensitive_keywords` (new setting: today, tomorrow, this week, now, tonight, a date, poya, avurudu, christmas, vesak, delay, closed, closure, holiday); TTL from settings, 0 → not saved.

### 5.7 Direct agent

No LLM call of its own (decision: saves a call). It passes the recalled memory (past gifts, profile facts) to the Synthesiser, which answers greetings and memory questions ("what did I send my mother last time?") from it. `preference_update` turns also take this path: the Synthesiser confirms in one short line; Distill saves after the reply.

### 5.8 Synthesiser

- One `chat_json` call (generation `synthesiser`) returning `Draft{answer: str, product_ids: list[str], asked_question: bool}`.
- Input: the message, recalled memory (structured facts, soft facts, stale facts for one confirm question), the route, the tool results only: products (id, name, price in LKR, availability, URL, `ingredients_verified`, allergens, delivery result), FAQ chunks or Tavily results with URLs, CRAG notes (weak, relaxations), logistics results.
- Rules in the prompt: use only the given products and facts; prices in LKR; at most 3 products; give FAQ source links; one short confirmation line for any new recipient fact; one confirm question for stale facts; honest "found only…" when weak; no invented delivery promises.
- **Code after the LLM (decision: safety by code, not by prompt):**
  - `product_ids` not in this turn's tool results are dropped (grounding).
  - For every shown product with `ingredients_verified: false` when the recipient (or household, for shared food) has any allergy, the fixed warning line from `prompts.py` with that product's URL is appended if it is missing (Phase 2 spec §8 item 4).
  - Shown products become `ShownProduct`s for short-term memory and the UI cards.

### 5.9 Orchestrator and the Reflect slot

```
Orchestrator.run_turn(user_id, session_id, message, *, now=None, on_event=None) -> TurnResult
```
1. `tracing.trace_turn(session_id, user_id, tags=intents)`; `recall` (Phase 2 `Recall.run`).
2. `router` → `build_constraints`.
3. `dispatch`: the needed agents in a `ThreadPoolExecutor` (Catalog ∥ Logistics ∥ FAQ; Direct is instant). Each agent call is wrapped: an exception becomes a result with `error` and a fallback note for the Synthesiser ("product search is unavailable right now"); the turn never crashes.
4. `synthesiser` → **Reflect slot**: `reflect(state, draft) -> ReflectResult{passed: True, violations: []}` in Phase 3. Phase 4 replaces this one function (critic + safety check + Revise loop) without touching the orchestrator.
5. Answer returned; `save_memory` writes the turn (with shown products and recipients) to short-term memory; `cag_save` if allowed.
6. `distill` is submitted to a single-worker background executor (so two Distills never overlap) after the answer; `Orchestrator.wait_for_background()` is for notebooks and tests.
- Every step appends a `StepEvent{step, status, summary, latency_ms}` and calls `on_event` (the Phase 6 SSE hook). LangFuse spans and generations use the guide's names; trace scores: `router_confidence`, `cag_hit`, `catalog_crag_triggered`, `faq_crag_triggered`, `tavily_called`. (`reflection_*` scores come in Phase 4.)
- `TurnResult{answer, products, route, constraints, events, usage, trace_url}`.

### 5.10 Notebook 04

Runs on the real index and seeded profiles, with the real LLM:
1. A routing table of ≥ 15 messages (catalog, faq, logistics, preference_update, direct, multi-intent, alias "amma", "same as last year", time-sensitive FAQ) with expected vs got intents and an accuracy line.
2. A catalog CRAG retry (a narrow request in a tiny budget) showing the relaxation steps and that allergy filters stayed.
3. The same FAQ question three ways: the first from FAQ RAG, a reworded one from CAG (cache hit), and one the pages cannot answer → Tavily with kapruka.com links.
4. A product question with the Tavily counter before/after unchanged.
5. Three end-to-end turns (the brief's "cake for my wife this Sunday, same as last year", a household-allergy cake, a delivery question) with the step events printed.

## 6. Settings added

```yaml
cag:
  time_sensitive_keywords: [today, tomorrow, tonight, this week, now, poya, avurudu, christmas, vesak, delay, closed, closure, holiday]
crag:
  catalog_relax_steps: [budget, category, colours]   # order of soft relaxations
synthesiser:
  max_products: 3
orchestrator:
  max_workers: 3
  distill_in_background: true
  distill_wait_s: 20
tavily:
  max_results: 3
  usage_path: data/tavily_usage.json
```

## 7. Error handling

- LLM errors in the router → `direct` + clarifying question; in the synthesiser → a plain fallback answer built by code from the tool results (product names, prices, links) so the user still gets real data.
- Qdrant/index errors → catalog result with `error`; the answer says search is unavailable.
- Tavily errors or no key → treated like the daily limit.
- LangFuse down → tracing is already a no-op.

## 8. Order of work

1. State models + settings + `exclude_colours` in `build_filter`; the seed fix (§5.4) and `make seed`.
2. `delivery_check` + Logistics agent.
3. `build_constraints`.
4. Catalog tool + CRAG + Catalog agent (incl. same as last year).
5. CAG cache, FAQ search + rewrite, Tavily tool, FAQ agent.
6. Router (+ search_text cleaner).
7. Direct agent + Synthesiser (+ code rules).
8. Reflect slot + Orchestrator (+ background Distill, same-session wait, events, tracing scores).
   CRAG threshold calibration (§5.4) runs once steps 4–5 exist, before the notebook.
9. Prompts uploaded (`make prompts`), notebook 04, README, roadmap.

## 9. Left to the builder

Exact prompt wording and examples; internal helper names; how the search_text cleaner's patterns are written; the notebook's exact messages (as long as §5.10's cases are covered); log wording.

## 10. Tests (from CLAUDE.md §8, Phase 3 share)

Routing product vs FAQ (fake LLM); router JSON validation and fallbacks; search_text never keeps negative words; an allergy stated in the same message is in this turn's constraints and the search excludes it; constraint building per row of §5.3 (including household on shared food only, pollen, pregnant, diabetic, disliked colours, child + age-restricted); catalog CRAG never relaxes a safety field and never calls Tavily; CRAG's category step uses siblings from `taxonomy_raw.json`; same-as-last-year returns the past product when it passes the filter and a similar one when not; the delivery tool (same day before/after cut-off, perishables, unknown district, far district by tomorrow); CAG expiry, time-sensitive TTL and the never-cache-personal/price/product rules; Tavily daily limit and domain filter; synthesiser drops unknown product ids and adds the warning line; orchestrator runs the specialists, survives a failing tool, emits events, and runs Distill after the answer; age-restricted products are never returned unless allowed.

## 11. Open questions for the user

- None for the design itself. Separate pending items: (a) bouquets without named flowers counted as pet-safe; (b) whether the crawler may click Kapruka's "I'm over 18" button to crawl liquor.
