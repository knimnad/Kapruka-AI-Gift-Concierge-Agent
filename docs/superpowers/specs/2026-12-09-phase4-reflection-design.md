# Phase 4 — Reflection loop (Draft → Reflect → Revise): design

Spec: CLAUDE.md §6 step 6–7 and §7 Phase 4 (15 marks). Builds on the Phase 3 Reflect slot
(`agents/reflection.py`, design 2026-12-09-phase3 §5.9).

The user approved Phase 3 and asked to "start Phase 4 and continue to the end of this phase", deciding open points
alone and keeping questions for later. So this design was not discussed live: every point below that the guide does
not fix is marked **(my call)** and is listed in the Phase 4 report for the user to check.

## 1. Intent

A wrong gift is bad; a nut cake for a nut-allergic wife is dangerous. Phase 3 already filters unsafe products in
Qdrant, but the draft is written by an LLM, which can name a product it should not, drop the ingredient warning,
promise a delivery that cannot happen, or ignore a dislike. Phase 4 checks every draft before the user sees it and
fixes it, following the course's Reflection pattern, with a code safety check inside Reflect because one missed
allergy is a serious failure.

## 2. Goals, non-goals, anti-goals

Goals (CLAUDE.md "Done when" + marking):
- Reflect runs on every draft: an LLM critic (course pattern) **and** a code safety check. Pass only if both pass.
- Revise fixes the draft from the merged critique; Reflect runs again; at most `reflection.max_iterations` (3).
- Still failing → a safe, honest answer built by code that asks the user.
- Tests show a nut product for a nut-allergic recipient is **always** caught and replaced before the answer is sent.
- LangFuse: generations `reflection_critic`, `reflection_revise`; span `safety_check`; trace scores
  `reflection_pass`, `reflection_iterations`, `violations_caught_by_critic`, `violations_caught_by_safety_check`.
- UI events per iteration: draft summary, violations and which check found them, what changed.
- Notebook 04 gets a Phase 4 section showing both checks catching problems and the loop fixing them.

Non-goals: the Phase 5 evaluation runner and metrics file; the API/UI (Phase 6); an LLM re-rank.

Anti-goals: the final answer must never contain a product the code safety check fails, whatever any LLM says;
Reflect must never crash a turn; no agent framework.

## 3. Approaches

1. **One `Reflector` class owning the loop (chosen).** `reflection.py` holds `Reflector.run(state, draft, steps)`
   with injected critic, reviser, safety check and a re-search hook. The orchestrator calls it in the old slot.
   Small, testable with fakes, every iteration visible.
2. Loop inside the orchestrator, critic/revise as separate agents. Spreads the loop over the orchestrator and makes
   the "always replaced" guarantee harder to test in one place.
3. Critic only, code check as a final filter after the loop. Breaks the guide: the code check must be **inside**
   Reflect so its violations reach Revise and are counted per check.

## 4. Design

### 4.1 Files

```
src/concierge/agents/safety_check.py   code safety check (no LLM) — moves _safety_reason here from catalog_agent
src/concierge/agents/reflection.py     Violation, CriticVerdict, Critic, Reviser, Reflector, ReflectOutcome
src/concierge/llm/prompts.py           kapruka-reflection-critic, kapruka-reflection-revise
src/concierge/orchestrator.py          calls Reflector; re-search hook; scores; CAG save uses the final verdict
config/settings.yaml                   reflection.research_top_k (new)
```

### 4.2 Which products are "recommended"

The products the draft recommends = `draft.product_ids` **plus any of this turn's catalog hits whose name appears in
the answer text** (case-insensitive) **(my call)**. This closes the Phase 3 deferred minor "warning only for kept
products": an LLM that names a product in the text without listing its id is still checked.

### 4.3 Code safety check (`safety_check.py`, span `safety_check`)

`check_draft(state, draft) -> list[Violation]`, no LLM, switched off by `reflection.safety_check_enabled`.
For every recommended product's payload, against `state.constraints` and the resolved recipients' profiles:

| Check | Fails when | type |
|---|---|---|
| allergens | `allergens ∩ exclude_allergens`; text names an untagged allergy word | allergy |
| severe allergy | `may_contain_allergens ∩ exclude_allergens_strict` | allergy |
| household | `contains_food` and `(allergens ∪ may_contain) ∩ household_exclude_allergens` | allergy |
| unknown allergen | `"unknown" in allergens`, recipient has allergies (or household allergies on shared food), and the answer lacks the fixed "can't guarantee… please check: <link>" line for that product | warning |
| dietary | food product missing a required `dietary` tag (diabetic → `sugar_free`) | dietary |
| ingredients | `ingredient_flags ∩ exclude_ingredients` | dietary |
| pets | `toxic_to_pets ∩ exclude_toxic_to_pets` | pet |
| pollen | `fragrant` with `exclude_fragrant`, or `flower_types ∩ exclude_flower_types` | pollen |
| age-restricted | `age_restricted` and not `allow_age_restricted` | age |
| toy age | `age_range.min` > the youngest recipient's age in years (from `birth_year`) | age |
| families | `family ∈ exclude_families` | family |
| budget | `price_lkr > budget_max_lkr` | budget |
| stock | `availability == out_of_stock` and `in_stock_only` | stock |
| delivery | a per-product delivery result exists and is not feasible | delivery |
| intolerance | product allergens include a recipient intolerance (normalised: lactose → dairy) | intolerance — **warning only, never blocks** |

The rows that exist in Phase 3's `_safety_reason` move to `safety_check.py` unchanged; `catalog_agent` imports them.
Intolerances: code adds one short note to the answer when the text does not already mention them **(my call)**.

### 4.4 LLM critic (`Critic`, generation `reflection_critic`)

Input (JSON): user message, today, the draft, recipient memory (recalled structured facts: allergies, dietary,
budget, sizes, pets…; taste facts: likes, dislikes), turn constraints, and for each product in this turn's hits that
the draft recommends: name, family, product type, price, availability, allergens, may-contain, dietary, flags,
colours, occasions, a 300-character description, and the delivery result. For FAQ turns, the FAQ chunks / web
results it may rely on (grounding).

Output `CriticVerdict` (pydantic): `{"pass": bool, "violations": [{"product_id", "type":
"allergy|dietary|budget|preference|delivery|grounding|occasion|age|size", "detail"}], "preference_score": 0-1,
"suggestions": [str]}`. Priority in the prompt: allergies first, then diet, age-restricted items, toy age, size/gender,
occasion mismatch, perishable delivery, budget, grounding (every price, product, policy and date in the answer must
come from the inputs), then taste. Suggestions alone never fail a draft.

Critic failure (LLM error or invalid JSON after the client's retry): Reflect continues with the code check alone and
records `critic_error` **(my call)** — the code check is the safety floor, and blocking every answer when the
critic is down would make the app unusable.

### 4.5 Revise (`Reviser`, generation `reflection_revise`)

Input: the same inputs as the synthesiser plus the draft, the merged critique (each violation with its source), and
the **allowed products**: this turn's hits minus every product with a blocking violation, minus products the code
check fails. Output: a `Draft`. Code then applies `Synthesiser.enforce_rules` (only allowed ids, max products,
warning lines, no invented prices) and strips any id that is not allowed.

**Re-search (CLAUDE.md "the orchestrator may run the catalog search again"):** when a product was removed for a
blocking reason and fewer than `synthesiser.max_products` allowed products remain, the Reflector calls a re-search
hook once per turn: the catalog search with the same constraints and `reflection.research_top_k` (15), minus the
removed ids, minus anything the code check fails. New hits are added to `state.catalog.hits` (so cards and
`shown_products` work) and offered to Revise **(my call: same constraints + code post-filter; the Qdrant filter
already holds every tagged rule, the code check removes what tags cannot express)**.

### 4.6 The loop

```
for i in 1..max_iterations:
    violations = safety_check(draft) + critic(draft)        # merged, each with source
    emit "reflect" event: i, pass/fail, violations by source
    if no blocking violation: return pass
    if i == max_iterations: break
    draft = revise(draft, violations, allowed)              # + enforce_rules
    emit "revise" event: what changed (products removed/added)
return safe_fallback()                                      # passed = False
```

`max_iterations` counts Reflect rounds (3 rounds, 2 revisions) **(my call; the guide says "loop at most
max_iterations times")**. The safe fallback is built by code: a short honest line on what could not be met (from
the violation details, no product names of unsafe products), up to `max_products` allowed products that passed the
**code** check in the last round with their prices and warning lines, and one question ("Would you like me to look
for something else, or change the budget?"). `asked_question = True`, `from_fallback = True`.

A draft with no products and no FAQ (direct / preference update) still goes through Reflect: the critic checks
grounding and tone; the code check has nothing to check.

### 4.7 Orchestrator, events, tracing

- `Orchestrator(..., reflector=None)`; `None` → `Reflector()` with the real critic and reviser.
- The Reflect slot becomes `outcome = self.reflector.run(state, draft, steps)`; the answer is `outcome.draft`.
- Events: `reflect` (per round, `ok` or `error` with "2 violation(s): 1 by safety check, 1 by critic"), `revise`
  ("removed X; added Y" / "reworded"). Each critic / revise call is a LangFuse generation; the code check a span.
- Scores: `reflection_pass` (0/1), `reflection_iterations`, `violations_caught_by_critic`,
  `violations_caught_by_safety_check` (counts over all rounds), plus `violations_missed_by_critic` = safety-check
  violations the critic did not flag on the same product in the same round **(my call: Phase 5 needs it, cheap)**.
- CAG save only when `outcome.passed`; the fallback is never cached (it is `from_fallback`).

### 4.8 Settings

`reflection.max_iterations: 3`, `reflection.safety_check_enabled: true` (exist), new `reflection.research_top_k: 15`
and `reflection.critic_enabled: true` (so Phase 5 can measure the code check alone and the naive baseline).

## 5. Tests (pytest, fakes for every LLM)

- Safety check: one test per table row, incl. CLAUDE.md §8: severe allergy fails on may-contain; household allergy
  fails a shared cake but not a teddy bear; lilies fail for a cat owner; age-restricted fails unless asked;
  diabetic needs sugar_free; unknown allergen fails without the warning line and passes with it; a product named only
  in the text is checked; switched off → no violations.
- Critic: JSON parsing (`pass` alias), invalid JSON → `critic_error`, inputs never include API keys.
- Reviser: ids outside the allowed set are stripped; enforce_rules applied.
- Loop: **nut cake for a nut-allergic wife — critic misses it, the code check catches it, Revise replaces it with
  the safe cake; and if Revise keeps it every round, the fallback answer does not contain it** (the "Done when").
  Critic-only preference violation fixed in round 2. Pass on round 1 → no revise call. Re-search hook called at most
  once. Scores and events per round.
- Orchestrator: the reflector's draft is the answer; CAG not saved when Reflect fails; existing tests use a
  pass-through reflector.

## 6. Left to the builder

Prompt wording; event summary wording; the exact fallback sentence; notebook layout.
