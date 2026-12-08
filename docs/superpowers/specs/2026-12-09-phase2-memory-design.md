# Phase 2 — Cognitive Memory: Design

**Date:** 2026-12-09
**Status:** draft, for user approval
**Binding spec:** the local build guide `CLAUDE.md` §4 (stack), §6 (architecture: Recall, Distill, retrieval paths, embedding cache), §7 Phase 2 (2a–2e) and §8 (coding standards, required tests). This document does not repeat those sections; it records the decisions they leave open and the order of work. Where this document and the guide disagree, the guide wins unless a line here says "decision" and gives a reason.

## 1. Intent

Phase 2 gives the agent its memory (30 of 100 marks):

1. **Product knowledge (2a + 2b).** Every crawled product gets clean, filterable tags: family, product type, occasions, allergens, colours, sizes and more. The tags come from Kapruka's own data (breadcrumb, listing names, specs, picture reads) and keyword rules, then go into Qdrant so the agent can search by text, by picture likeness and by keyword, with hard safety filters.
2. **Short-term memory (2c).** The last turns of a chat and the last products shown.
3. **Recipient profiles (2d).** "Wife, severe nut allergy, likes dark chocolate", loaded by Recall before every turn and updated by Distill after every turn.
4. **Evidence for the report (2e).** The embedding experiment and the labelled recall test, which set the Recall values in `settings.yaml`.

The reason this matters: the brief's story is a bot that forgets an allergy. Memory that loads safety facts every time, and a catalog that says "unknown" instead of "safe", are the core of the project.

## 2. Goals, non-goals, anti-goals

**Goals**
- Everything in CLAUDE.md §7 Phase 2 "Done when", plus the §8 tests that belong to Phase 2.
- Notebooks `02_ingest_and_rag.ipynb` and `03_memory.ipynb` run top to bottom with clear outputs.
- `make ingest` rebuilds `catalog_enriched.json` and the Qdrant collections from `catalog.json` in one command; `make seed` resets demo profiles.

**Non-goals (later phases)**
- Router, turn-constraint building from a `RouteDecision`, catalog CRAG, FAQ CRAG, Tavily, CAG read/write logic (Phase 3). Phase 2 only creates the `cag_cache` collection and provides the search primitives CRAG will call.
- The Reflect safety check (Phase 4). Phase 2 provides the product attributes and profile roles it will read.
- The LLM enrichment fallback (step 5): built behind `enrichment.llm_fallback: false`, never run without the user's cost approval.

**Anti-goals (a failure even if it "works")**
- A food or beauty product with no allergen evidence tagged as having no allergens (an empty, "safe" list).
- A product whose ingredients are not listed, shown to an allergic recipient without the "can't guarantee, please check: <link>" warning (§8).
- Any safety fact found by similarity search, inferred by Distill, or removed or downgraded without the user clearly saying so.
- A product, price or past gift that is not in the crawled catalog.
- Storing religion, diagnoses outside the fixed `health_flags` list, phone numbers or street addresses.
- Any agent framework (hard rule, 50% penalty).

## 3. Constraints

- **Plain Python only.** New dependency: `qdrant-client` (allowed list). **Decision:** `rank-bm25` is not needed. The guide asks for BM25 sparse vectors "(FastEmbed)", and FastEmbed's `Qdrant/bm25` sparse model plus Qdrant's IDF modifier gives exactly that, inside the same hybrid query. The earlier chat message said both would be added; only `qdrant-client` is.
- **One text model everywhere:** `embed(texts, kind)` from `llm/client.py` (bge-small, 384-dim, query prefix from settings). CLIP is a separate space, used through a new `embed_image()` / `embed_text_for_images()` pair in `llm/client.py`.
- **Qdrant local mode allows one process at a time.** Code opens the client through one factory (`QDRANT_MODE=local|url`), and notebooks close it at the end. Tests use Qdrant's in-memory mode (`QdrantClient(":memory:")`), never the real `./qdrant_data`.
- **GPU is busy until the picture run ends.** FastEmbed runs on CPU, so the code can be written and tested now. The final enrichment and indexing run, and both notebooks' final runs, wait until the vision → catalog → report run has written the final `catalog.json`.
- **Do not touch `data/image_reads.json` or `data/catalog.json` while the vision run is going.** Phase 2 code only reads `catalog.json`.
- All thresholds and sizes go in `settings.yaml`. All mappings and word lists go in `config/*.yaml`, not in code. All prompts go in `llm/prompts.py` with a name and version.
- LLM cost: only Distill calls an LLM in Phase 2 (gpt-4o-mini, a few calls in notebook 03 and live tests, well under $0.05 in total). No other paid calls.

## 4. Approaches considered

**Order of work.**

| Option | Trade-off |
|---|---|
| A. Memory first (2c, 2d, rules config), then enrichment + Qdrant (2a, 2b) after pictures — **chosen by the user** | Uses the waiting time for work that needs no picture reads. The rules config, written first, is shared by enrichment and by Recall's topic step, so it is designed once. |
| B. Strict guide order 2a → 2b → 2c → 2d → 2e | Blocks on the picture run for hours. |
| C. Two separate plans (memory, then catalog) | Two final reviews, and the shared config would be designed twice. |

The user approved A (2026-12-09) as **one plan in two parts**: Part A (rules config, short-term memory, profiles, Recall, Distill, the experiment) can run now. Part B (enrichment, Qdrant indexing, FAQ chunks, notebook 02, alignment) is built after Part A; its final data run waits for the picture run.

**Sparse keyword branch.** FastEmbed `Qdrant/bm25` + Qdrant IDF (chosen: one query, one fusion, no extra dependency) vs `rank-bm25` in Python (a second search outside Qdrant, with hand-made fusion and no payload filters).

**Where the safety rules for search live.** One shared function that turns a `TurnConstraints` object into a Qdrant filter (chosen), versus each caller building filters itself. The shared function is the single place the "unknown counts as unsafe" rule lives.

## 5. Design

### 5.1 Files

```
config/taxonomy.yaml          families, family attributes, product types, Kapruka → family mapping, listing-word classes, price bands
config/tag_rules.yaml         keyword dictionaries: allergens, may-contain phrases, ingredient flags, pet-toxic plants, colours, flowers, materials, gender/age words, units, synonyms
config/profile_mapping.yaml   every profile field → group, role(s), product attribute, topic list, related_topics, opposite pairs
src/concierge/state.py        TurnConstraints (pydantic; the router's constraints shape from CLAUDE.md Phase 3)
src/concierge/ingest/
  rules_config.py             pydantic loaders for the three YAML files (fail loudly on a bad file)
  taxonomy.py                 category_path + listings → family, product_type, occasions, vendor, colour, flower_type, collection
  tag_rules.py                keyword tagging per family, with tag_source
  enrich.py                   catalog.json → catalog_enriched.json (+ coverage report; LLM fallback stub, off)
  image_embed.py              CLIP image vectors for each product's main image
  faq_chunks.py               heading-aware FAQ chunking
  indexer.py                  build the Qdrant collections + data/index_manifest.json
  alignment.py                profile ↔ catalog attribute coverage
src/concierge/memory/
  vector_store.py             Qdrant client factory (local | url), collection names
  long_term.py                hybrid catalog search (text + CLIP + BM25, RRF), FAQ search, filter builder
  short_term.py               session buffer
  semantic.py                 profile models + ProfileStore (read, atomic write, lock)
  fact_embeddings.py          profile_embeddings.json cache
  recall.py                   hybrid Recall
  distill.py                  trigger check, extract, decide add / overwrite / skip
data/seed_profiles.json       pristine demo users (committed); `make seed` copies it to recipient_profiles.json
eval/recall_set.json          ~20 labelled messages
eval/recall_eval.py           Recall@k and precision for the 2e comparison
notebooks/02_ingest_and_rag.ipynb, notebooks/03_memory.ipynb
```

### 5.2 Part A — rules config (shared)

- **Families** exactly as listed in CLAUDE.md 2a Step 1, each with its attribute list from the Step 2 table. Families with no crawled products (`grocery`, `wine_spirits`, `food_restaurant`, `pet_care`, `religious`, `automobile`, `sports_fitness`, `health_wellness`) stay defined, so the config is complete and safety defaults still apply if they are crawled later.
- **Kapruka → family mapping** is an ordered list of `category_path` prefix rules; the longest matching prefix wins. The real data has "container" top levels that are occasions or collections, not products (`Anniversary Products > Jewellery`, `Gift Products > Combogifts`, `Bouquet Products > …`, `Teddy Products > Softtoy`, `Giftset > Gift Sets For Her`). For these, the family comes from level 2 and the container name becomes an occasion or collection (`Anniversary Products` → occasion `anniversary`; `Gift Sets For Her` → gender `female`). Unmatched paths map to `other` and are listed in the enrichment report.
- **Listing words** (1,037 distinct listing names) are sorted by word lists into `occasion`, `vendor`, `colour`, `flower_type`, `collection` and gender/age hints. Vendor also comes from known vendor level-2 names (`Cakes > Colombo Hilton`, `Cakes > Java`, `Cakes > Cinnamon Grand`, `Flowers > Malshan Flora` …).
- **Price bands** (decision; LKR, editable in taxonomy.yaml): budget < 3,000; mid 3,000–9,999; premium 10,000–24,999; luxury ≥ 25,000.
- **Topics** for taste facts = the family names + `hobby`, `colour`, `style`, `brand`, `general`. Topic keywords for Recall's topic step come from the family keyword lists in taxonomy.yaml (one source for enrichment and Recall).
- **profile_mapping.yaml** holds, for every field in the CLAUDE.md 2d table: `group`, `roles` (subset of filter / safety / rank / wording / recall_lookup), `product_attribute`, `stale_key` (into `profile.stale_after_days`) where relevant, plus `related_topics`, `opposite_pairs` and the allowed Distill `field` list. A test checks every profile field in the pydantic model has an entry with at least one role, and the other way round.

### 5.3 Part A — short-term memory (2c)

- `ShortTermMemory(session_id, sessions_dir)`. A turn = `{user, assistant, recipients: [names], shown_products: [{id, name, family, price_lkr}], at}`.
- Keeps the last `short_term.max_turns`; `recent(token_budget)` returns the newest turns that fit the budget, counted with tiktoken (`o200k_base`, decision: the encoding of gpt-4o-mini).
- `last_shown_products()` and `last_recipients()` serve "make it cheaper", "the second one" and Recall's fallback recipient.
- Persisted to `data/sessions/{session_id}.json` with the existing atomic writer. **Decision:** session ids must match `^[A-Za-z0-9_-]{1,64}$`; anything else is rejected, so a crafted id cannot write outside `data/sessions/`.
- A missing or corrupt session file starts an empty session with a warning (never crashes a chat).

### 5.4 Part A — recipient profiles (2d)

- **Models (pydantic)** exactly follow the CLAUDE.md 2d shape: `Fact` (value, source, confidence, added_at, last_confirmed, optional severity / member / topic), the groups `safety`, `fit`, `taste`, `logistics`, `occasions`, `past_gifts`, and the sender `user` block. Unknown keys are rejected on load, so a typo in a seed file fails a test instead of silently dropping a fact.
- **ProfileStore** loads `data/recipient_profiles.json`, gives read access to Recall, and write access only to Distill. Writes are atomic (temp file, then rename) and guarded by one process-wide lock, because Phase 3 runs Distill in a background thread; two Distills in a row must not lose each other's facts (each write re-reads under the lock).
- **Seeds (`data/seed_profiles.json`)**: five invented Sri Lankan senders, covering every case the guide names:
  1. Kasun — wife Nimali, **severe nut allergy**, likes dark chocolate, past gift last year = a real chocolate cake from the catalog with listed ingredients and no nut words; mother ("amma") in Kandy.
  2. Dilani — family cake for her husband; **son with a severe nut allergy** (household allergy on shared food).
  3. Ruwan — sister who owns a **cat** (no lilies), pink flowers.
  4. Priyanka — **diabetic father** in Galle (sugar-free only).
  5. Tharindu — daughter aged 7 with a **clothing size last confirmed over 120 days ago** (stale), and a toy age range.
  Every `past_gifts.product_id` must exist in `catalog.json` (a test checks this). Profiles contain no real people's data, and no phone numbers or addresses.
- **Fact embedding cache** follows the CLAUDE.md format exactly. `sync()` on start-up: re-embed everything if the model name differs, embed facts that are missing, drop entries whose fact is gone. Embed text = `recall.fact_embed_template` (decided by 2e).

### 5.5 Part A — Recall

Implements CLAUDE.md §6 "Hybrid Recall" step by step. Decisions the guide leaves open:

- **Recipient matching** is case-insensitive whole-word matching of `relation`, `name` and `aliases`, longest phrase first ("my wife" before "wife"). Several matched recipients are all loaded. No match → the last recipient in short-term memory → else the all-recipients safety summary.
- **Topic detection** uses the family keyword lists, plus the families of the last shown products, expanded once by `related_topics` (not transitively).
- **Budget:** `recall.token_budget × st_share` for short-term turns (newest first), `× lt_share` for facts. Structured safety facts are **never cut by the budget**: they are loaded first and counted, and if they alone exceed the share, the soft facts are dropped, not the safety facts.
- **Output:** a `RecallResult` with `recalled_st`, `recalled_structured`, `recalled_soft` and `used_facts` (`[{recipient, field, value, how: exact|topic|similarity}]`) for the UI badge and LangFuse. Traced as the `recall` span.

### 5.6 Part A — Distill

Implements CLAUDE.md §6 "Distill" step by step. Decisions:

- **Trigger check:** skip when the message is shorter than `distill.min_message_chars`, or is only a greeting/thanks (word list in tag_rules.yaml), or the turn was `direct` with no recipient matched. Skips are logged.
- **Extraction output schema:** `[{recipient, field, value, action: "add" | "remove", severity?, member?, topic?, product_id?}]`. `action: "remove"` is only honoured for an explicit user statement ("she's not allergic to nuts any more"); the prompt says so and gives an example. The reply that confirms the change is the Synthesiser's job (Phase 3); Distill returns a list of changes for it and for the UI "Memory saved" event.
- **Recipient keys (decision, from the builder check).** The key is a slug of the relation (`wife`, `mother`).
  - If a second, differently named person has the same relation, the key becomes relation plus name (`sister_ama`).
  - A fact about a new person ("my sister Ama is vegan") creates a new recipient.
  - When a message matches several recipients ("my sister" with two sisters), Recall loads all of them, and their safety facts are combined. The fact cache key uses this recipient key.
- **Past gifts:** the extractor may emit `field: "past_gifts"` with a `product_id` only from the products shown in this turn; code drops it unless the id exists in the catalog.
- **Synonym map** for structured values (nut/nuts/peanuts → nuts; amma/ammi/mom stay as aliases) lives in tag_rules.yaml, shared with enrichment.
- Decision rules (new / update / duplicate, opposite-field check, safety exception, severity only up) exactly as the guide's table. Every change returns `{recipient, field, old, new, action}` and is logged in the trace. Traced as the `distill` span with a `distill_facts` generation. Prompt `kapruka-distill-facts` v1 in `llm/prompts.py`.

### 5.7 Part B — enrichment (2a)

- `enrich.py` reads `catalog.json` and writes `catalog_enriched.json`: every original field plus the common attributes, the family attributes, `category_prefixes`, `tag_source` per attribute and `tag_confidence`. Pure functions, no network, re-runs in seconds.
- Source order for every attribute: specs → breadcrumb → listings → name and bullets → description → picture read (the guide's order). Picture-read allergens may add, never remove.
- Safety defaults as Step 4: wine/tobacco/adult always `age_restricted: true`; conflicting ingredients are both kept.
- **What "unknown" means (decision, from the builder check).** `allergens` is a list, and `"unknown"` in it means "we could not check every allergen". A product counts as fully checked only when it has a real ingredient list (a `Key Ingredients` or similar spec line). Then an allergen word missing from that list means "not present". Without an ingredient list, the product gets the allergen words that were found **plus** `"unknown"`. For example, "rich butter cream cake" with no ingredient list gives `["dairy", "unknown"]`. So a cake that mentions butter but never lists its ingredients is never treated as nut-free. Only the ~53 food products with ingredient lists get `ingredients_verified: true`. The others can still be shown, but with a warning (§8).
- **Which products carry allergen tags (decision).** Allergen tags are given by what the product *contains*, not only by its family:
  - Every product in a food family gets them, and `fruit_veg` is added to the food families: 36 of the 69 fruit baskets mention nuts.
  - Every beauty product gets them too.
  - So does any product whose name, category or listings say it includes food (cake, chocolate, fruit, hamper, "combo" with a food word). These include the "Cake And Flower" and "Chocolate And Teddy" combos, chocolate gift sets and personalised chocolates.
  - Products with no food or beauty content get `allergens: []` with `tag_source.allergens = "not_applicable"`. So no product is ever missing the field, and a Qdrant `must_not` cannot let an untagged item through.
- `same_day_available` is true only when a listing or collection says same-day; otherwise false with `tag_source: "default"` (decision: never claim same-day without evidence).
- Output also writes `reports/enrichment_report.json`: coverage per attribute and family with sources, and the list of `other`-family paths.
- **Manual check of 50 random products** (for the report): notebook 02 prints a fixed-seed sample of 50 with their tags; Claude checks each against the product's own text and image read, records results in `reports/enrichment_manual_check.csv`, and the notebook shows the accuracy estimate. The user can spot-check any row.

### 5.8 Part B — Qdrant (2b)

- **`kapruka_catalog`**, one point per product (point id = UUID5 of the product id): named dense vectors `text` (384, cosine) and `image` (512, cosine, only when an image file exists), sparse vector `sparse` (BM25, IDF modifier). Payload = the enriched product. Payload indexes on every field listed in the guide.
- **Text card** = name, category path, product type, brand, key specs, occasions, first ~300 characters of the description, and the picture-read caption (decision on length, so the card stays inside the model's 512-token window).
- **`search_catalog(search_text, constraints: TurnConstraints, top_k, branches) -> list[CatalogHit]`** uses the Query API: one `prefetch` per enabled branch (text with `kind="query"`, CLIP text encoder against `image`, BM25 against `sparse`), each with the same filter and `catalog_search.prefetch_k`, fused with RRF. Branch on/off switches from settings (needed for the Phase 5 ablation). Weights are not used (decision: plain RRF; Qdrant RRF has no branch weights; the guide's "weights" setting becomes on/off).
- **`TurnConstraints` (decision).** It keeps every field of the router's Phase 3 `constraints` shape, plus two fields that the single `exclude_allergens` list cannot express:
  - `exclude_allergens_strict`: allergens of severe allergies, and of allergies whose severity is `unknown`. Unknown severity is treated as severe, the safe default.
  - `household_exclude_allergens`: these apply only to shared food, meaning the families listed under `shared_food_families` in profile_mapping.yaml (cakes, hampers/combos, chocolates, food, fruit).
  
  The router fills only its own fields. Phase 3's constraint builder fills the two extra ones from the profile.
- **`build_filter(constraints) -> Filter`** is the one place search safety lives. Its rules:
  - Any listed allergen is excluded.
  - For allergens in the strict list (and for household allergens, on shared food only, through a nested filter), products whose `may_contain_allergens` include them are excluded too.
  - Products tagged `unknown` are **not** excluded; they are shown with a warning (user decision, §8).
  - Also: dietary required, ingredient flags, pet toxicity, fragrance, families, age-restricted unless allowed, max budget, in stock, same-day, and the Kapruka category via `category_prefixes`.
- **`kapruka_faq`**: heading-aware chunks of the 20 FAQ pages (split on headings, then by paragraph to ≤ 350 tokens), heading path as `section`, plus `url` and `title`. `search_faq(question, k)`.
- **`cag_cache`**: created empty with the text-vector schema; used in Phase 3.
- **`data/index_manifest.json`**: model names, dims, point counts, catalog file hash, built_at. A search on an index whose text model differs from `.env` raises a clear error asking for `make ingest`.

### 5.9 Part B — alignment

`alignment.py` computes, for each profile field with a `filter` role, the share of products in its families that have a value for the matching attribute. Fields below `profile.min_attribute_coverage` are downgraded to critic-only by editing `profile_mapping.yaml` once (a recorded decision in the plan's ledger); a test recomputes coverage from the committed `catalog_enriched.json` and checks the YAML agrees. Safety fields are never downgraded. The table goes into notebook 02 and the report.

### 5.10 Part A — 2e evidence

- **Embedding experiment** in notebook 03: the guide's pairs plus a few Sri Lankan ones ("lives in Kandy" / "lives in Galle"), cosine table, and the conclusion for `distill_dup_threshold`.
- **Labelled recall test:** `eval/recall_set.json` (~20 messages over the seeded profiles: general, specific, follow-up). `eval/recall_eval.py` scores the guide's three comparisons (value vs topic+value text, with vs without query prefix, similarity-only vs topic-first). Final values are written into `settings.yaml` and shown as a table.

### 5.11 Tracing and errors

- Spans `recall`, `save_memory`, `distill`, `catalog_search`, `faq_search`; generation `distill_facts`. No `.env` value enters a trace.
- Missing Qdrant collection, missing profile file or missing cache never crash a chat: search returns an empty list with a logged error; profiles start empty; the cache rebuilds.

### 5.12 Make targets and notebooks

- `make ingest` → enrich + index. `make seed` → copy seeds, rebuild the fact cache.
- Notebook 02: taxonomy mapping, enrichment coverage table, manual-check accuracy, index stats, example hybrid searches with filters (including a nut-allergy filter and a "Hilton cakes" category filter), a text-only vs hybrid example, an FAQ search.
- Notebook 03: each tier on its own (short-term, profile read, Recall with the "allergy loaded even when not mentioned" case, Distill on a few turns including the roses negation case), the embedding table and the recall-test table.

### 5.13 Data files, ids and `make check` (decisions, from the builder check)

- `catalog.json` is committed at the end of Phase 1 (Task 11, already planned), and `catalog_enriched.json` is committed in Part B. Product ids come from the product URL/SKU, and the last catalog stage only merges picture reads, so ids are stable. Seeds pick their past-gift ids from the current catalog in Part A. A test checks every seed id against the committed catalog, so any change is caught at once.
- Tests that read the real catalog files run on the committed files; they do not skip. All other tests use small fixtures and Qdrant `:memory:`.
- Notebook 03 makes real gpt-4o-mini calls for Distill: about 5 calls, under $0.01 per `make check`. This is the same kind of small live cost as notebook 00.
- Notebook 02 builds the index itself if `index_manifest.json` is missing or does not match `catalog_enriched.json`; otherwise it reuses it. So `make check` passes on a clean checkout. It is only slower the first time, about 10–15 minutes on CPU for the CLIP image vectors.

## 6. Left to the builder

- Exact word lists in the YAML files, grown from the real catalog (the plan names the minimum entries the tests need).
- Exact seed profile text and which real cake is the "last year" gift, within the rules above.
- The 20 recall-test messages and their labels.
- Internal helper names not listed in §5.

## 7. Done when

Phase 2 is done when all of these are true:
- CLAUDE.md Phase 2 "Done when" is met.
- Every Phase 2 test named in CLAUDE.md §8 exists and passes.
- `make check` passes with notebooks 01–03.
- `make ingest` and `make seed` work from a clean `qdrant_data/`.
- The README lists the new commands and assumptions.

## 8. User decision: unknown ingredients are shown with a warning, not blocked (2026-12-09)

**Why it changed.** The guide disagrees with itself here:
- The 2d table blocks "unknown" products only for severe allergies.
- Phase 4 blocks them for any allergy.

Under the strict reading, a nut-allergic recipient could get almost no food and no beauty gifts. In the catalog, 203 perfumes and cosmetics have no ingredient list, and only ~53 food products have one.

**The user decided:** when the agent cannot confirm a product's ingredients, it may still show it. It must say plainly that it cannot guarantee the ingredients because the page does not list them. It must also give the product link and ask the user to check on kapruka.com.

**How it works** (the user's rule, plus three safety limits as my call):
1. **A named allergen always blocks.** If the page, the specs or the picture read names the allergen, the product is filtered out, as before. "May contain X" also blocks for severe allergies and for allergies with unstated severity, and for household allergies on shared food.
2. **Unknown does not block; it warns.** Every enriched product gets `ingredients_verified: true | false` (true only with a real ingredient list, §5.7). `build_filter` does not exclude `unknown`.
3. **Checked products come first** (my call). When the turn has allergy constraints, `search_catalog` sorts verified products ahead of unverified ones in the fused list. An unverified product is never the only pick unless nothing verified matches.
4. **The warning is enforced by code, not left to the LLM** (my call, for Phase 3/4). The Synthesiser must put a fixed warning line and the product URL next to each unverified product shown to an allergic recipient. The warning text lives in `prompts.py`: "I can't guarantee the ingredients of this one: the Kapruka page does not list them. Please check here before ordering: <url>". The Phase 4 safety check fails a draft that shows an unverified product to an allergic recipient without that line and link. So the guide's Phase 4 rule "unknown allergen + allergies = fail" becomes "unknown allergen + allergies + no warning = fail".
5. **Recorded as a design change.** It goes into the roadmap's "Design changes approved" list and into CLAUDE.md §6/§7 (2a Step 4, 2d table, Phase 4) when the plan starts. The report's risks section explains it.
