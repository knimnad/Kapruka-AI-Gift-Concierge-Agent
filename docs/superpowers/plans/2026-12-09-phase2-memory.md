# Phase 2 — Cognitive Memory Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the agent's 3-tier memory: enriched catalog in Qdrant (text + CLIP + BM25), short-term session memory, recipient profiles with hybrid Recall and Distill, plus the 2e experiment and recall test.

**Architecture:** Plain Python modules under `src/concierge/ingest/` (catalog → enriched → Qdrant) and `src/concierge/memory/` (short-term, profiles, fact cache, Recall, Distill). All word lists and mappings live in three YAML files under `config/`, and all thresholds live in `settings.yaml`. Part A (Tasks 1–8) needs no picture reads. Part B (Tasks 9–15) is coded next. Task 16 is the final data run, and it waits for the picture run to end.

**Tech Stack:** Python 3.11, pydantic v2, PyYAML, FastEmbed (bge-small 384-d, CLIP ViT-B-32 512-d, `Qdrant/bm25` sparse), qdrant-client (new), tiktoken, numpy, loguru, LangFuse v4 via `concierge.tracing`, pytest.

**Spec:** `docs/superpowers/specs/2026-12-09-phase2-memory-design.md`, plus the local build guide `CLAUDE.md` §4, §6 (Hybrid Recall, Distill, embedding cache format, retrieval paths), §7 Phase 2 (2a–2e) and §8. The design doc wins where it says "decision" or "user decision".

## Global Constraints

- No agent frameworks (LangChain, LangGraph, CrewAI, LlamaIndex, AutoGen, Semantic Kernel). Orchestration is plain Python.
- New dependency allowed: `qdrant-client` only. Do not add `rank-bm25`: sparse vectors come from FastEmbed `Qdrant/bm25`.
- Use `.venv/Scripts/python.exe` for every command (the system python lacks the packages).
- Keys only from `.env` via `get_settings()`. Never print, log or trace `.env` values.
- One text embedding function, `concierge.llm.client.embed(texts, kind)`. Use `kind="query"` for asymmetric search queries and `kind="passage"` for stored text and symmetric comparisons. CLIP is used only through `embed_image` / `embed_text_for_images`.
- All thresholds go in `config/settings.yaml`. All word lists and mappings go in `config/taxonomy.yaml`, `config/tag_rules.yaml` and `config/profile_mapping.yaml`. All prompts go in `llm/prompts.py` (`register(Prompt(name="kapruka-…", version=N, text=…))`).
- Atomic JSON writes through `concierge.crawler.store.write_json_atomic`.
- Unit tests never touch the network, `./qdrant_data` or real keys. Qdrant tests use `QdrantClient(":memory:")`, and embedders are injected fakes.
- **Do not write `data/image_reads.json`, `data/catalog.json` or `data/crawl_state/` while background task `b0k0n2nae` (vision → catalog → report) runs.** Read-only access is fine.
- Safety rules (design §8, user decision 2026-12-09):
  - A named allergen always blocks.
  - `may_contain` blocks for strict allergies (severe or unstated severity) and for household allergies on shared food.
  - `"unknown"` never blocks. Instead it sets `ingredients_verified: false`, which causes a warning plus a link.
  - Verified products rank first when the turn has allergy constraints.
- Food and beauty products with no allergen evidence get `"unknown"` in `allergens`, never an empty list. Every enriched product has an `allergens` field.
- Distill never stores an inferred safety fact. Safety severity only goes up automatically, and safety facts are removed only on an explicit `action: "remove"`.
- Privacy: profiles never hold religion, diagnoses outside `health_flags` (`diabetic`, `pregnant`), phone numbers or street addresses.
- Commits end with the trailer `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Never commit `CLAUDE.md`, images, raw HTML, `crawl_state/`, `qdrant_data/` or `data/sessions/`.
- Work on `main`, as in Phases 0–1. A worktree would not see the untracked crawl data.

## Review Focus

1. **Session id with path characters** (`../x`, `a/b`, empty, longer than 64 characters) must be rejected with a `ValueError`, never written outside `data/sessions/`. Pinned in Task 3.
2. **A missing or corrupt** `recipient_profiles.json`, session file or `profile_embeddings.json` must start empty or rebuild with a warning, never crash a turn. Pinned in Tasks 2, 3 and 4.
3. **Two Distill writes in parallel threads** must keep both facts. Pinned in Task 2.
4. **A product with no `allergens` field must never slip past a `must_not` filter.** Every enriched product has the field, and `build_filter` is tested on a point without it. Pinned in Tasks 11 and 14.
5. **Recipient words must match whole words only.** "mother" must not match "grandmother", and "son" must not match "season" or "Sonali". When two recipients appear in one message, both are loaded. Pinned in Task 6.

---

## File map

| File | Responsibility |
|---|---|
| `config/taxonomy.yaml` | Families (attributes, food/beauty/perishable flags, topic keywords), Kapruka prefix → family rules, listing-word classes, vendors, product-type keywords, price bands, source confidence |
| `config/tag_rules.yaml` | Allergen words and negations, may-contain patterns, ingredient-spec keys, ingredient flags, pet-toxic plants, colours, flower types, materials, gender/age words, food-content words, synonyms, small talk, ambiguous single words |
| `config/profile_mapping.yaml` | Every profile field → group, roles, product attribute, stale key; topics, related_topics, opposite pairs, shared_food_families |
| `src/concierge/ingest/rules_config.py` | Pydantic loaders for the 3 YAML files |
| `src/concierge/memory/semantic.py` | Profile models + `ProfileStore` |
| `src/concierge/memory/tokens.py` | `count_tokens` (tiktoken `o200k_base`) |
| `src/concierge/memory/short_term.py` | Session buffer |
| `src/concierge/memory/fact_embeddings.py` | `profile_embeddings.json` cache |
| `data/seed_profiles.json`, `scripts/seed_profiles.py` | Demo users and `make seed` |
| `src/concierge/memory/recall.py` | Hybrid Recall |
| `src/concierge/memory/distill.py` | Trigger, extract, decide |
| `eval/recall_set.json`, `eval/recall_eval.py` | 2e recall test |
| `src/concierge/ingest/taxonomy.py` | Category/listing → family, type, occasions, vendor… |
| `src/concierge/ingest/tag_rules.py` | Keyword tagging |
| `src/concierge/ingest/enrich.py` | `catalog.json` → `catalog_enriched.json` + report |
| `src/concierge/memory/vector_store.py` | Qdrant factory + collection names |
| `src/concierge/ingest/faq_chunks.py` | Heading-aware FAQ chunks |
| `src/concierge/ingest/indexer.py` | Collections, points, manifest |
| `src/concierge/state.py` | `TurnConstraints` |
| `src/concierge/memory/long_term.py` | `build_filter`, `search_catalog`, `search_faq` |
| `src/concierge/ingest/alignment.py` | Profile ↔ catalog coverage |
| `notebooks/02_ingest_and_rag.ipynb`, `notebooks/03_memory.ipynb` | Submission notebooks |

Tests go in `tests/memory/` and `tests/ingest/`. Each directory has an empty `__init__.py`.

---

## Part A — runs now

### Task 1: Rules config (taxonomy + tag rules) and the design-change record

**Files:**
- Create: `config/taxonomy.yaml`, `config/tag_rules.yaml`, `src/concierge/ingest/rules_config.py`, `tests/ingest/__init__.py`, `tests/ingest/test_rules_config.py`
- Modify: `CLAUDE.md` (local, gitignored: §7 2a Step 4, the 2d table "allergies" row, Phase 4 safety-check sentence), `docs/superpowers/plans/2026-12-06-00-roadmap.md` ("Design changes approved")

**Interfaces:**
- Produces:
  - `FamilyDef(name: str, attributes: list[str], food: bool = False, beauty: bool = False, perishable: bool = False, keywords: list[str] = [])`
  - `CategoryRule(prefix: str, family: str, product_type: str | None = None, occasion: str | None = None, gender: str | None = None, collection: str | None = None, vendor: str | None = None)`
  - `TaxonomyConfig(families: dict[str, FamilyDef], category_rules: list[CategoryRule], listing_words: dict[str, dict[str, list[str]]], vendors: list[str], product_types: dict[str, list[str]], price_bands: dict[str, float], source_confidence: dict[str, float])`. The `listing_words` outer keys are `occasion`, `colour`, `flower_type`, `collection`, `gender`, `age_group`.
  - `TagRules(allergens: dict[str, list[str]], allergen_negations: dict[str, list[str]], may_contain_patterns: list[str], ingredient_spec_keys: list[str], ingredient_flags: dict[str, list[str]], pet_toxic: dict[str, list[str]], colours: list[str], flower_types: list[str], materials: list[str], gender_words: dict[str, list[str]], food_content_words: list[str], synonyms: dict[str, list[str]], small_talk: list[str], ambiguous_words: list[str])`
  - `load_taxonomy(path: Path = CONFIG/"taxonomy.yaml") -> TaxonomyConfig`
  - `load_tag_rules(path: Path = CONFIG/"tag_rules.yaml") -> TagRules`
  - `get_taxonomy()` and `get_tag_rules()`, both `lru_cache`d.
  - `normalise(value: str, rules: TagRules) -> str`: lower-case and strip, then map synonyms to their canonical key.
  - Every model uses `extra="forbid"`.

- [ ] **Step 1: Record the user decision.** Edit local `CLAUDE.md` in 3 places:
  - 2a Step 4: add after the "unknown" bullet: "Unknown is not blocking: the product gets `ingredients_verified: false`, and the answer must say the ingredients cannot be guaranteed and give the product link (user decision 2026-12-09)."
  - 2d table, allergies row: "if severe or severity unstated, also `may_contain_allergens`; `unknown` → warning + link, not a filter".
  - Phase 4 code safety check: replace "`unknown` allergen + recipient has allergies = fail" with "`unknown` allergen + recipient has allergies + no 'can't guarantee… check: <link>' line = fail".
  
  Append the same 3 lines to the roadmap's "Design changes approved" section with the date 2026-12-09.
- [ ] **Step 2: Write failing tests** in `tests/ingest/test_rules_config.py`:

```python
SPEC_FAMILIES = {"cakes_bakery","chocolates_sweets","flowers_plants","fruit_veg","food_restaurant","grocery",
  "hampers_combos","wine_spirits","clothing","fashion_accessories","jewellery_watches","beauty_fragrance",
  "health_wellness","electronics","home_lifestyle","toys_kids","baby_mother","books_stationery","sports_fitness",
  "personalized_gifts","vouchers","religious","pet_care","automobile","other"}

def test_families_are_exactly_the_spec_list():
    assert set(load_taxonomy().families) == SPEC_FAMILIES

def test_food_and_beauty_flags():
    fam = load_taxonomy().families
    assert {f for f, d in fam.items() if d.food} == {"cakes_bakery","chocolates_sweets","food_restaurant","grocery","hampers_combos","fruit_veg"}
    assert {f for f, d in fam.items() if d.beauty} == {"beauty_fragrance","health_wellness"}
    assert "allergens" in fam["fruit_veg"].attributes  # design §5.7: fruit baskets mention nuts

def test_every_category_rule_points_to_a_known_family():
    t = load_taxonomy()
    assert all(r.family in t.families for r in t.category_rules)

def test_price_bands_are_the_design_values():
    assert load_taxonomy().price_bands == {"budget": 0, "mid": 3000, "premium": 10000, "luxury": 25000}

def test_nut_words_cover_the_spec_list():
    nuts = set(load_tag_rules().allergens["nuts"])
    assert {"nut","nuts","almond","cashew","walnut","peanut","pistachio","hazelnut","pecan","macadamia","praline","marzipan","nougat"} <= nuts

def test_normalise_maps_synonyms():
    r = load_tag_rules()
    assert normalise(" Peanuts ", r) == "nuts" and normalise("NUT", r) == "nuts"

def test_unknown_key_fails_loudly(tmp_path):
    p = tmp_path / "t.yaml"; p.write_text("families: {}\nbogus: 1\n")
    with pytest.raises(ValidationError):
        load_taxonomy(p)
```

- [ ] **Step 3: Run them.** Run `.venv/Scripts/python.exe -m pytest tests/ingest/test_rules_config.py -v`. Expected: FAIL, `ModuleNotFoundError: concierge.ingest.rules_config`.
- [ ] **Step 4: Write the two YAML files and `rules_config.py`.** Grow the word lists from the real data: run `collections.Counter` over `category_path[:2]` and `listing_memberships` in `data/catalog.json`.
  - `category_rules` must cover every level-1 name in the catalog. Container L1s (`Anniversary Products`, `Gift Products`, `Bouquet Products`, `Teddy Products`, `Giftset`) map through their level-2 rules, with `occasion`, `collection` or `gender` set from the container (design §5.2).
  - Vendors include at least `Colombo Hilton`, `Hilton`, `Java`, `Cinnamon Grand`, `Divine`, `Bread Talk`, `Gerard Mendis Chocolatier`, `Malshan Flora`, `White Flower Company`, `Natural Affection`, `Anods Cocoa`.
  - `allergen_negations` includes `eggs: [eggless, "egg free", "egg-free"]`.
  - `pet_toxic` includes `lily: [cat]`, `lilies: [cat]`, `sago palm: [cat, dog]`, `aloe: [cat, dog]`.
  - `ingredient_spec_keys` includes `Key Ingredients` and `Ingredients`.
  - `ambiguous_words` includes `apple`, `rose`, `gold`.
- [ ] **Step 5: Run the tests.** Run the Step 3 command. Expected: 7 passed.
- [ ] **Step 6: Commit.** Run `git add config/taxonomy.yaml config/tag_rules.yaml src/concierge/ingest/rules_config.py tests/ingest docs/superpowers/plans/2026-12-06-00-roadmap.md`, then commit with the message `feat(ingest): taxonomy and tag-rule config with loaders` plus the trailer.

### Task 2: Profile models, profile_mapping.yaml and ProfileStore

**Files:**
- Create: `config/profile_mapping.yaml`, `src/concierge/memory/semantic.py`, `tests/memory/__init__.py`, `tests/memory/test_semantic.py`
- Modify: `src/concierge/ingest/rules_config.py` (add the mapping loader)

**Interfaces:**
- Consumes: `TaxonomyConfig.families` (topics), `write_json_atomic`.
- Produces (`semantic.py`):
  - `Fact(value: str, source: Literal["user_stated","feedback","order","seed"], confidence: float = 1.0, added_at: date, last_confirmed: date, severity: Literal["severe","mild","unknown"] | None = None, member: str | None = None, topic: str | None = None)`
  - The groups `Safety`, `Fit`, `Taste`, `Logistics`, `Occasions`, `PastGift`, `Recipient`, `Sender`, `UserProfile(user: Sender, recipients: dict[str, Recipient])`, with field names exactly as in CLAUDE.md 2d. Every model uses `extra="forbid"`.
  - `Fit.budget_lkr: dict[str, Budget]`, where `Budget(min: float | None = None, max: float | None = None)`. `Fit.sizes: dict[str, Fact | None]`.
  - `recipient_key(profile: UserProfile, relation: str, name: str | None) -> str`: returns the slug of the relation, or relation plus name (`sister_ama`) when the relation key already belongs to a different name.
  - `class ProfileStore(path: Path = DATA/"recipient_profiles.json")` with methods:
    - `load() -> dict[str, UserProfile]`
    - `get(user_id: str) -> UserProfile | None`
    - `update(user_id: str, fn: Callable[[UserProfile], None]) -> UserProfile`: holds a module-level `threading.Lock`, re-reads the file, applies `fn`, writes atomically and returns the saved profile.
    - `replace_all(profiles: dict[str, UserProfile]) -> None`
- Produces (`rules_config.py`):
  - `FieldSpec(group: str, roles: list[Literal["filter","safety","rank","wording","recall_lookup","critic"]], attribute: str | None = None, stale_key: str | None = None, single: bool = False)`
  - `ProfileMapping(fields: dict[str, FieldSpec], topics: list[str], related_topics: dict[str, list[str]], opposite_pairs: list[tuple[str, str]], shared_food_families: list[str], taste_fields: list[str], safety_fields: list[str])`
  - `load_profile_mapping(path=…) -> ProfileMapping`, plus a cached `get_profile_mapping()`.

- [ ] **Step 1: Write failing tests**:

```python
def leaf_fields() -> set[str]:   # every field inside safety/fit/taste/logistics/occasions + relationship fields
    ...  # walk Recipient.model_fields; groups expand to their own model_fields

def test_every_profile_field_has_a_mapping_with_a_role():
    m = get_profile_mapping()
    assert leaf_fields() == set(m.fields)
    assert all(spec.roles for spec in m.fields.values())

def test_mapping_values_follow_the_guide():
    m = get_profile_mapping()
    assert m.fields["allergies"].attribute == "allergens" and {"filter","safety"} <= set(m.fields["allergies"].roles)
    assert m.fields["aliases"].roles == ["recall_lookup"]
    assert ("likes","dislikes") in m.opposite_pairs and ("favourite_colours","disliked_colours") in m.opposite_pairs
    assert set(m.related_topics["cakes_bakery"]) == {"chocolates_sweets","fruit_veg"}
    assert set(m.topics) == set(get_taxonomy().families) | {"hobby","colour","style","brand","general"}
    assert set(m.shared_food_families) == {"cakes_bakery","chocolates_sweets","food_restaurant","grocery","hampers_combos","fruit_veg"}

def test_unknown_profile_key_is_rejected():
    with pytest.raises(ValidationError):
        Recipient.model_validate({"relation": "wife", "religion": "x"})

def test_recipient_key_adds_name_on_collision(profile_with_sister_nadee):
    assert recipient_key(profile_with_sister_nadee, "sister", "Ama") == "sister_ama"
    assert recipient_key(profile_with_sister_nadee, "sister", "Nadee") == "sister"
    assert recipient_key(profile_with_sister_nadee, "brother", None) == "brother"

def test_missing_or_corrupt_file_loads_empty(tmp_path):
    p = tmp_path / "p.json"; assert ProfileStore(p).load() == {}
    p.write_text("{not json"); assert ProfileStore(p).load() == {}

def test_parallel_updates_keep_both_facts(tmp_path, base_profile):
    store = ProfileStore(tmp_path / "p.json"); store.replace_all({"u1": base_profile})
    def add(v): store.update("u1", lambda p: p.recipients["wife"].taste.likes.append(fact(v)))
    ts = [threading.Thread(target=add, args=(v,)) for v in ("dark chocolate", "orchids")]
    [t.start() for t in ts]; [t.join() for t in ts]
    assert {f.value for f in store.get("u1").recipients["wife"].taste.likes} >= {"dark chocolate", "orchids"}
```

- [ ] **Step 2: Run them.** Run `.venv/Scripts/python.exe -m pytest tests/memory/test_semantic.py -v`. Expected: FAIL on the import.
- [ ] **Step 3: Implement the models, the YAML and the store** as specified in Interfaces.
  - A corrupt file logs a warning and returns `{}`. It is not overwritten until the next `update`.
  - The `health_flags` values are restricted by a validator to `{"diabetic","pregnant"}`.
- [ ] **Step 4: Run the tests.** Expected: 6 passed.
- [ ] **Step 5: Commit.** The message is `feat(memory): recipient profile models, profile_mapping.yaml and ProfileStore`.

### Task 3: Short-term memory

**Files:**
- Create: `src/concierge/memory/tokens.py`, `src/concierge/memory/short_term.py`, `tests/memory/test_short_term.py`

**Interfaces:**
- Produces:
  - `count_tokens(text: str) -> int`, using tiktoken `o200k_base`, cached encoder.
  - `ShownProduct(id: str, name: str, family: str | None = None, price_lkr: float | None = None, url: str | None = None)`
  - `Turn(user: str, assistant: str, recipients: list[str] = [], shown_products: list[ShownProduct] = [], at: datetime)`
  - `class ShortTermMemory(session_id: str, sessions_dir: Path = DATA/"sessions", max_turns: int | None = None)`. `max_turns` defaults to `settings.short_term.max_turns`. Its methods:
    - `add_turn(turn: Turn) -> None`: trims to `max_turns`, then saves; decorated `@observe(name="save_memory")`.
    - `turns -> list[Turn]`
    - `recent(token_budget: int) -> list[Turn]`: the newest turns whose `user + assistant` tokens fit the budget, returned oldest first.
    - `last_shown_products() -> list[ShownProduct]`
    - `last_recipients() -> list[str]`: from the newest turn that has any.

- [ ] **Step 1: Write failing tests**:
  - `test_turns_persist_and_reload(tmp_path)`
  - `test_keeps_only_max_turns` (`max_turns=3`, add 5 → turns 3–5)
  - `test_recent_respects_token_budget` (3 turns of ~50 tokens, budget 120 → the last 2, oldest first)
  - `test_last_shown_products_and_recipients`
  - `test_bad_session_id_is_rejected`, parametrized over `["../x", "a/b", "", "x"*65, "a b"]` and expecting `ValueError`
  - `test_corrupt_session_file_starts_empty` (write `"{bad"` to the file; `turns == []`)
- [ ] **Step 2: Run them.** Run `.venv/Scripts/python.exe -m pytest tests/memory/test_short_term.py -v`. Expected: FAIL on the import.
- [ ] **Step 3: Implement.** Validate the id with `^[A-Za-z0-9_-]{1,64}$`. The file is `sessions_dir / f"{session_id}.json"`, written with `write_json_atomic`.
- [ ] **Step 4: Run the tests.** Expected: 10 passed.
- [ ] **Step 5: Commit.** The message is `feat(memory): short-term session memory with token budget`.

### Task 4: Fact embedding cache

**Files:**
- Create: `src/concierge/memory/fact_embeddings.py`, `tests/memory/test_fact_embeddings.py`

**Interfaces:**
- Consumes: `UserProfile`, `ProfileMapping.taste_fields`, and `embed(texts, kind)` (injectable).
- Produces:
  - `EmbedFn = Callable[[list[str], str], np.ndarray]`
  - `CachedFact(user_id: str, recipient: str, field: str, topic: str | None, text: str, embed_text: str, embedding: list[float])`
  - `fact_key(user_id, recipient, field, text) -> str`: the sha256 of `f"{user_id}|{recipient}|{field}|{text.strip().lower()}"`.
  - `class FactEmbeddingCache(path: Path = DATA/"profile_embeddings.json", *, model: str | None = None, template: str | None = None, embed_fn: EmbedFn = embed)`. The defaults are `settings.env.embed_model` and `settings.recall.fact_embed_template`. Its methods:
    - `sync(profiles: dict[str, UserProfile]) -> dict[str, int]`: returns the counts `added`, `removed` and `reembedded`, then saves.
    - `upsert(user_id, recipient, field, fact: Fact) -> None`
    - `remove(user_id, recipient, field, text) -> None`
    - `facts_for(user_id: str, recipient: str) -> list[CachedFact]`
    - `matrix(facts: list[CachedFact]) -> np.ndarray`
    - `save() -> None`
  - The file format is exactly CLAUDE.md "Embedding cache format" (`model`, `dim`, `vectors`). Embeddings use `kind="passage"`. `embed_text = template.format(value=..., topic=topic or "general")`.

- [ ] **Step 1: Write failing tests**, all with a counting fake `embed_fn`:
  - `test_sync_embeds_only_taste_facts`: allergies are never cached; likes and notes are.
  - `test_second_sync_embeds_nothing` (the fake call count stays the same).
  - `test_model_change_reembeds_everything`
  - `test_template_change_reembeds` (`"{value}"` → `"{topic}: {value}"`)
  - `test_removed_fact_is_dropped_from_cache`
  - `test_missing_or_corrupt_cache_is_rebuilt`
  - `test_file_matches_guide_format` (top-level keys `{"model","dim","vectors"}`, entry keys `{"user_id","recipient","field","topic","text","embed_text","embedding"}`)
- [ ] **Step 2: Run them.** Run `.venv/Scripts/python.exe -m pytest tests/memory/test_fact_embeddings.py -v`. Expected: FAIL on the import.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the tests.** Expected: 7 passed.
- [ ] **Step 5: Commit.** The message is `feat(memory): profile fact embedding cache`.

### Task 5: Seed profiles and `make seed`

**Files:**
- Create: `data/seed_profiles.json`, `scripts/seed_profiles.py`, `tests/memory/test_seeds.py`
- Modify: `Makefile` (add `seed` to `.PHONY` and as a target: `$(PY) scripts/seed_profiles.py`), `.gitignore` (add `data/recipient_profiles.json` and `data/profile_embeddings.json`: they are runtime state, and seeds are the committed source)

**Interfaces:**
- Consumes: `UserProfile`, `ProfileStore.replace_all`, `FactEmbeddingCache.sync`.
- Produces:
  - `scripts/seed_profiles.py` validates the seeds, copies them to `data/recipient_profiles.json`, runs `sync` and prints the counts.
  - Users `u001`–`u005`, as in design §5.4.

- [ ] **Step 1: Write failing tests**:

```python
def seeds(): return {k: UserProfile.model_validate(v) for k, v in json.loads(SEED.read_text("utf-8")).items()}

def test_seeds_validate_and_are_five_users(): assert set(seeds()) == {"u001","u002","u003","u004","u005"}
def test_brief_case_wife_severe_nut_allergy_and_last_year_cake():
    wife = seeds()["u001"].recipients["wife"]
    assert any(f.value == "nuts" and f.severity == "severe" for f in wife.safety.allergies)
    assert wife.past_gifts and wife.past_gifts[0].product_id == "cake00ka002186"   # Signature Opera Chocolate Cake, ingredients listed, no nut words
    assert "amma" in seeds()["u001"].recipients["mother"].aliases
def test_household_allergy_case(): ...   # u002: a recipient with household_allergies nuts, member "son", severity severe
def test_cat_owner_case(): ...            # u003: safety.pets contains "cat"
def test_diabetic_parent_case(): ...      # u004: health_flags contains "diabetic"
def test_stale_kids_size_case():          # u005: fit.sizes["kids"].last_confirmed older than stale_after_days["sizes_kids"] on 2026-12-09
    ...
def test_every_past_gift_id_is_in_the_catalog():
    ids = {p["id"] for p in json.loads((DATA/"catalog.json").read_text("utf-8"))}
    assert all(g.product_id in ids for u in seeds().values() for r in u.recipients.values() for g in r.past_gifts)
def test_every_taste_fact_has_a_valid_topic(): ...
def test_seed_has_no_phone_or_street_address():
    text = SEED.read_text("utf-8")
    assert not re.search(r"\b0\d{9}\b|\+94", text) and "road" not in text.lower() and "mawatha" not in text.lower()
```

- [ ] **Step 2: Run them.** Run `.venv/Scripts/python.exe -m pytest tests/memory/test_seeds.py -v`. Expected: FAIL (the file is missing).
- [ ] **Step 3: Write `data/seed_profiles.json` and the script.**
  - Use invented names. Each user has 2–4 recipients, and at least one recipient has more than 15 taste facts, so the load-all threshold is exercised in the recall test.
  - All past-gift ids are real ids taken from `data/catalog.json`.
- [ ] **Step 4: Run the tests and the seed command.** Run the tests, then `.venv/Scripts/python.exe scripts/seed_profiles.py`. Expected: 9 passed, and the script prints `added=<n> removed=0 reembedded=0`.
- [ ] **Step 5: Commit.** The message is `feat(memory): five demo users covering every guide case; make seed`.

### Task 6: Hybrid Recall

**Files:**
- Create: `src/concierge/memory/recall.py`, `tests/memory/test_recall.py`

**Interfaces:**
- Consumes: `ProfileStore`, `FactEmbeddingCache`, `ShortTermMemory`, `count_tokens`, `get_taxonomy`, `get_profile_mapping`, `embed`.
- Produces:
  - `UsedFact(recipient: str, field: str, value: str, how: Literal["exact","topic","similarity","all"], score: float | None = None)`
  - `RecallResult(recipients: list[str], summary_mode: bool, recalled_st: list[Turn], recalled_structured: dict[str, dict], recalled_soft: list[UsedFact], used_facts: list[UsedFact], stale_facts: list[UsedFact])` — `stale_facts` = loaded fit/logistics facts whose `last_confirmed` is older than `profile.stale_after_days[stale_key]` (field's `stale_key` from profile_mapping; kids' sizes use `sizes_kids`, other sizes `sizes_adult`), so the Synthesiser can ask one confirm question. The `recalled_structured` dict maps a recipient key to the `safety`, `fit`, `logistics`, `occasions` and `past_gifts` dumps. In summary mode it maps each recipient to `{allergies, household_allergies, pets, district}`.
  - `match_recipients(message: str, profile: UserProfile) -> list[str]`
  - `detect_topics(message: str, last_families: list[str]) -> set[str]`: keyword topics plus last-shown families, expanded once by `related_topics`.
  - `class Recall(store: ProfileStore, cache: FactEmbeddingCache, *, embed_fn: EmbedFn = embed, settings: Settings | None = None)`
    - `run(user_id: str, message: str, st: ShortTermMemory) -> RecallResult`, decorated `@observe(name="recall")`.

- [ ] **Step 1: Write failing tests.** Use seed-like fixtures and a fake `embed_fn`. The tests needing low cosine return orthogonal vectors.
  - `test_allergies_loaded_when_message_does_not_mention_them`: for "find a birthday cake for my wife", nuts appears in `recalled_structured["wife"]["safety"]["allergies"]`.
  - `test_recipient_found_by_alias`: "pink flowers for amma" → `["mother"]`.
  - `test_whole_word_matching`: "gift for my grandmother this season" does not match `mother` or `son`.
  - `test_two_recipients_both_loaded`: "cake for my wife and my son" → both.
  - `test_falls_back_to_last_recipient_in_short_term`: "make it cheaper" after a wife turn → `["wife"]`.
  - `test_no_recipient_gives_safety_summary_of_everyone`: `summary_mode` is True, and every recipient's allergies, household allergies, pets and district are present.
  - `test_topic_first_loads_dark_chocolate_below_min_score`: the fake cosine is 0.0 and "dark chocolate" has topic `chocolates_sweets`. For "find a birthday cake for my wife" it is in `recalled_soft` with `how == "topic"`.
  - `test_small_profiles_load_all_taste_facts`: fewer than `recall_load_all_threshold` → all facts with `how == "all"`.
  - `test_similarity_fill_respects_top_k_and_min_score`
  - `test_safety_never_cut_by_budget`: `token_budget=10` → all allergies are still present, and `recalled_soft == []`.
  - `test_short_term_uses_its_share_of_the_budget`: the `recalled_st` tokens are at most `token_budget * st_share`.
  - `test_last_shown_families_add_topics`
  - `test_stale_kids_size_is_flagged` (a u005-like fixture, with `today=2026-12-09` through an injectable `today_fn`)
- [ ] **Step 2: Run them.** Run `.venv/Scripts/python.exe -m pytest tests/memory/test_recall.py -v`. Expected: FAIL on the import.
- [ ] **Step 3: Implement** per CLAUDE.md §6 "Hybrid Recall" and design §5.5.
  - Matching sorts candidate phrases longest first and uses `\b…\b` regex on the lower-cased message.
  - Similarity embeds the message with `kind="query"` against the cached `passage` vectors and uses a NumPy dot product, since the vectors are normalised.
- [ ] **Step 4: Run the tests.** Expected: 13 passed.
- [ ] **Step 5: Commit.** The message is `feat(memory): hybrid Recall (exact + topic-first + similarity, token budget)`.

### Task 7: Distill

**Files:**
- Create: `src/concierge/memory/distill.py`, `tests/memory/test_distill.py`, `tests/memory/test_distill_live.py` (marked `live`)
- Modify: `src/concierge/llm/prompts.py` (register `kapruka-distill-facts` v1)

**Interfaces:**
- Consumes: `ProfileStore.update`, `recipient_key`, `FactEmbeddingCache`, `normalise`, `get_profile_mapping`, `get_tag_rules`, `chat_json`, `ShownProduct`, `detect_topics` (to fill a missing topic).
- Produces:
  - `ExtractedFact(recipient: str, field: str, value: str, action: Literal["add","remove"] = "add", severity: Literal["severe","mild","unknown"] | None = None, member: str | None = None, topic: str | None = None, product_id: str | None = None, name: str | None = None)`
  - `DistillOutput(facts: list[ExtractedFact])`
  - `Change(recipient: str, field: str, action: Literal["new","update","duplicate","removed","rejected"], old: str | None, new: str | None, reason: str)`
  - `should_distill(message: str, intents: list[str] | None, matched_recipients: list[str]) -> tuple[bool, str]`
  - `extract_facts(message: str, answer: str, profile: UserProfile | None, shown: list[ShownProduct], *, chat_json_fn=chat_json) -> list[ExtractedFact]`, decorated `@observe(name="distill_facts", as_type="generation")`.
  - `apply_fact(profile: UserProfile, fact: ExtractedFact, *, message: str, shown: list[ShownProduct], today: date, embed_fn: EmbedFn) -> Change`. It mutates `profile`.
  - `class Distiller(store, cache, *, embed_fn=embed, chat_json_fn=chat_json, today_fn=lambda: date.today())`
    - `run(user_id, message, answer, shown: list[ShownProduct], intents: list[str] | None, matched_recipients: list[str]) -> list[Change]`, decorated `@observe(name="distill")`. It writes through `store.update` and keeps the cache in step (upsert or remove, then save).

- [ ] **Step 1: Write failing tests**. They use a fake `chat_json_fn` that returns a fixed `DistillOutput`, and a fake `embed_fn` that maps known strings to fixed vectors.
  - `test_trigger_skips_greetings_thanks_short_and_direct_without_recipient`
  - `test_new_taste_fact_added_with_topic` (a missing topic is filled; `topic in mapping.topics`)
  - `test_duplicate_taste_fact_by_cosine` (≥ 0.90 → `duplicate`, no change)
  - `test_negation_moves_roses_from_likes_to_dislikes`: likes has "roses"; the extracted fact is `dislikes` "roses" → `update`; likes no longer has it; dislikes has it.
  - `test_ambiguous_single_word_rejected` ("apple" → `rejected`; "Apple gadgets (iPhone, AirPods)" → `new`)
  - `test_structured_synonym_is_duplicate_and_refreshes_last_confirmed` ("peanuts" when "nuts" is stored)
  - `test_single_value_field_is_updated` (district Colombo → Kandy, with the old value in the Change)
  - `test_inferred_safety_fact_rejected`: the message "she loved the cake" gives `allergies` "nuts" → `rejected`, because the value or a synonym is not in the message.
  - `test_severity_only_goes_up` (severe → mild is ignored, mild → severe is applied)
  - `test_safety_fact_removed_only_on_explicit_remove` (`action="remove"` plus the value in the message → `removed`; `add` never removes)
  - `test_new_alias_added` ("ammi" for mother)
  - `test_new_person_creates_recipient` ("my sister Ama is vegan" → key `sister`, or `sister_ama` on collision)
  - `test_past_gift_needs_shown_and_catalog_id` (an id not in `shown` → `rejected`)
  - `test_household_allergy_keeps_member`
  - `test_run_writes_profile_and_cache_atomically` (after `run`, `ProfileStore(...).load()` and the cache file both contain the fact)
  - `test_prompt_lists_every_allowed_field`: every key of `mapping.fields` plus `past_gifts` appears in the prompt text, and the prompt contains the rules "ignore one-time requests" and "never infer".
- [ ] **Step 2: Run them.** Run `.venv/Scripts/python.exe -m pytest tests/memory/test_distill.py -v`. Expected: FAIL on the import.
- [ ] **Step 3: Implement** per CLAUDE.md §6 "Distill" and design §5.6.
  - The prompt text carries the allowed fields (rendered from `profile_mapping.yaml` at call time), the positive-value rule, 2–6 word values, the topic list, and 4 examples taken from the guide's Distill section, including the roses negation and a one-time request giving `[]`.
  - Safety fields come from `mapping.safety_fields`.
- [ ] **Step 4: Run the tests.** Expected: 16 passed.
- [ ] **Step 5: Write the live test** `test_live_one_time_request_and_allergy` (`@pytest.mark.live`). Using the real gpt-4o-mini:
  - "I need a cake for my wife this Sunday, she's allergic to nuts" gives an `allergies` nuts fact and no fact containing "Sunday".
  - Run `.venv/Scripts/python.exe -m pytest tests/memory/test_distill_live.py -m live -v`. Expected: 1 passed, costing about $0.001.
- [ ] **Step 6: Commit.** The message is `feat(memory): Distill (trigger, extract, add/overwrite/skip with safety rules)`.

### Task 8: 2e — recall test set, evaluator and notebook 03

**Files:**
- Create: `eval/__init__.py`, `eval/recall_set.json`, `eval/recall_eval.py`, `tests/memory/test_recall_eval.py`, `notebooks/03_memory.ipynb` (built with an nbformat builder script kept in the scratchpad, as Phase 1 did)
- Modify: `config/settings.yaml` (`recall.fact_embed_template`, `recall_top_k`, `recall_min_score`, from the notebook result)

**Interfaces:**
- Consumes: `Recall`, `FactEmbeddingCache`, seeds, `embed`.
- Produces:
  - `RecallCase(id: str, user_id: str, message: str, history: list[Turn] = [], expected: list[tuple[str, str, str]])`, where each expected item is `(recipient, field, value)`.
  - `RecallSetup(name: str, template: str, use_prefix: bool, topic_first: bool)`
  - `score_setup(setup: RecallSetup, cases: list[RecallCase], *, k: int, min_score: float, embed_fn=embed) -> dict[str, float]`, returning the keys `recall_at_k` and `precision`.
  - `SETUPS`: the 2 × 2 × 2 grid from CLAUDE.md 2e.
  - `use_prefix=False` embeds the query with `kind="passage"`.
  - Recall gets `topic_first` through a keyword-only `Recall.run(..., topic_first: bool = True)`. Add this parameter in this task with a test.

- [ ] **Step 1: Write failing tests**:
  - `test_recall_set_has_20_cases_over_seed_users_with_general_specific_and_followup` (≥ 20 cases; each kind is present, marked by an `id` prefix `gen-`, `spec-` or `fup-`; every expected fact exists in the seeds)
  - `test_score_setup_perfect_and_zero` (with a fake Recall: all expected facts returned → 1.0/1.0; none → 0.0)
  - `test_topic_first_flag_off_skips_topic_step`
- [ ] **Step 2: Run them.** Run `.venv/Scripts/python.exe -m pytest tests/memory/test_recall_eval.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** the evaluator, the flag and the 20+ cases.
- [ ] **Step 4: Run the tests.** Expected: 3 passed.
- [ ] **Step 5: Build `notebooks/03_memory.ipynb`.** Its sections:
  1. Short-term: add 3 turns, `recent`, "make it cheaper" products.
  2. Profiles: load the seeds and show Kasun's wife's groups.
  3. Recall: the allergy-not-mentioned case, the alias case, topic-first dark chocolate, no-recipient summary.
  4. Distill with live gpt-4o-mini on 4 turns: new like, roses negation, one-time request, explicit allergy. The notebook works on a temp copy of the profiles and prints the Changes.
  5. Embedding experiment: the CLAUDE.md 2e pairs plus "lives in Kandy" / "lives in Galle", as a cosine table with a short markdown conclusion on `distill_dup_threshold`.
  6. Labelled recall test: a table for every setup and k ∈ {3, 5, 8}, min_score ∈ {0.30, 0.35, 0.40}, and the chosen row.
  
  The notebook must not show images or `.env` values.
- [ ] **Step 6: Run the notebook and update settings.** Run `.venv/Scripts/python.exe scripts/run_notebooks.py notebooks/03_memory.ipynb`. Expected: `PASS notebooks/03_memory.ipynb`. Then write the chosen `fact_embed_template`, `recall_top_k` and `recall_min_score` into `settings.yaml` with a comment pointing to notebook 03. Re-run `scripts/seed_profiles.py` if the template changed.
- [ ] **Step 7: Run the full suite.** Run `.venv/Scripts/python.exe -m pytest -q`. Expected: all pass.
- [ ] **Step 8: Commit.** The message is `feat(memory): labelled recall test, embedding experiment, notebook 03; tune recall settings`.

---

## Part B — code now, final data run in Task 16

### Task 9: Taxonomy mapping

**Files:**
- Create: `src/concierge/ingest/taxonomy.py`, `tests/ingest/test_taxonomy.py`

**Interfaces:**
- Consumes: `TaxonomyConfig`.
- Produces:
  - `TaxonomyTags(family: str, product_type: str | None, occasions: list[str], vendor: str | None, colours: list[str], flower_types: list[str], collections: list[str], gender: str | None, age_group: str | None, source: dict[str, str])`
  - `category_prefixes(path: list[str]) -> list[str]`
  - `map_product(product: dict, tax: TaxonomyConfig | None = None) -> TaxonomyTags`
  - `unmapped_paths(products: list[dict]) -> Counter[str]`

- [ ] **Step 1: Write failing tests**:

```python
def p(path, listings=(), name="x"): return {"category_path": list(path), "listing_memberships": list(listings), "name": name}

def test_hilton_cakes_vendor():
    assert map_product(p(["Cakes","Hilton Cakes"])).vendor == "Hilton"
    t = map_product(p(["Cakes","Colombo Hilton","Gateaux"])); assert (t.family, t.vendor) == ("cakes_bakery","Colombo Hilton")
def test_birthday_flowers_listing_gives_occasion():
    t = map_product(p(["Flowers"], ["Flowers > Birthday Flowers"])); assert t.family == "flowers_plants" and "birthday" in t.occasions
def test_container_l1_takes_family_from_level_two():
    t = map_product(p(["Anniversary Products","Jewellery"])); assert t.family == "jewellery_watches" and "anniversary" in t.occasions
    assert map_product(p(["Giftset","Gift Sets For Her"])).gender == "female"
def test_unknown_path_is_other_and_reported():
    prods = [p(["Mystery","Thing"])]; assert map_product(prods[0]).family == "other" and unmapped_paths(prods)["Mystery > Thing"] == 1
def test_category_prefixes_every_level():
    assert category_prefixes(["Cakes","Kapruka Cakes","Loaf Cakes"]) == ["Cakes","Cakes > Kapruka Cakes","Cakes > Kapruka Cakes > Loaf Cakes"]
def test_every_real_l1_is_mapped():
    prods = json.loads((DATA/"catalog.json").read_text("utf-8"))
    assert sum(unmapped_paths(prods).values()) / len(prods) < 0.02
```

- [ ] **Step 2: Run them.** Run `.venv/Scripts/python.exe -m pytest tests/ingest/test_taxonomy.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.**
  - The longest matching prefix wins. Listing words add occasions, colours and so on, with `source="listing"`.
  - The product type comes from the `product_types` keywords on the name, then the category.
  - Grow `taxonomy.yaml` until the real-data test passes.
- [ ] **Step 4: Run the tests.** Expected: 7 passed.
- [ ] **Step 5: Commit.** The message is `feat(ingest): Kapruka category and listing mapping to families, occasions, vendors`.

### Task 10: Keyword tag rules

**Files:**
- Create: `src/concierge/ingest/tag_rules.py`, `tests/ingest/test_tag_rules.py`

**Interfaces:**
- Consumes: `TagRules`.
- Produces:
  - `Sources = list[tuple[str, str]]`: `(source_name, text)` pairs in order, with the source names `specs`, `name`, `bullets`, `description`, `qa` and `image`.
  - `ingredient_list(specs: dict[str, str]) -> str | None`
  - `AllergenTags(allergens: list[str], may_contain: list[str], ingredients_verified: bool, source: str)`
  - `tag_allergens(sources: Sources, specs: dict[str, str], image_allergens: list[str], needs_allergens: bool) -> AllergenTags`. Its rules:
    - When `needs_allergens` is False, it returns `[]` with source `not_applicable`.
    - When there is no ingredient list, `"unknown"` is appended to whatever was found.
    - With an ingredient list and nothing found, it returns `[]` with `ingredients_verified=True`.
    - Image allergens can add an allergen, never remove one.
  - `ingredient_flags(sources) -> list[str]`, `toxic_to_pets(sources) -> list[str]`, `colours(sources) -> list[str]`, `materials(sources) -> list[str]`, `flower_types(sources) -> list[str]`, `gender(sources) -> str | None`
  - `age_range(text) -> dict | None` (`{"min": float, "max": float | None}`), `weight_kg(text) -> float | None`, `volume_ml(text) -> float | None`
  - `contains_food(name: str, category_path: list[str], listings: list[str]) -> bool`

- [ ] **Step 1: Write failing tests**:
  - `test_eggless_cake_not_tagged_eggs`
  - `test_no_allergen_words_and_no_ingredient_list_is_unknown` → `["unknown"]`, `ingredients_verified is False`
  - `test_found_words_without_ingredient_list_keep_unknown` ("butter cream cake" → `["dairy","unknown"]`)
  - `test_ingredient_list_without_nuts_is_verified` (specs `{"Key Ingredients": "Cake Flour, Sugar"}` → no `unknown`, verified)
  - `test_cashew_in_ingredients_is_nuts`
  - `test_praline_marzipan_nougat_are_nuts`
  - `test_coconut_is_not_nuts` (whole words)
  - `test_may_contain_is_separate` ("may contain traces of nuts" → `may_contain == ["nuts"]`, `"nuts" not in allergens`)
  - `test_image_allergen_adds_with_image_source`
  - `test_not_applicable_family_gets_empty_list`
  - `test_ingredient_flags_alcohol_gelatin` ("brandy" → `alcohol`)
  - `test_lilies_toxic_to_cat`
  - `test_age_weight_volume_patterns` ("3+ years" → `{"min": 3, "max": None}`; "0-12 months" → `{"min": 0, "max": 1}`; "1.0 KG" → 1.0; "90ml" → 90)
  - `test_contains_food_for_cake_and_flower_combo` (`["Combogifts","Cake And Flower"]` → True; a teddy → False)
  - `test_gender_words` ("for her" → female; "gents" → male)
- [ ] **Step 2: Run them.** Run `.venv/Scripts/python.exe -m pytest tests/ingest/test_tag_rules.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.**
  - Use whole-word, case-insensitive regex built once per rules object. Negations remove an allergen only when the negation word is in the same source text.
  - The `source` of `AllergenTags` is the first source where an allergen was found: `rules` for text sources, `image` for the image, or `default` when the result is only `unknown`.
- [ ] **Step 4: Run the tests.** Expected: 15 passed.
- [ ] **Step 5: Commit.** The message is `feat(ingest): keyword tag rules with unknown-allergen default and verified ingredients`.

### Task 11: Enrichment

**Files:**
- Create: `src/concierge/ingest/enrich.py`, `tests/ingest/test_enrich.py`
- Modify:
  - `config/settings.yaml`: add `enrichment: {llm_fallback: false, fallback_sample: 20}`.
  - `src/concierge/config.py`: add `EnrichmentSettings`, plus the field on `Settings`.
  - `src/concierge/llm/prompts.py`: register `kapruka-enrich-product` v1.
  - `Makefile`: `ingest` runs `$(PY) -m concierge.ingest.enrich` then `$(PY) -m concierge.ingest.indexer` (the indexer comes in Task 13).

**Interfaces:**
- Consumes: `map_product`, `category_prefixes`, all the `tag_rules` functions, `TaxonomyConfig`.
- Produces:
  - `enrich_product(p: dict) -> dict`: every original key, plus the common attributes from CLAUDE.md 2a, the family attributes (only those listed for the family; missing values are `None` or `[]`), `category_prefixes`, `ingredients_verified`, `allergens`, `may_contain_allergens`, `tag_source: dict[str, str]` and `tag_confidence: float` (mean of `source_confidence[source]` over the tagged attributes).
  - `enrich_catalog(products: list[dict]) -> list[dict]`
  - `coverage_report(enriched: list[dict]) -> dict`: `{"per_attribute": {attr: {family: {"filled": n, "total": n, "sources": {src: n}}}}, "unmapped_paths": {...}, "llm_fallback_candidates": n}`
  - `llm_fallback_candidates(enriched) -> list[str]`: ids of food or beauty items with `unknown` allergens, and clothing with no gender.
  - `enrich_product_llm(p: dict, *, chat_json_fn=chat_json) -> dict`, decorated `@observe(name="enrich_product_llm", as_type="generation")`. It is called only when `settings.enrichment.llm_fallback` is true, and never fills safety fields with "none".
  - `main() -> int`: writes `data/catalog_enriched.json` and `reports/enrichment_report.json`, and logs the counts. With `llm_fallback` false it only logs the candidate count.

- [ ] **Step 1: Write failing tests**:
  - `test_every_product_has_allergens_field` (over all of `data/catalog.json`, read-only)
  - `test_food_without_evidence_is_unknown_never_empty`
  - `test_flower_cake_combo_gets_allergens` (a `Combogifts > Cake And Flower` product: allergens is not `[]`)
  - `test_beauty_unknown_and_named_oil` (a perfume with no words → `["unknown"]`; "almond oil" → contains `nuts`)
  - `test_price_band_edges` (2999 → budget, 3000 → mid, 10000 → premium, 25000 → luxury)
  - `test_wine_family_always_age_restricted`
  - `test_same_day_only_with_evidence` (a "Same Day Delivery" listing → True with source `listing`; otherwise False with source `default`)
  - `test_perishable_from_family`
  - `test_source_order_specs_before_description` (colour in specs and a different one in the description → specs first; `tag_source["colours"] == "specs"`)
  - `test_conflicting_ingredients_keep_both`
  - `test_llm_fallback_off_makes_no_llm_call` (with a fake `chat_json_fn` that raises if called)
  - `test_coverage_report_counts`
- [ ] **Step 2: Run them.** Run `.venv/Scripts/python.exe -m pytest tests/ingest/test_enrich.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** per design §5.7.
  - `needs_allergens` is true when the family is food or beauty, or `contains_food(...)` is true.
  - `recipient_fit.relations` comes from listing words (e.g. "For Mother"); otherwise it is `["any"]`.
- [ ] **Step 4: Run the tests.** Expected: 12 passed.
- [ ] **Step 5: Dry run on the current catalog.** Run `.venv/Scripts/python.exe -m concierge.ingest.enrich`. Expected: it writes both files and logs `enriched=1955`. This is only a dry run: the final run is in Task 16, and `catalog_enriched.json` is not committed yet.
- [ ] **Step 6: Commit** the code, config and tests (not the data). The message is `feat(ingest): catalog enrichment with safety defaults and coverage report`.

### Task 12: CLIP + sparse embedders and the Qdrant factory

**Files:**
- Create: `src/concierge/memory/vector_store.py`, `tests/memory/test_vector_store.py`, `tests/test_clip_sparse.py`
- Modify:
  - `pyproject.toml`: add `"qdrant-client>=1.12,<2"`, then run `.venv/Scripts/python.exe -m pip install -e ".[dev]"`.
  - `src/concierge/llm/client.py`
  - `config/settings.yaml`: add `embeddings.sparse_model: "Qdrant/bm25"`.
  - `src/concierge/config.py`: add `EmbedSettings.sparse_model`.

**Interfaces:**
- Produces (`llm/client.py`):
  - `embed_image(paths: list[Path]) -> np.ndarray`: shape `(n, clip_dim())`, L2-normalised; uses `settings.env.clip_image_model`.
  - `embed_text_for_images(texts: list[str]) -> np.ndarray`: uses `clip_text_model`.
  - `clip_dim() -> int` (512).
  - `SparseVec(indices: list[int], values: list[float])`
  - `embed_sparse(texts: list[str], kind: EmbedKind) -> list[SparseVec]`: `query_embed` for `query`, `embed` for `passage`.
  - The models are lazily loaded and cached like `_load_text_model`.
- Produces (`vector_store.py`):
  - `CATALOG = "kapruka_catalog"`, `FAQ = "kapruka_faq"`, `CAG = "cag_cache"`
  - `get_qdrant(settings: Settings | None = None) -> QdrantClient`: local `path=settings.env.qdrant_path`, or `url` + `api_key`; process-wide singleton.
  - `close_qdrant() -> None`
  - `MANIFEST_PATH = DATA / "index_manifest.json"`

- [ ] **Step 1: Write failing tests**:
  - `test_get_qdrant_local_and_url` (monkeypatch `QdrantClient` to capture its kwargs; url mode passes `api_key` as a plain string and never logs it)
  - `test_close_qdrant_resets_singleton`
  - In `tests/test_clip_sparse.py`, marked `@pytest.mark.slow`, run by `make test` (models are cached locally after the first download):
    - `test_clip_text_image_same_space` (a red-image JPEG made with PIL has a higher cosine with "a red square" than with "a blue square")
    - `test_sparse_query_and_passage_shapes`
  - A spike `test_memory_qdrant_supports_rrf_prefetch_with_sparse_idf`: build a `:memory:` collection with named dense + sparse (`modifier=Modifier.IDF`), then `query_points(prefetch=[…dense…, …sparse…], query=FusionQuery(fusion=Fusion.RRF))` returns the expected id first.
- [ ] **Step 2: Run them.** Run `.venv/Scripts/python.exe -m pytest tests/memory/test_vector_store.py tests/test_clip_sparse.py -v`. Expected: FAIL (`qdrant_client` is not installed, and the functions are missing).
- [ ] **Step 3: Add the dependency, install, implement.** Register the `slow` marker in `pyproject.toml`.
- [ ] **Step 4: Run the tests.** Expected: 5 passed. If the spike fails in local mode, stop and record a ruling. The fallback is to run the dense and sparse searches separately and fuse with a local RRF function, keeping the same `search_catalog` signature.
- [ ] **Step 5: Commit.** The message is `feat(memory): qdrant-client, Qdrant factory, CLIP and BM25 embedders`.

### Task 13: FAQ chunks and the indexer

**Files:**
- Create: `src/concierge/ingest/faq_chunks.py`, `src/concierge/ingest/indexer.py`, `tests/ingest/test_faq_chunks.py`, `tests/ingest/test_indexer.py`

**Interfaces:**
- Consumes: `CATALOG`/`FAQ`/`CAG`, `get_qdrant`, `embed`, `embed_image`, `embed_sparse`, `count_tokens`, `MANIFEST_PATH`.
- Produces:
  - `FaqChunk(id: str, url: str, title: str, section: str, text: str)`
  - `chunk_faq(pages: list[dict], max_tokens: int = 350) -> list[FaqChunk]`: the section is the heading path joined with `" > "`; chunks split on headings, then paragraphs; none is over `max_tokens` unless a single paragraph is longer, in which case it is split by sentences.
  - `product_card(p: dict) -> str`: name, category path, product type, brand, key specs, occasions, the first 300 characters of the description, and the image caption.
  - `point_id(product_id: str) -> str`: `uuid5(NAMESPACE_URL, product_id)`.
  - `Embedders(text: EmbedFn, image: Callable[[list[Path]], np.ndarray], sparse: Callable[[list[str], str], list[SparseVec]], text_dim: int, image_dim: int, text_model: str, image_model: str, sparse_model: str)`
  - `default_embedders() -> Embedders`
  - `build_index(client: QdrantClient, enriched: list[dict], faq_pages: list[dict], emb: Embedders, *, batch: int = 64) -> dict`. It returns the manifest, which is written to `MANIFEST_PATH` by `main` only. It recreates `CATALOG` and `FAQ`, and creates `CAG` only if it is missing, since CAG holds live cache entries. It also creates the payload indexes listed in CLAUDE.md 2b.
  - `manifest_is_current(manifest: dict, enriched_path: Path, settings: Settings) -> bool`: compares the sha256 of the file and the model names.
  - `main() -> int`

- [ ] **Step 1: Write failing tests** with `:memory:` and fake embedders (text dim 8, image dim 4, sparse = hashed words):
  - `test_chunks_keep_heading_path_and_size_limit`
  - `test_chunk_ids_stable_across_runs`
  - `test_product_card_includes_caption_and_caps_description`
  - `test_points_have_text_sparse_and_image_only_with_file` (a product without `image_paths` on disk has no `image` vector)
  - `test_payload_is_enriched_product_with_prefixes`
  - `test_rebuild_is_idempotent_counts` (two `build_index` calls give the same counts)
  - `test_cag_collection_kept_on_rebuild` (insert one CAG point, rebuild, the point is still there)
  - `test_manifest_records_models_dims_counts_and_hash`
  - `test_manifest_is_current_detects_changed_file_and_model`
- [ ] **Step 2: Run them.** Run `.venv/Scripts/python.exe -m pytest tests/ingest/test_faq_chunks.py tests/ingest/test_indexer.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.**
  - Embed in batches and log progress every 500 points.
  - Image paths are resolved against the project root.
  - In local mode `create_payload_index` is a no-op that logs a warning. Catch that warning, so it is logged once, not per field.
- [ ] **Step 4: Run the tests.** Expected: 9 passed.
- [ ] **Step 5: Commit.** The message is `feat(ingest): FAQ chunking and Qdrant indexer (catalog, faq, cag) with manifest`.

### Task 14: TurnConstraints, filters and hybrid search

**Files:**
- Create: `src/concierge/state.py`, `src/concierge/memory/long_term.py`, `tests/memory/test_long_term.py`
- Modify: `src/concierge/llm/prompts.py`: add the constant `UNVERIFIED_INGREDIENTS_WARNING = "I can't guarantee the ingredients of this one: the Kapruka page does not list them. Please check here before ordering: {url}"`.

**Interfaces:**
- Consumes: `get_qdrant`, `CATALOG`, `FAQ`, `Embedders`/`default_embedders`, `manifest_is_current`, `MANIFEST_PATH`.
- Produces:
  - `TurnConstraints` in `state.py`. It has every key of CLAUDE.md Phase 3 `params.constraints`, with the same names and defaults (`in_stock_only=True`, `allow_age_restricted=False`, lists empty, scalars `None`), plus:
    - `exclude_allergens_strict: list[str] = []`
    - `household_exclude_allergens: list[str] = []`
    - `exclude_flower_types: list[str] = []` (for pollen and pets on flowers, if Phase 3 needs it)
    
    Its `dietary` values are AND-required.
  - `build_filter(c: TurnConstraints, shared_food_families: list[str]) -> models.Filter`
  - `CatalogHit(id: str, score: float, ingredients_verified: bool, payload: dict)`
  - `search_catalog(search_text: str, constraints: TurnConstraints, *, top_k: int | None = None, branches: dict[str, bool] | None = None, client: QdrantClient | None = None, emb: Embedders | None = None) -> list[CatalogHit]`, decorated `@observe(name="catalog_search")`. When `constraints` has any allergen constraint, hits are ordered verified first, keeping the RRF order inside each group.
  - `FaqHit(score: float, url: str, title: str, section: str, text: str)`
  - `search_faq(question: str, k: int = 5, *, client=None, emb=None) -> list[FaqHit]`, decorated `@observe(name="faq_search")`.
  - `IndexOutOfDate(RuntimeError)`: raised when the manifest's text model differs from `settings.env.embed_model`. A missing collection → `[]` with `logger.error`.

- [ ] **Step 1: Write failing tests** on a `:memory:` collection built with `build_index`, fake embedders and ~12 hand-made enriched products:
  - `test_named_allergen_is_excluded`
  - `test_unknown_is_not_excluded_but_flagged_unverified`
  - `test_strict_allergy_excludes_may_contain`
  - `test_mild_allergy_keeps_may_contain`
  - `test_household_allergy_only_on_shared_food` (a chocolate with may_contain nuts is excluded; a perfume with unknown and a cake with no nuts stay)
  - `test_point_without_allergens_field_is_not_returned_for_allergy_search`: insert one raw point without the field; it is excluded, because the filter `must` requires the `allergens` key to exist when allergens are constrained.
  - `test_category_prefix_filter_every_level`
  - `test_age_restricted_hidden_unless_allowed`
  - `test_budget_and_stock_filters`
  - `test_cat_owner_excludes_lilies` (`exclude_toxic_to_pets=["cat"]`)
  - `test_diabetic_requires_sugar_free` (`dietary=["sugar_free"]`)
  - `test_verified_first_when_allergy_constraints`
  - `test_text_only_branch_switch`
  - `test_index_model_mismatch_raises`
  - `test_missing_collection_returns_empty`
  - `test_faq_search_returns_section_and_url`
- [ ] **Step 2: Run them.** Run `.venv/Scripts/python.exe -m pytest tests/memory/test_long_term.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** per design §5.8 and §8.
  - Each enabled branch is a `Prefetch` with the same filter and `limit=settings.catalog_search.prefetch_k`. They are fused with `FusionQuery(fusion=Fusion.RRF)`, with `limit=top_k`.
  - The household rule is a nested `must_not` filter: `family in shared` AND (`allergens` any X OR `may_contain_allergens` any X).
- [ ] **Step 4: Run the tests.** Expected: 16 passed.
- [ ] **Step 5: Commit.** The message is `feat(memory): TurnConstraints, safety filter builder and multimodal hybrid search`.

### Task 15: Profile ↔ catalog alignment

**Files:**
- Create: `src/concierge/ingest/alignment.py`, `tests/ingest/test_alignment.py`

**Interfaces:**
- Consumes: `get_profile_mapping`, `get_taxonomy` (the families that carry each attribute), the enriched products.
- Produces:
  - `FieldCoverage(field: str, attribute: str, families: list[str], coverage: float, role_before: list[str], role_after: list[str])`
  - `attribute_coverage(enriched: list[dict], min_coverage: float) -> list[FieldCoverage]`. It covers only fields with a `filter` role. A value counts as filled when it is not `None`, `[]` or `["unknown"]`.
  - Safety fields keep their roles. Other fields below `min_coverage` get `filter` replaced by `critic`.

- [ ] **Step 1: Write failing tests**:
  - `test_low_coverage_fit_field_becomes_critic_only`
  - `test_safety_field_never_downgraded`
  - `test_unknown_counts_as_empty`
  - `test_only_families_with_the_attribute_count`
- [ ] **Step 2: Run them.** Run `.venv/Scripts/python.exe -m pytest tests/ingest/test_alignment.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the tests.** Expected: 4 passed.
- [ ] **Step 5: Commit.** The message is `feat(ingest): profile-to-catalog attribute coverage alignment`.

---

## Task 16: Final data run, notebook 02, docs (waits for the picture run)

**Precondition:**
- Background task `b0k0n2nae` has finished.
- Phase 1 Task 11 is complete: its data files are committed, including `catalog.json`, and notebook 01 passes.

Check both in the Phase 1 ledger before starting.

**Files:**
- Create: `notebooks/02_ingest_and_rag.ipynb`, `reports/enrichment_manual_check.csv`, `tests/ingest/test_alignment_committed.py`
- Modify: `config/profile_mapping.yaml` (roles after alignment), `scripts/run_notebooks.py` (`timeout=1800`), `README.md`, `docs/superpowers/plans/2026-12-06-00-roadmap.md`, `.gitignore` (if `qdrant_data/` is missing from it)

- [ ] **Step 1: Run the final ingest.** Run `make ingest`. Expected:
  - `data/catalog_enriched.json` has the same count as `catalog.json`.
  - The manifest counts are: catalog points = products; image vectors ≈ products with a local image; FAQ chunks > 20.
- [ ] **Step 2: Do the manual check of 50 products.**
  - Sample 50 products with seed 42.
  - For each, compare `family`, `product_type`, `occasions`, `allergens`, `ingredients_verified` and `colours` with the product's name, specs, description and image read.
  - Write `reports/enrichment_manual_check.csv` with the columns `id, attribute, value, correct (y/n), note`. Fix any rule that is wrong on more than 2 products, then re-run Step 1.
- [ ] **Step 3: Run the alignment.**
  - Run `attribute_coverage` on the final data. Edit `profile_mapping.yaml` roles to match, with a comment naming the coverage numbers.
  - Write `test_mapping_matches_committed_coverage`: it recomputes from `data/catalog_enriched.json`, then asserts the YAML roles equal `role_after`.
  - Run it. Expected: PASS.
- [ ] **Step 4: Build `notebooks/02_ingest_and_rag.ipynb`.** Its sections:
  1. Taxonomy mapping examples and unmapped paths.
  2. Enrichment coverage table per family.
  3. Manual-check accuracy.
  4. Alignment table.
  5. Index stats from the manifest; the notebook builds the index only if `manifest_is_current` is false.
  6. Example searches: "pink roses bouquet" (text-only vs hybrid), "chocolate cake" with a severe nut allergy (shows verified first, with the warning line for unverified ones), "Hilton cakes" via `kapruka_category`, flowers for a cat owner.
  7. Two FAQ searches with sections and URLs.
  
  The notebook shows no images, and it closes the Qdrant client at the end.
- [ ] **Step 5: Re-seed and run the checks.** Run `.venv/Scripts/python.exe scripts/seed_profiles.py`, then `make check`. Expected: all tests pass, and notebooks 00–03 print `PASS`.
- [ ] **Step 6: Update the docs.**
  - README: add `make ingest` and `make seed`, the Qdrant local single-process note, the unknown-ingredients rule (user decision), the price bands, and the "Key Ingredients counts as a full list" assumption.
  - Roadmap: Phase 2 status.
- [ ] **Step 7: Commit and push.**
  - Run `git add data/catalog_enriched.json data/index_manifest.json reports/enrichment_report.json reports/enrichment_manual_check.csv notebooks/02_ingest_and_rag.ipynb notebooks/03_memory.ipynb config/ scripts/run_notebooks.py README.md docs/ tests/`, then commit with the message `feat: Phase 2 final data run, notebook 02, alignment, docs` plus the trailer.
  - Then `git push`.
