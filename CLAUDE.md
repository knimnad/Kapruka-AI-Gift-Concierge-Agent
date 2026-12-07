# Kapruka "Gift-Concierge" Agent — Build Guide

This file is the main guide for building this project. Read it fully before writing any code, and follow it in every session.

The project is **Mini Project 03** of the Zuu Crew AI "AI Engineer Essentials" bootcamp. The owner is a student who wants the best possible result, so build it to a production-quality standard, not a minimal demo.

---

## 1. Hard rules (breaking these loses marks)

1. **No agent frameworks.** Do NOT use LangGraph, CrewAI, LangChain (agents, chains, or LCEL), LlamaIndex agents, AutoGen, Semantic Kernel, or any similar orchestration framework. Using LangGraph or CrewAI gives a 50% penalty. All orchestration must be plain Python written by us: the router, agents, reflection loop, state and memory.
   - Allowed: LLM SDKs (`openai`, `google-genai`, `anthropic`), `qdrant-client`, `playwright`, `pydantic`, `python-dotenv`, `loguru`, `tiktoken`, `numpy`, `pandas`, `rank-bm25`, `pytest`, `fastembed` (text, sparse and CLIP embeddings), `tavily-python` (web search, FAQ path only), `pillow` (image resizing), `langfuse` (tracing and prompt management), `fastapi` + `uvicorn` (API for the UI).
   - Frontend: React + TypeScript (Vite) with Tailwind CSS. No agent logic in the frontend.
   - If you are unsure whether a library counts as a framework, **ask the user before adding it**.
2. **API safety.** Keep all keys in `.env` and load them with `python-dotenv`. Never hardcode keys. Commit a `.env.example` with empty values. Add `.env` to `.gitignore`.
3. **Domain.** Stay strictly on Kapruka (kapruka.com) and Sri Lankan e-commerce. Prices are in LKR. Delivery is to the 25 Sri Lankan districts.
4. **Real data only.** Every product the agent recommends must come from the crawled catalog. Never invent a product, price or availability.

---

## 2. The problem we solve

Today a customer says: *"I need a cake for my wife's birthday this Sunday. Same as last year."* A normal bot says it has no access to last year's order and asks what cake it was. The customer then has to explain: *"The nut-free chocolate one! She's allergic!"* The bot forgot important facts, and forgetting an allergy can be dangerous.

Our **Gift-Concierge** agent must:

- remember recipients (likes, dislikes, allergies, district, past gifts),
- search real Kapruka products,
- check whether delivery to the district is possible in time,
- check its own answer for safety (allergies) and preference fit before replying.

Target answer style: *"Based on your past orders, I've selected the nut-free fruit basket for your mother in Kandy. It can be delivered by Saturday."*

---

## 3. Marking scheme (plan effort with this)

| Part | What | Marks |
|---|---|---|
| 1 | Playwright crawler → `catalog.json` | 15 |
| 2 | 3-tier cognitive memory (ST, LT-RAG in Qdrant, Semantic JSON profiles) | 30 |
| 3 | Specialist orchestration (Router, Catalog agent, Logistics agent) | 30 |
| 4 | Reflection loop (Draft → Reflect → Revise) | 15 |
| 5 | Metrics + 10–15 page technical proposal (PDF) | 10 |
| Bonus | Concierge UI showing "Thinking" and "Memory Recall" | +10 |

**Final ZIP must contain:** code, notebooks, and the report (max 15 pages).

---

## 4. Tech stack

- Python 3.11+, dependencies in `pyproject.toml` (not `requirements.txt`).
- **LLM:** provider-agnostic wrapper. Default to OpenAI (`gpt-4o-mini`), but read the provider and model names from `.env` so they can be swapped (e.g. Gemini). **At the start, ask the user which provider they want to use.**
- **Embeddings:** one `embed()` function in `llm/client.py`, one model for the whole project (catalog and profile facts), set in `.env`. Options: OpenAI `text-embedding-3-small` or FastEmbed (e.g. `BAAI/bge-small-en-v1.5`, local and free). Always pass ready-made vectors to Qdrant; do not rely on Qdrant's hidden built-in embedding, so every part of the system uses the same model. Store the model name with every vector store; if the model changes, re-embed everything.
  - **Query vs passage.** `embed(texts, kind="query" | "passage")`. BGE-style models are trained with a short instruction in front of search queries only. The prefix is set in `settings.yaml` (`embeddings.query_prefix`, empty for models that don't need it). It is added for `kind="query"` and is part of the embedding cache key. Rule: **asymmetric** search (a short query against stored content) uses `query` for the query side and `passage` for the stored side: Recall (user message vs taste facts), catalog search, FAQ search. **Symmetric** comparisons (like against like) use `passage` on both sides: Distill duplicate checks (fact vs fact) and the CAG lookup (question vs cached question).
- **Image embeddings (multimodal):** a CLIP-style model that puts images and text in the same vector space, via an `embed_image()` / `embed_text_for_images()` pair in `llm/client.py`. Default: FastEmbed CLIP (`Qdrant/clip-ViT-B-32-vision` for images and `Qdrant/clip-ViT-B-32-text` for text queries). These two must always be used together. This is a separate vector space from the text model above; they are never compared with each other.
- **Image understanding (vision LLM):** at crawl time, a **free** vision LLM reads each product image and returns structured JSON (caption, visible items, colours, possible allergens, text on the product). Default: a small local model through **Ollama** (e.g. Qwen2.5-VL, Gemma 3, LLaVA or Moondream — confirm which runs well on the user's machine). Option: Gemini free tier (respect its daily limits). Paid vision APIs only after the user agrees. Provider and model are set in `.env`.
- **Crawler:** Playwright (async, headless Chromium).
- **Vector DB:** Qdrant. Support both local embedded mode (`QdrantClient(path="./qdrant_data")`) for easy development and a Docker/Cloud URL from `.env`.
- **Semantic memory:** JSON file (`data/recipient_profiles.json`), as the brief requires, plus a separate embedding cache file (`data/profile_embeddings.json`) for the free-text facts.
- **Logging:** `loguru`.
- **Tracing and observability:** LangFuse (see section 6, "Tracing with LangFuse").
- **Web search:** Tavily, **only** as the CRAG fallback in the FAQ path, restricted to kapruka.com. Never used for products.
- **Backend API:** FastAPI, streaming step events to the UI with Server-Sent Events (SSE).
- **UI:** React + TypeScript (Vite) + Tailwind CSS.
- **Tests:** pytest.

---

## 5. Folder structure

```
kapruka-gift-concierge/
├── CLAUDE.md
├── README.md
├── pyproject.toml
├── Makefile
├── .env.example
├── config/
│   ├── settings.yaml            # thresholds, top_k, max_iterations, budgets
│   ├── crawl_scope.yaml         # which categories to crawl, caps per category
│   ├── taxonomy.yaml            # families, product types, attribute definitions, mappings
│   ├── tag_rules.yaml           # keyword dictionaries per family
│   └── profile_mapping.yaml     # profile field → role (filter/safety/rank/wording) + product attribute
├── data/
│   ├── raw/                     # HTML snapshots for debugging
│   ├── images/                  # downloaded product images (resized), local only
│   ├── taxonomy_raw.json        # Kapruka category tree from the sitemaps
│   ├── catalog.json             # crawler output (raw)
│   ├── faq_pages.json           # crawled FAQ / policy pages (clean Markdown)
│   ├── catalog_enriched.json    # catalog + tags/allergens
│   ├── recipient_profiles.json  # semantic memory (text only, source of truth)
│   ├── profile_embeddings.json  # embedding cache for free-text facts
│   ├── delivery_rules.json      # logistics data for 25 districts
│   └── sessions/                # short-term memory persistence
├── src/concierge/
│   ├── config.py
│   ├── llm/
│   │   ├── client.py            # chat(), chat_json(), embed() + token/latency tracking
│   │   └── prompts.py           # all prompts in one place, versioned
│   ├── crawler/
│   │   ├── discover.py          # robots.txt + sitemaps → category tree + URLs
│   │   ├── listing_crawler.py   # category pages → product URLs + listing memberships
│   │   ├── product_crawler.py   # product pages → raw fields, images
│   │   ├── image_reader.py      # vision LLM → structured image JSON at crawl time
│   │   ├── faq_crawler.py       # FAQ, delivery, payment and policy pages
│   │   └── parsers.py
│   ├── ingest/
│   │   ├── taxonomy.py          # maps Kapruka categories/listings to family, type, occasions
│   │   ├── tag_rules.py         # keyword rules per family (default, free)
│   │   ├── enrich.py            # catalog.json → catalog_enriched.json (+ optional LLM fallback)
│   │   ├── image_embed.py       # CLIP image embeddings
│   │   └── indexer.py           # embed + upsert to Qdrant (named vectors)
│   ├── memory/
│   │   ├── short_term.py
│   │   ├── long_term.py         # Qdrant catalog retrieval
│   │   ├── semantic.py          # recipient profiles (read/write)
│   │   ├── fact_embeddings.py   # embedding cache for profile facts
│   │   ├── recall.py            # hybrid recall: exact + similarity + ST
│   │   └── distill.py           # fact extraction: add / overwrite / skip
│   ├── agents/
│   │   ├── router.py
│   │   ├── catalog_agent.py
│   │   ├── faq_agent.py
│   │   ├── logistics_agent.py
│   │   ├── synthesiser.py
│   │   ├── safety_check.py      # code safety check used inside Reflect
│   │   └── reflection.py
│   ├── tools/
│   │   ├── catalog_search.py    # Qdrant catalog search + catalog CRAG
│   │   ├── faq_search.py        # Qdrant FAQ search + FAQ CRAG
│   │   ├── web_search.py        # Tavily, kapruka.com only
│   │   ├── cag_cache.py         # semantic answer cache (FAQ path only)
│   │   └── delivery_check.py
│   ├── orchestrator.py          # the main loop, plain Python
│   ├── state.py                 # AgentState dataclass / pydantic model
│   └── tracing.py               # LangFuse setup, @observe wrappers, no-op fallback
├── api/
│   ├── main.py                  # FastAPI app: /chat (SSE), /profiles, /health
│   └── schemas.py               # request/response + UI event models
├── frontend/                    # React + TypeScript (Vite) + Tailwind
│   ├── src/
│   │   ├── components/          # ChatWindow, ProductCard, ThinkingPanel, MemoryBadge, ProfileSidebar
│   │   ├── hooks/               # useChatStream (SSE)
│   │   └── api/                 # typed API client
│   └── package.json
├── eval/
│   ├── scenarios.json
│   └── run_eval.py
├── notebooks/
│   ├── 01_crawler.ipynb
│   ├── 02_ingest_and_rag.ipynb
│   ├── 03_memory.ipynb
│   ├── 04_orchestration_and_reflection.ipynb
│   └── 05_evaluation.ipynb
├── reports/
│   ├── metrics.json
│   ├── figures/
│   └── proposal_draft.md
└── tests/
```

---

## 6. Architecture

```mermaid
flowchart LR
    S([START]) --> RC[Recall]
    STM[(Short-Term Memory)] --> RC
    SEM[(Recipient Profiles)] --> RC
    RC --> RT{Router}
    RT --> CA[Catalog Agent]
    RT --> LA[Logistics Agent]
    RT --> FA[FAQ Agent]
    RT --> DA[Direct]
    CA --> Q[(Qdrant Catalog)]
    CA -.->|weak| CA
    LA --> DR[(Delivery Rules)]
    FA --> CG{CAG}
    CG -->|hit| SY
    CG -->|miss| FQ[(Qdrant FAQ)]
    FQ -->|weak| TV[Tavily]
    FQ --> SY
    TV --> SY
    CA --> SY[Synthesise]
    LA --> SY
    DA --> SY
    SY --> RF{Reflect}
    RF -->|fail| RV[Revise]
    RV --> RF
    RF -->|pass| AN([Answer])
    RF -->|pass| SM[Save Memory]
    RF -->|pass| DS[Distill]
    SM --> STM
    DS --> SEM
```

There is **no separate Profile Agent.** Semantic memory is read in Recall and written in Distill. The specialists only do catalog search and logistics.

### Orchestrator loop (one user turn)

1. **Recall (hybrid)** – runs first, before any routing. Loads short-term turns and recipient facts into `AgentState` (details in "Hybrid Recall" below). The router and all specialists read memory from the state; they never load it themselves.
2. **Route** – the Router LLM reads the message + recalled memory and returns a `RouteDecision` (JSON). Like the course's router, it only decides where to go and extracts the `params` this turn needs: a clean search text, the recipient, district, date and **turn constraints** (e.g. exclude nuts, max budget). The router does **not** extract facts to remember; that is only Distill's job.
3. **Build turn constraints** – merge the router's constraints with the constraints already stored in the recalled profile into one object, `state.constraints`. Which profile fields become which constraints is read from `config/profile_mapping.yaml`: allergies (+ severity), household allergies (for shared food), dietary, avoid_ingredients, health flags, pets, pollen sensitivity, avoid_families, sizes, gender, age and the budget for this occasion. This is the single source used by the Qdrant filters and by the safety check inside Reflect. The current message is the main source, so a fact said in this same message (or earlier in the chat) is used right away. Nothing is written to disk here.
4. **Dispatch** – run only the needed specialists (Catalog, Logistics, FAQ, Direct). When more than one is needed, run them in parallel (`ThreadPoolExecutor`). Each path has its own retrieval rules (see "Retrieval paths" below). If the message was only a preference update, skip the specialists and go straight to Synthesise with a short confirmation.
5. **Synthesise** – the LLM writes the draft answer using only the tool results and the recalled memory.
6. **Reflect / Revise** – Reflect checks the draft in one step with two checks: the LLM critic (the course's Reflection pattern) and a code safety check against `state.constraints` (see Phase 4). If either fails, Revise fixes the draft and Reflect runs again.
7. **When Reflect passes**, three things happen:
   - **Answer** – the final answer is sent to the user straight away.
   - **Save Memory** – the user message and final answer are written to short-term memory.
   - **Distill** – runs in the background after the answer is sent (details below).
8. **Distill** – a background LLM reads the finished turn (the user's message and the agent's answer) and extracts standalone, lasting facts, as in the Week 07 semantic memory slide. Each fact is then added, overwritten or skipped against the stored profile. Chosen gifts are recorded in `past_gifts`. Distill is the **only** place where facts are extracted and saved.

Each step is traced in LangFuse, and also sends a small UI event (`{step, status, summary, latency_ms}`) to the React app through SSE. The UI events and the LangFuse traces are separate: UI events are for the customer, LangFuse is for the developer.

### Retrieval paths: RAG, CRAG and CAG

There are **two separate retrieval paths**, chosen by the router. They never mix.

**Product path (`catalog_search`) – Qdrant catalog only.**
- RAG: multimodal hybrid search in `kapruka_catalog` with the turn constraints as filters (Phase 2b).
- **Catalog CRAG (no LLM):** the result is "weak" if the top fused score is below `crag.catalog_min_score` or fewer than `crag.catalog_min_results` (e.g. 3) products are left after filters. Then search again once: larger k (e.g. 5 → 15) and relax only **soft** conditions, in this order: budget +20%, similar categories, drop colour/style words. **"Similar categories" comes from Kapruka's own tree in `taxonomy_raw.json`:** first the sibling categories under the same parent (e.g. `Cakes > Kapruka Cakes > Loaf Cakes` → the other `Cakes > Kapruka Cakes > …` leaves), then the whole parent, then any category in the same `family`. **Never relaxed: allergies (with severity and household allergies), dietary needs, avoided ingredients, pet toxicity, pollen sensitivity, age restrictions and stock.**
- If it is still weak, return what exists and say so honestly (e.g. "I found only one nut-free vegan cake in your budget").
- **Never calls Tavily and never uses products from outside the crawled catalog.** Products, prices and stock come only from Qdrant.

**FAQ path (`faq`) – general questions about Kapruka** (returns, refunds, payment methods, order tracking, delivery policy, holidays, contact details).
1. **CAG** – embed the question and search the `cag_cache` collection. Cosine ≥ `cag.threshold` (0.90, as in Week 07) and not expired → return the cached answer immediately (no LLM).
2. **RAG** – search the `kapruka_faq` collection (crawled FAQ / policy pages).
3. **FAQ CRAG** – if the top score is below `crag.faq_min_score`: first retry with a larger k and a rewritten query (one small LLM call); if still weak, call **Tavily** with `include_domains=["kapruka.com"]`. Keep the source URLs.
4. The Synthesiser writes the answer with the source links, then Reflect checks it (grounding: the answer must be supported by the FAQ chunks or Tavily results).
5. **Save to CAG** only if all are true: Reflect passed, every source is from kapruka.com, and the answer contains no personal data, no product recommendations, no prices and no stock.

**CAG rules (FAQ path only):**
- Cache entry: question, question embedding, answer, source URLs, `kind`, `created_at`, `expires_at`.
- `kind = stable` (returns, payment methods, contact) → expiry `cag.ttl_stable_hours` (e.g. 168 = 7 days).
- `kind = time_sensitive` (the question mentions "today", "tomorrow", "this week", "now", a date, Poya, Avurudu, Christmas, Vesak, delays or closures) → expiry `cag.ttl_time_sensitive_hours` (e.g. 3), or not cached if set to 0. Detect with a keyword list; the router can also flag it.
- **Never** use CAG for `catalog_search`, `logistics_check`, `preference_update` or anything that uses a recipient profile. This prevents cache poisoning (Week 07) and giving one user's answer to another.
- Expired entries are ignored and removed.

**Mixed and unclear questions:**
- Several intents (e.g. "find a cake for my wife, and can I pay cash on delivery?") → run the paths in parallel; the Synthesiser combines them.
- Router confidence below `router.min_confidence` between `faq` and `catalog_search` → run both **free** searches (catalog + FAQ Qdrant), but **do not call Tavily** and do not use CAG. The Synthesiser uses whichever results are relevant, or asks one short clarifying question.

**Other small caches (safe, save cost):** an embedding cache for repeated texts, and a catalog search-result cache keyed by `search_text` + constraints with a short expiry (e.g. 10 minutes). Keep long system prompts first and unchanged in every call so provider prompt caching works (Week 05 KV-cache slide).

### Tracing with LangFuse

- One LangFuse **trace per user turn**, with `session_id` (chat session), `user_id` and tags (the chosen intents).
- Use the `@observe` decorator, following the course pattern:
  - **Spans** (normal functions, measure latency): `recall`, `build_constraints`, `dispatch`, `catalog_search`, `catalog_crag`, `cag_lookup`, `faq_search`, `faq_crag`, `web_search`, `cag_save`, `delivery_check`, `safety_check` (inside Reflect), `save_memory`, `distill`.
  - **Generations** (`as_type="generation"`, LLM calls, capture model, tokens and cost): `router`, `synthesiser`, `reflection_critic`, `reflection_revise`, `distill_facts`, `faq_query_rewrite`, and `enrich_product_llm` (only when the LLM fallback is on).
- Add **scores** to each trace: `reflection_pass` (0/1), `reflection_iterations`, `violations_caught_by_critic`, `violations_caught_by_safety_check`, `router_confidence`, `cag_hit` (0/1), `catalog_crag_triggered`, `faq_crag_triggered`, `tavily_called` (0/1). These feed the evaluation in Phase 5.
- **Prompt management:** load prompts from LangFuse at runtime with a local fallback from `llm/prompts.py`, e.g. `fetch_prompt("kapruka-router-system", fallback=ROUTER_SYSTEM_FALLBACK)`. Provide a script to upload all local prompts to LangFuse.
- **Never break the app:** if LangFuse keys are missing or the service is down, all decorators become silent pass-throughs.
- Before writing tracing code, check the installed `langfuse` SDK version and follow its current docs (the decorator import path and API changed between major versions). Do not guess the API.
- Only demo data is used, but still do not send API keys or raw `.env` values in trace inputs.

### Hybrid Recall

Recall combines three sources and fits them into a token budget (60% short-term, 40% long-term facts, as in Week 07, counted with `tiktoken`).

1. **Short-term memory** – the last N turns of this session.
2. **Exact lookup (structured facts, safety-critical).** Find the recipient(s) this message is about, with no LLM: match each recipient's `relation`, `name` and `aliases` ("wife", "amma", "mother", "Nimali") in the message, and if none match, use the last recipient mentioned in short-term memory. For each matched recipient, **always** load the whole `safety` group, the `fit`, `logistics` and `occasions` groups, and `past_gifts`. If no recipient can be found, load a short summary of all recipients' allergies (with household allergies), pets and districts, so nothing safety-related is ever missed.
3. **Taste facts: topic first, then similarity.** The taste facts are likes, dislikes, interests, favourite brands, style, flavours, flower preferences and notes.
   - If the recipient has only a few taste facts (below `recall_load_all_threshold`, e.g. 15), skip both steps below and load all of them.
   - **a. Topic match (no LLM).** Find the topics in the message with the keyword dictionaries from `tag_rules.yaml` / `taxonomy.yaml` ("cake" → `cakes_bakery`, "flowers" → `flowers_plants`). Add the families of the products shown last turn (from short-term memory, for "make it cheaper"). Expand each topic with `related_topics` from `config/profile_mapping.yaml` (e.g. `cakes_bakery` → `chocolates_sweets`, `fruit_veg`; `hampers_combos` → all food topics; `flowers_plants` → `colour`). Load **every** taste fact whose `topic` matches. This is why a general question like "a birthday cake for my wife" still finds "dark chocolate", which a pure similarity score would rank low.
   - **b. Similarity fill.** Embed the user message (`kind="query"`) and compare it (cosine, NumPy) with the cached vectors of the remaining taste facts (`kind="passage"`). Add the top `recall_top_k` above `recall_min_score` (both in `settings.yaml`).
   - Topic-matched facts come first inside the 40% long-term token budget. The final values of `recall_top_k`, `recall_min_score` and the fact embedding text format are chosen with the labelled recall test in 2e.

Allergies and other structured fields are **never** found by similarity search. They are always loaded by exact lookup.

Recall writes the result to the state as `recalled_st`, `recalled_structured` and `recalled_soft`, plus a list of which facts were used (for the UI "Memory found" badge and for LangFuse).

### Distill: add, overwrite or skip

Distill runs after the answer is sent (it adds no latency to the reply). It works in three steps:

1. **Trigger check (no LLM).** Skip Distill for turns with nothing to learn: greetings, thanks, very short messages, or `direct` chit-chat with no recipient mentioned. Skipped turns save cost; log them in LangFuse.
2. **Extract (`distill_facts`, an LLM generation).** The LLM receives the user's message, the agent's final answer and the recipient's current profile. The prompt asks for **standalone, lasting facts** about gift recipients, for **any field in the profile schema** (section 2d: safety, fit, taste, logistics, relationship, occasions, aliases and the outcome of past gifts), plus sender-level preferences. The allowed `field` values come from `config/profile_mapping.yaml`, so the prompt and the schema never drift apart. The prompt tells the LLM to **ignore one-time requests** (e.g. "wants a cake for Sunday" is not a fact) and to **never infer safety facts**: only allergies, intolerances, diets and health flags that the user states. Include a few examples in the prompt. Output is validated JSON:
   `[{"recipient": "wife", "field": "allergies", "value": "nuts", "severity": "severe"}, {"recipient": "wife", "field": "likes", "value": "dark chocolate"}, {"recipient": "mother", "field": "aliases", "value": "amma"}, {"recipient": "wife", "field": "household_allergies", "value": "nuts", "member": "son"}]`
3. **Decide (add, overwrite or skip)** for each extracted fact:

| Result | When | Action |
|---|---|---|
| **New** | The fact is not in the profile | Add it to the JSON, embed it, add it to the cache |
| **Update** | The fact changes an existing one (new district, new budget, "she doesn't like roses any more") | Overwrite the old value in the JSON, update the cache (remove the old vector, add the new one) |
| **Duplicate** | The same meaning is already stored | No change |

How to decide:

- **Structured fields** (the `safety`, `fit`, `logistics` and `occasions` groups, `aliases`): normalise the value (lower case, synonym map, e.g. "nut", "nuts", "peanuts" → `nuts`) and compare exactly. Same value → duplicate, but refresh `last_confirmed`. Different value for a single-value field (district, area, a size, a budget) → update. New item in a list field → new.
- **Free-text facts** (the `taste` group) follow the course rule (Week 07: cosine ≥ 0.9 prevents near-identical facts). No LLM judge is used.
  - **Negation is handled by the extraction LLM, not by embeddings.** The `distill_facts` prompt must put the meaning into the field and keep the value short and positive: "she doesn't like roses any more" → `{"field": "dislikes", "value": "roses"}`, never `{"field": "likes", "value": "doesn't like roses"}`. So stored values contain no "not" words.
  - **Specific, short values.** Values are 2–6 word specific phrases with enough context to be clear on their own: "red roses", "dark chocolate", "Apple gadgets (iPhone, AirPods)", never a bare ambiguous word like "apple".
  - **Topic tag.** Each taste fact also gets a `topic` from a fixed list in `config/profile_mapping.yaml`: the product families from `taxonomy.yaml` (`flowers_plants`, `chocolates_sweets`, `cakes_bakery`, …) plus a few non-product topics (`hobby`, `colour`, `style`, `brand`, `general`). Output example: `{"recipient": "wife", "field": "likes", "value": "dark chocolate", "topic": "chocolates_sweets"}`. Recall uses this tag for its topic-first step.
  - **Opposite-field check first** (opposite pairs: `likes` ↔ `dislikes`, `favourite_colours` ↔ `disliked_colours`): if the new value matches a value in the opposite list (a new dislike "roses" while `likes` has "roses", or the reverse), by normalised exact match or cosine ≥ `distill_dup_threshold`, it is an **update**: remove it from the old list and add it to the new one.
  - **Same field:** embed the new value and compare with the recipient's stored values in the same field. Cosine ≥ `distill_dup_threshold` (default 0.90) → **duplicate**, no change. Otherwise → **new**.
  - `notes` should also be written as short positive statements by the extraction prompt, to keep negation out of stored text.
- **Allergies and the rest of the `safety` group (safety exception):** these rules cover allergies, household allergies, intolerances, dietary needs, avoided ingredients and health flags. A new safety fact is always added. Severity can only go up automatically (mild → severe). A safety fact is **never removed or downgraded automatically**; it is only removed when the user clearly says so (e.g. "she's not allergic to nuts any more"), and the reply must confirm the change.
- Every add or overwrite is logged in the LangFuse trace (old value → new value) and sent to the UI as a "Memory saved" event.
- Writes are safe: write both files to temp files, then rename. The JSON is the source of truth; if the cache is missing or out of date, rebuild it from the JSON.

### Embedding cache format (`data/profile_embeddings.json`)

```json
{
  "model": "text-embedding-3-small",
  "dim": 1536,
  "vectors": {
    "<sha256 of user_id|recipient|field|normalised text>": {
      "user_id": "u001",
      "recipient": "wife",
      "field": "likes",
      "topic": "chocolates_sweets",
      "text": "dark chocolate",
      "embed_text": "dark chocolate",
      "embedding": [0.012, -0.034]
    }
  }
}
```

- The key is a hash of the fact, so if the text changes, the key changes and the vector is recomputed automatically.
- On start-up, if `model` does not match the model in `.env`, re-embed all facts from the JSON.
- Remove cache entries whose facts are no longer in the JSON.

---

## 7. Build phases

Work **one phase at a time**. At the end of each phase: run the tests, show the user a short summary of what was built and how to run it, then **stop and wait for approval** before the next phase.

### Phase 0 — Project setup
- Create the folder structure, `pyproject.toml`, `.env.example`, `.gitignore`, `Makefile` (`make crawl`, `make ingest`, `make api`, `make ui`, `make eval`, `make test`), `config/settings.yaml` and `README.md`.
- Build `llm/client.py` with retries, a JSON mode with a pydantic validation retry (if the JSON is invalid, retry once with the error message), and token + latency tracking.
- Build `tracing.py` (LangFuse client, `@observe` wrappers, no-op fallback) and add the LangFuse and Tavily keys to `.env.example`.
- **Done when:** `make test` passes, a test LLM call works, and it appears as a trace in LangFuse.

### Phase 1 — Playwright crawler (15 marks)

**What we learned from the real site (check again before coding, the site can change):**
- Kapruka is a very large marketplace, not only a gift shop: 40+ top-level categories (cakes, flowers, chocolates, clothing, electronics, grocery, jewellery/watches, cosmetics, perfumes, fashion/shoes, toys, baby, books, sports, home & lifestyle, wine & spirits, pet care, religious items, automobile, vouchers, services and more), each with sub-categories, and thousands of partner-seller products ("partnercentral").
- `https://kapruka.com/sitemap.xml` is a sitemap index with separate sitemaps for **root categories, sub-categories, sub-sub-categories and product feeds** (including `domain=lk` versions and `type=pc` for partner products). Use these for URL discovery instead of clicking through menus.
- Product pages have a **breadcrumb** (e.g. `Home / Cakes / Kapruka Cakes / Loaf Cakes`), a **Details / Specs / Q&A** section, a weight line, labelled fields like "Key Ingredients" and "Cake Base", a rating and review count, a sold-out state, and **Open Graph / product meta tags** (`product:availability`, `product:brand`, `product:price:amount`, `product:price:currency`, `product:item_group_id`, `product:google_product_category`, `product:retailer_item_id`).
- Prices on the default site are shown in **USD**. Check whether the `/lk/` pages or `domain=lk` feeds show **LKR**, and store both when possible.
- The same product appears in many **listing pages** (e.g. a bouquet in "Birthday Flowers", "Pink Roses" and "Love And Romance"). These listing names are free, high-quality tags.

**Crawler design (`crawler/`):**
1. **Discover (`discover.py`).** Read `robots.txt` and follow it. Parse the sitemap index, then the category sitemaps, to build `data/taxonomy_raw.json`: the full category tree with URLs (L1 → L2 → L3), **kept exactly as Kapruka names it**. Each node records `id`, `name`, `url`, `level`, `parent` and `children`, so siblings are known (used by catalog CRAG and by exact category filters). Also collect product URLs from the product-feed sitemaps.
2. **Choose scope (`config/crawl_scope.yaml`).** The user decides which L1 categories to crawl and a cap per leaf category (e.g. 60 products), so the catalog stays a manageable size (target 2,000–5,000 products). **Skip by default:** real estate, mobile reloads, money transfer, services, tobacco, pest control, cleansers, sexual wellness and intimate essentials (not gifts, or not suitable for a gift agent).
3. **Listing pages (`listing_crawler.py`).** For each chosen category and sub-category page, handle dynamic loading (wait for selectors / network idle, scroll for lazy loading) and pagination / "load more". For every product card, record the product URL **and the listing it was found in**. Save these as `listing_memberships` on the product (e.g. `["Flowers > Birthday Flowers", "Flowers > Pink Roses"]`).
4. **Product pages (`product_crawler.py`).** Visit each unique product URL once and extract:
   - from **meta tags**: SKU, brand, availability, price and currency, item group, Google product category ID, main image,
   - from the **breadcrumb**: `category_path` (list of levels),
   - from the **page**: name, full description, bullet points, the Specs table and any labelled "Key: Value" lines (e.g. "Key Ingredients", "Cake Base", "Weight", "Warranty", "Material", "Size") into `specs`, weight, rating, review count, original and discounted price, sold-out state, seller name, Q&A pairs, all image URLs.
   Prefer structured sources (meta tags, breadcrumb, specs table) over free text. Save a few HTML snapshots per page type in `data/raw/` for debugging and tests.
5. **Images.** Download the main image (and up to 2 extra) to `data/images/{product_id}_{n}.jpg`: resize to max 512 px, convert to JPEG, skip placeholders and icons (< 100 px), retry failures, de-duplicate by file hash, record `image_status`. The images belong to Kapruka: use them only locally; the UI shows the original `image_url`.
6. **Image understanding with a free vision LLM (on by default, runs at crawl time).** Right after an image is downloaded, `image_reader.py` sends it to the configured vision LLM and asks for **structured JSON**, not a free-form caption:

   ```json
   {
     "caption": "round chocolate cake with glossy glaze, topped with chopped nuts and cherries",
     "visible_items": ["cake", "chopped nuts", "cherries"],
     "colours": ["brown", "red"],
     "possible_allergens": ["nuts"],
     "text_on_product": "Happy Birthday",
     "style": ["elegant"],
     "confidence": 0.7
   }
   ```

   - The prompt asks the model to describe **only what is visible**, never to guess ingredients it cannot see, and to return `[]` when unsure. Validate the JSON with pydantic; on invalid output retry once, then store `null`.
   - **Default provider: a local Ollama vision model** (free). Option: Gemini free tier. Measure the speed on 20 images first and show the user the estimated total time. If it is too slow, first run it for food, flowers, hampers and toys, and add other families later.
   - Results are cached by **image hash** in `data/image_reads.json`, so each image is read only once, and a crawl can resume after stopping.
   - The crawler also saves the image **alt text** for free (on Kapruka it is usually just the product name).
   - How the results are used: `caption` is added to the text used for the `text` embedding; `colours`, `visible_items`, `style` and `text_on_product` fill family attributes in Phase 2a; `possible_allergens` is extra allergen evidence (it can add an allergen, never remove one).
   - CLIP image vectors (Phase 2b) are still created for every image: CLIP handles visual similarity search, the vision LLM gives readable details. They work together.
7. **Robustness.** Polite delay (1–2 s) and a clear user agent, retries with backoff, timeouts, checkpoint/resume (do not re-crawl finished URLs), de-duplication by SKU and URL.

**`data/catalog.json` (raw, as extracted — no guessing here):**

```json
{
  "id": "cake00ka002186",
  "sku": "CAKE00KA002186",
  "name": "Signature Opera Chocolate Cake",
  "url": "https://www.kapruka.com/buyonline/...",
  "category_path": ["Cakes", "Kapruka Cakes", "Loaf Cakes"],
  "category": "Cakes",
  "subcategory": "Kapruka Cakes",
  "sub_subcategory": "Loaf Cakes",
  "listing_memberships": ["Cakes > Top Sellers", "Cakes > Kapruka Cakes"],
  "brand": "Kapruka",
  "seller": "Kapruka | partner name",
  "google_product_category_id": "1876",
  "price": {"amount": 20.87, "currency": "USD"},
  "price_lkr": null,
  "original_price": null,
  "discount_pct": null,
  "availability": "in_stock | out_of_stock | unknown",
  "description": "string",
  "bullets": ["string"],
  "specs": {"Key Ingredients": "Cake Flour, Sugar", "Cake Base": "Chocolate Sponge Base", "Weight": "1.0 KG"},
  "qa": [{"q": "Are Kapruka cakes Halal?", "a": "..."}],
  "rating": 4.6,
  "review_count": 37,
  "image_url": "string | null",
  "image_urls": ["string"],
  "image_paths": ["data/images/<id>_0.jpg"],
  "image_status": "ok | missing | failed",
  "image_alt": "string | null",
  "image_read": {"caption": "...", "visible_items": [], "colours": [], "possible_allergens": [], "text_on_product": null, "style": [], "confidence": 0.7},
  "scraped_at": "ISO-8601"
}
```

- **FAQ / policy pages.** `crawler/faq_crawler.py` crawls the help pages linked in the footer (FAQ at `/shop/faq`, refunds and returns, office locations, order tracking help, and delivery information). Clean each page into Markdown (Week 05) and save to `data/faq_pages.json` with `url`, `title`, `section`, `markdown`, `scraped_at`. Also use these pages to fill `data/delivery_rules.json` where they give real delivery information.
- Write `data/crawl_report.json`: category tree size, pages attempted / succeeded, products per L1 category, % of products with each field filled (breadcrumb, specs, brand, price, images, image reads), image-read speed and failures, errors, total time.
- **Done when:** the catalog covers the chosen categories with clean products, and the crawl report shows the success rate and field completeness per category.

### Phase 2 — Cognitive memory (30 marks)

**2a. Enrichment: structured product knowledge (low cost, runs on `catalog.json` after the crawl).**

Enrichment is a **separate step after crawling**: it reads `data/catalog.json` and writes `data/catalog_enriched.json`. The crawler only extracts what the site shows; enrichment normalises and tags it. This means the rules can be improved and re-run in seconds without crawling the site again, and each step can be tested on its own.

Most structure comes **free from the site itself** (breadcrumb, listing memberships, meta tags, specs table, vision LLM image reads). Keyword rules fill the rest. The LLM is only a last, optional fallback.

**Step 1 – Our own taxonomy (`config/taxonomy.yaml`).** Kapruka's menus mix product types, brands and occasions (e.g. "Cakes > Hilton Cakes" is a vendor, "Flowers > Birthday Flowers" is an occasion). Map Kapruka's categories into a clean structure:
- `family` – the product family that decides which attributes apply: `cakes_bakery`, `chocolates_sweets`, `flowers_plants`, `fruit_veg`, `food_restaurant`, `grocery`, `hampers_combos`, `wine_spirits`, `clothing`, `fashion_accessories` (bags, shoes, wallets, belts, eyewear), `jewellery_watches`, `beauty_fragrance` (cosmetics, perfumes, personal care), `health_wellness`, `electronics`, `home_lifestyle`, `toys_kids`, `baby_mother`, `books_stationery`, `sports_fitness`, `personalized_gifts`, `vouchers`, `religious`, `pet_care`, `automobile`, `other`.
- `product_type` – e.g. `gateau`, `sponge_cake`, `bouquet`, `potted_plant`, `smart_watch`, `air_fryer`, `saree`, `soft_toy`.
- Listing names are sorted into `occasion` (birthday, anniversary, wedding, newborn, get well, sympathy, congratulations, thank you, love and romance, children's day, teachers' day, Avurudu, Vesak, Christmas, and so on), `vendor` (Hilton, Java Lounge, Shangri-La…), `colour`, `flower_type` and `collection` (top sellers, same-day, on sale).
- Unknown categories map to `other` and are listed in a report, so the mapping can be extended.

**Step 2 – Family attributes (facets).** Every product gets the **common attributes**, plus the attributes of its family. Values come from specs, breadcrumb, listings, name, then the image read (`colours`, `visible_items`, `style`), in that order.

Common attributes (all products):

```json
{
  "family": "cakes_bakery",
  "product_type": "gateau",
  "brand": "Kapruka",
  "vendor": "Kapruka Cakes",
  "occasions": ["birthday", "anniversary"],
  "recipient_fit": {"gender": ["any"], "age_group": ["adult"], "relations": ["wife", "mother", "friend"]},
  "price_band": "budget | mid | premium | luxury",
  "is_physical": true,
  "is_perishable": true,
  "needs_fast_delivery": true,
  "same_day_available": true,
  "personalizable": false,
  "age_restricted": false,
  "gift_suitable": true,
  "tag_source": {"occasions": "listing", "allergens": "rules"},
  "tag_confidence": 0.9
}
```

Family attributes (examples; define all families in `config/taxonomy.yaml`):

| Family | Extra attributes |
|---|---|
| `cakes_bakery`, `chocolates_sweets`, `food_restaurant`, `grocery`, `hampers_combos` | `allergens`, `may_contain_allergens` ("may contain traces of …"), `dietary` (vegetarian, vegan, eggless, sugar_free, halal, gluten_free), `ingredient_flags` (alcohol, beef, pork, gelatin, caffeine), `ingredients`, `flavours`, `cake_base`, `weight_kg`, `serves`, `needs_refrigeration` |
| `flowers_plants` | `flower_types`, `colours`, `arrangement` (bouquet, basket, box, vase, potted), `stem_count`, `fragrant`, `toxic_to_pets` (e.g. lilies → `["cat"]`, from a list in `tag_rules.yaml`) |
| `fruit_veg` | `items`, `weight_kg`, `organic` |
| `wine_spirits` | `drink_type`, `volume_ml`, `abv` (always `age_restricted: true`) |
| `clothing` | `gender`, `age_group`, `sizes`, `colours`, `material`, `style` (saree, dress, shirt, sarong…) |
| `fashion_accessories`, `jewellery_watches` | `gender`, `material`, `metal`, `karat`, `gemstone`, `colours` |
| `beauty_fragrance`, `health_wellness` | `gender`, `volume_ml`, `skin_type`, `fragrance_family`, `ingredients`, `allergens` (e.g. nut oils in cosmetics) |
| `electronics` | `brand`, `model`, `device_type`, `warranty_months`, `power_w`, `capacity`, `connectivity`, `colours` |
| `toys_kids`, `baby_mother` | `age_range` (min/max years), `character` (licensed), `size_cm`, `battery_needed`, `small_parts_warning` |
| `books_stationery` | `author`, `language` (Sinhala, Tamil, English), `age_range`, `format` |
| `home_lifestyle`, `personalized_gifts` | `material`, `dimensions`, `colours`, `personalization_type` |
| `vouchers` | `vendor`, `value`, `delivery_method` (e-voucher / physical) |

**Step 3 – Keyword rules (free).** `ingest/tag_rules.py` uses dictionaries in `config/tag_rules.yaml` (not hardcoded), per family:
- allergens / dietary: nuts (nut, almond, cashew, walnut, peanut, pistachio, hazelnut, pecan, macadamia, praline, marzipan, nougat), gluten, dairy, eggs (not when "eggless"), alcohol, soy, sesame, seafood,
- "may contain" phrases ("may contain traces of nuts", "produced in a facility that handles…") → `may_contain_allergens`, kept separate from `allergens`,
- ingredient flags: alcohol, beef, pork, gelatin, caffeine → `ingredient_flags`,
- plants and flowers that are toxic to pets (lilies → cat; sago palm, aloe, etc. → cat and dog) → `toxic_to_pets`,
- colours, flower types, materials, sizes, gender words ("for her", "gents", "ladies", "men's", "kids"), age ranges ("3+ years", "0–12 months"), weight and volume patterns ("1.0 KG", "90ml").
- Run the rules on the specs first, then the name and bullets, then the description, then the image read. Record where each tag came from in `tag_source`.

**Step 4 – Safety defaults.**
- For food and beauty products, if no allergen evidence is found, set `allergens: ["unknown"]`, never an empty (safe) list.
- An allergen seen only in the image (`image_read.possible_allergens`) still counts (mark `tag_source.allergens = "image"`). Image evidence can add an allergen, never remove one.
- `wine_spirits`, `tobacco` and adult categories always get `age_restricted: true`.
- Conflicting text (e.g. the page says "whipping cream" in one place and "buttercream" in another) keeps **both** ingredients.

**Step 5 – LLM fallback (optional, off by default).** `enrichment.llm_fallback: false`. When switched on, it runs only for products where an important attribute is still missing after steps 1–4 (e.g. food with `allergens: ["unknown"]`, clothing with no gender). Test on 20 products and show the cost first.

**Quality check (for the report):** coverage per attribute and per family (how many products got a value, and from which source), plus a manual check of 50 random products to estimate accuracy. The coverage numbers also feed the **profile ↔ catalog alignment** step in 2d, which fixes the final role of each profile field.

**2b. Long-term memory (LT-RAG) in Qdrant.**
- Collection `kapruka_catalog` with **named vectors**, one point per product:
  - `text` – dense text embedding of a clean product card: name, category path, product type, brand, key specs, occasions, a short description and the image-read caption (text model),
  - `image` – CLIP embedding of the main product image (CLIP vision model); products without an image simply have no `image` vector,
  - `sparse` – BM25 sparse vector for keyword matching (FastEmbed),
  - payload – all product fields, tags and image paths.
- Record the model names and vector sizes in the collection metadata / a small `index_manifest.json`.
- **Kapruka's own hierarchy is kept in the payload next to our taxonomy.** Store `category_path` as is, plus `category_prefixes`: every level of the path as a full prefix string (`"Cakes"`, `"Cakes > Kapruka Cakes"`, `"Cakes > Kapruka Cakes > Loaf Cakes"`), so one keyword filter works at any level. Also store `listing_memberships` and `google_product_category_id`. Kapruka's names are used for exact filters when the user names a Kapruka category ("show me Hilton cakes") and for CRAG's sibling relaxation. Our `family` / `product_type` / `occasions` layer is used for preference matching.
- Create payload indexes on `family`, `product_type`, `category`, `subcategory`, `sub_subcategory`, `category_prefixes`, `listing_memberships`, `vendor`, `occasions`, `price_lkr`, `price_band`, `availability`, `allergens`, `may_contain_allergens`, `dietary`, `ingredient_flags`, `toxic_to_pets`, `fragrant`, `colours`, `flower_types`, `sizes`, `recipient_fit.gender`, `recipient_fit.age_group`, `age_restricted`, `is_perishable`, `same_day_available` and `brand`, so the agent can filter precisely (e.g. family = flowers_plants, occasion = anniversary, colour = red, price ≤ budget, exclude allergens, no lilies for a cat owner).
- **Retrieval (multimodal hybrid)**, using Qdrant's Query API with `prefetch` and reciprocal rank fusion (RRF), with the same payload filters on every branch:
  1. `text` branch – embed `search_text` with the text model,
  2. `image` branch – embed `search_text` with the **CLIP text encoder** and search the `image` vectors (text-to-image search, good for visual requests like "pink roses", "heart-shaped cake", "blue teddy bear"),
  3. `sparse` branch – BM25 on `search_text` (good for exact names and brands).
  RRF merges the three lists into one. Branch weights and top-k values are in `settings.yaml`, and each branch can be switched off (useful for the evaluation). Going beyond: a simple LLM re-rank of the top 20 → top 5.
- **Image search from the user (optional):** if the user uploads a photo ("something like this"), embed it with the CLIP vision model and search the `image` vectors directly.
- **FAQ collection `kapruka_faq`.** Split the FAQ Markdown with heading-aware chunking (Week 05), attach the heading path as metadata (e.g. "Delivery > Outstation"), embed with the text model, and store `url`, `title` and `section` as payload. Optional: parent-child chunks (search small chunks, return the parent section).
- **CAG collection `cag_cache`.** Stores cached FAQ answers with the payload described in section 6 ("Retrieval paths"). Only the FAQ path reads or writes it.

**2c. Short-term memory.**
- A per-session buffer of the last N turns (config), with a token budget counted by `tiktoken`, persisted to `data/sessions/{session_id}.json`.
- Handle references like "make it cheaper" or "the second one" by keeping the last shown products in the session state.

**2d. Semantic memory — recipient profiles** (`data/recipient_profiles.json`):

**Design rule: a field is stored only if it changes what the agent does.** Every profile field must drive at least one of: (1) a **hard filter** in Qdrant, (2) a **safety rule** in the Reflect safety check, (3) a **ranking** signal (soft preference), or (4) the **wording** of the answer. A field that does none of these is only a privacy risk. This also follows data minimisation under Sri Lanka's Personal Data Protection Act (No. 9 of 2022).

**Fact object.** Every list item, and every single-value fact that changes over time (district, area, sizes, budgets), is stored as a Fact with metadata:

```json
{"value": "nuts", "source": "user_stated | feedback | order | seed", "confidence": 1.0,
 "added_at": "YYYY-MM-DD", "last_confirmed": "YYYY-MM-DD"}
```

Taste facts also carry `"topic"` (see Distill in section 6). Allergy-type facts also carry `"severity": "severe | mild | unknown"`. Household allergies also carry `"member": "son"`. Stable descriptors (relation, name, aliases, gender, birth year, formality) are plain values.

**Profile shape** (`data/recipient_profiles.json`; `Fact(...)` below is shorthand for the Fact object):

```json
{
  "u001": {
    "user": {
      "name": "Kasun", "district": "Colombo", "default_budget_lkr": 10000,
      "gift_wrap": true, "card_tone": "warm", "reply_language": "en"
    },
    "recipients": {
      "wife": {
        "relation": "wife",
        "name": "Nimali",
        "aliases": ["wife", "nimali", "my wife"],
        "formality": "intimate | casual | formal",
        "gender": "female",
        "birth_year": 1992,
        "age_group": "adult",

        "safety": {
          "allergies": [Fact("nuts", severity="severe")],
          "intolerances": [Fact("lactose")],
          "dietary": [Fact("vegetarian")],
          "avoid_ingredients": [Fact("alcohol")],
          "health_flags": [Fact("diabetic")],
          "pollen_or_fragrance_sensitive": false,
          "pets": [Fact("cat")],
          "household_allergies": [Fact("nuts", member="son", severity="severe")]
        },
        "fit": {
          "sizes": {"clothing": Fact("M"), "shoes": Fact("38"), "ring": null, "kids": null},
          "favourite_colours": [Fact("pink")],
          "disliked_colours": [Fact("black")],
          "avoid_families": [Fact("wine_spirits")],
          "budget_lkr": {"default": {"min": null, "max": 8000}, "birthday": {"max": 10000}, "anniversary": {"max": 25000}},
          "language": "si | ta | en",
          "already_owns": [Fact("air fryer")],
          "household_size": 3
        },
        "taste": {
          "likes": [Fact("dark chocolate")],
          "dislikes": [Fact("red roses")],
          "interests": [Fact("gardening")],
          "favourite_brands": [Fact("Lindt")],
          "style": [Fact("elegant")],
          "flavours": [Fact("coffee")],
          "flower_preferences": [Fact("orchids")],
          "notes": [Fact("prefers small, elegant gifts")]
        },
        "logistics": {
          "district": Fact("Colombo"), "area": Fact("Colombo 07"),
          "delivery_place": "home | office", "preferred_time": "evening", "surprise": true
        },
        "occasions": {
          "important_dates": [{"occasion": "birthday", "date": "MM-DD", "remind_days_before": 7}],
          "celebrates": ["avurudu", "christmas"]
        },
        "past_gifts": [{"product_id": "...", "name": "...", "category_path": ["Cakes", "..."],
                        "occasion": "birthday", "date": "YYYY-MM-DD",
                        "outcome": "loved | ok | disliked | unknown", "reason": "string | null"}],
        "updated_at": "ISO-8601"
      }
    }
  }
}
```

**What each group does** (the machine-readable version lives in `config/profile_mapping.yaml`, which Recall, constraint building and the safety check read, so the mapping is data, not code):

| Group | Field | Drives | Product attribute it matches |
|---|---|---|---|
| Safety (never relaxed) | `allergies` + severity | filter + safety | `allergens`; if severe, also `may_contain_allergens` and `unknown` |
| | `intolerances` | safety (warn, not block) + wording | `allergens` |
| | `dietary` | filter + safety | `dietary` |
| | `avoid_ingredients` (alcohol, beef, pork, gelatin, caffeine) | filter + safety | `ingredient_flags`, `family = wine_spirits` |
| | `health_flags` (diabetic, pregnant only) | filter + safety | diabetic → `dietary: sugar_free`; pregnant → no alcohol, caution on cosmetics |
| | `pollen_or_fragrance_sensitive` | filter + safety | `fragrant`, families `flowers_plants`, `beauty_fragrance` |
| | `pets` | safety | `toxic_to_pets` (e.g. lilies → cat) |
| | `household_allergies` | filter + safety for shared items (cakes, hampers, food) | same as `allergies` |
| | `birth_year` / `age_group` | filter + safety | `age_range`, `small_parts_warning`, `age_restricted` |
| Fit (CRAG may relax) | `gender`, `age_group` | filter | `recipient_fit.gender`, `recipient_fit.age_group` |
| | `sizes` (each with a date) | filter | `sizes`; stale sizes trigger a confirm question |
| | `favourite_colours` / `disliked_colours` | rank / filter | `colours` |
| | `avoid_families` | filter | exclude `family` |
| | `budget_lkr` per occasion | filter | `price_lkr` |
| | `language` | filter | `language` (books, cards) |
| | `already_owns` | rank (push down) | `product_type` |
| | `household_size` | rank | `serves`, `weight_kg` |
| Taste (similarity + ranking) | `likes`, `dislikes`, `interests`, `favourite_brands`, `style`, `flavours`, `flower_preferences`, `notes` | rank + wording | text search, `brand`, `flavours`, `flower_types`, `style` |
| Logistics | `district`, `area`, `delivery_place`, `preferred_time`, `surprise` | delivery check + wording | `delivery_rules.json`, `is_perishable`, `same_day_available` |
| Relationship | `relation`, `name`, **`aliases`** | **Recall exact lookup** | — |
| | `formality` | rank + critic | `recipient_fit.relations`, `product_type` (e.g. no intimate gifts for a boss) |
| Occasions | `important_dates`, `celebrates` | wording + proactive reminders (roadmap) | `occasions` |
| History | `past_gifts` (+ outcome, reason) | "same as last year", rank (avoid repeats, avoid disliked types) | `product_id`, `product_type` |
| User (sender) | `default_budget_lkr`, `gift_wrap`, `card_tone`, `reply_language` | wording + defaults | — |

**Rules:**
- **Safety facts are only stored when the user states them** (`source: user_stated`). Distill never infers an allergy, intolerance, health flag or diet from feedback or orders.
- **Privacy:** never store religion, medical diagnoses beyond the fixed `health_flags` list, phone numbers or full street addresses. Store what the person avoids or celebrates (`avoid_ingredients: alcohol`, `dietary: halal`, `celebrates: ramazan`), not the label behind it.
- **Staleness:** facts older than `profile.stale_after_days` (per field in `settings.yaml`, e.g. kids' sizes 120 days, adult sizes 365, budget 365) are still used, but the Synthesiser asks one short confirm question ("Is she still size M?"). Answering it updates `last_confirmed`.
- **Aliases:** Distill adds new names the user uses for a recipient ("amma", "ammi", "mom") to `aliases`, so Recall's exact lookup finds them next time.
- The JSON holds text only and stays readable. Taste facts get vectors in `data/profile_embeddings.json` (see section 6).
- Reads happen only in Recall (hybrid); writes happen only in Distill (add / overwrite / skip). See section 6 for all rules.
- **Profile ↔ catalog alignment (after the Phase 1 crawl and Phase 2a enrichment):** for each profile field in `config/profile_mapping.yaml`, check the coverage of its product attribute in `catalog_enriched.json`. A field whose attribute covers less than `profile.min_attribute_coverage` (e.g. 30%) of its families is downgraded from hard filter to **critic-only** (the LLM critic and the wording still use it, but Qdrant does not filter on a mostly-empty attribute). Safety fields are never downgraded: missing attribute values on food or beauty products already count as `unknown` (Phase 2a Step 4). Record the final field list and each field's role in `profile_mapping.yaml` and in the report.
- Seed 3–5 demo users with realistic Sri Lankan profiles that exercise these fields. They must include the "wife, nut allergy, chocolate cake last year" case from the brief, plus a household-allergy case (a son with a nut allergy and a family cake), a cat owner (no lilies), a diabetic parent (sugar-free) and a child with a stale clothing size.

**2e. Small embedding experiment (for the report).** In `03_memory.ipynb`, embed a few fact pairs with the chosen model and print their cosine scores, for example: "loves roses" / "doesn't like roses", "likes dark chocolate" / "hates dark chocolate", "dark chocolate" / "dark chocolate cake", "lives in Kandy" / "lives in Galle", "nuts" / "peanuts". Show a small table and explain what it means: negated sentences can still score high, which is why negation is turned into the field name during extraction instead of being left in the text. Use the results to confirm or adjust `distill_dup_threshold`.

**Labelled recall test (sets the Recall values).** Build `eval/recall_set.json`: about 20 user messages over the seeded profiles, each listing the taste facts it **should** recall. Include general ones ("birthday gift for my wife"), specific ones ("pink flowers for amma") and follow-ups ("make it cheaper"). In `03_memory.ipynb`, compare these setups with Recall@k and precision:
- fact embedding text: the value only (`"dark chocolate"`) vs topic + value (`"chocolates_sweets: dark chocolate"`),
- with vs without the query prefix (`embeddings.query_prefix`),
- similarity only vs topic-first + similarity.

Pick the best setup and write `recall.fact_embed_template`, `recall_top_k` and `recall_min_score` into `settings.yaml`. Show the comparison table in the notebook and in the report.

**Done when:** notebook `03_memory.ipynb` shows each memory tier working on its own, plus the embedding experiment table and the labelled recall test table.

### Phase 3 — Specialist orchestration (30 marks)

**Router** (`agents/router.py`) returns a validated pydantic `RouteDecision`:

```json
{
  "intents": ["catalog_search", "logistics_check"],
  "confidence": 0.92,
  "reasoning": "User wants a birthday cake for his wife, delivered to Kandy",
  "params": {
    "recipient": "wife",
    "district": "Kandy",
    "occasion": "birthday",
    "delivery_date": "YYYY-MM-DD",
    "search_text": "chocolate birthday cake",
    "constraints": {
      "families": ["cakes_bakery"],
      "product_types": [],
      "occasion": "birthday",
      "colours": [],
      "gender": null,
      "age_group": null,
      "sizes": {},
      "exclude_allergens": ["nuts"],
      "exclude_may_contain": false,
      "dietary": [],
      "exclude_ingredients": [],
      "exclude_toxic_to_pets": [],
      "exclude_fragrant": false,
      "kapruka_category": null,
      "exclude_families": [],
      "allow_age_restricted": false,
      "budget_max_lkr": 6000,
      "in_stock_only": true,
      "same_day_needed": false
    }
  }
}
```

- Intents: `catalog_search` (products), `faq` (general questions about Kapruka: returns, payment, tracking, policies, holidays), `logistics_check` (can this be delivered to this district by this date), `preference_update`, `direct` (greetings/chit-chat).
- Put clear examples in the router prompt: "find a chocolate cake for my wife" → `catalog_search`; "what's your return policy?" / "can I pay cash on delivery?" → `faq`; "can a cake reach Jaffna by tomorrow?" → `logistics_check`; "my mother moved to Galle" → `preference_update`; "thanks!" → `direct`.
- For `faq`, the router also sets `params.time_sensitive: true | false`. `preference_update` is only a label: it means "the user is telling us something about a recipient, no search needed". No agent is called; the Synthesiser gives a short confirmation, and Distill saves the fact after the reply.
- The router's `constraints` are for **this turn only** (search filters and the Reflect safety check). They are never saved directly. If the user says "my wife is allergic to nuts, find her a cake", the router puts nuts in `exclude_allergens` so this search is safe, and Distill separately saves the allergy for future chats.
- The router receives the recalled memory, so it can resolve "same as last year" or "for my wife" using `past_gifts` and profiles that are already in the state.
- `search_text` must never contain negative words like "no nuts" or "allergic to nuts". Embeddings do not understand negation, so these words would pull nut products closer. All negative requirements go into `constraints`.
- One message may contain several intents. If the JSON is invalid or the confidence is low, fall back to `direct` and ask one short clarifying question.
- Resolve relative dates ("this Sunday") using the current date in Sri Lanka time (Asia/Colombo).

**Catalog agent.** Uses the `catalog_search` tool. Runs the multimodal hybrid search (text + CLIP image + BM25, fused with RRF) on `search_text`, with `state.constraints` as Qdrant payload filters on every branch (Kapruka category via `category_prefixes` when the user names one, family, product type, occasion, colours, gender, age group, size, exclude allergens and families, age-restricted items only if allowed, max budget, in stock, same-day if needed), and returns top products with reasons. For "same as last year", look up `past_gifts` first and search for that product or the closest available match.

**Logistics agent.** Uses the `delivery_check` tool on `data/delivery_rules.json`, covering all 25 districts: Colombo, Gampaha, Kalutara, Kandy, Matale, Nuwara Eliya, Galle, Matara, Hambantota, Jaffna, Kilinochchi, Mannar, Vavuniya, Mullaitivu, Batticaloa, Ampara, Trincomalee, Kurunegala, Puttalam, Anuradhapura, Polonnaruwa, Badulla, Monaragala, Ratnapura, Kegalle.

```json
{
  "district": "Kandy",
  "province": "Central",
  "standard_delivery_days": 2,
  "same_day_available": false,
  "perishables_allowed": true,
  "order_cutoff_hour": 14,
  "source": "kapruka.com delivery page | assumption"
}
```

- First try to find Kapruka's real delivery information on their website. Where it is not available, use clearly marked assumptions (`"source": "assumption"`) and list them in the README and report.
- The tool is deterministic (plain code, no LLM): given a district, product (perishable or not) and target date, it returns feasible yes/no, the earliest date and the reason.

**FAQ agent.** Runs the FAQ path: CAG → FAQ RAG → FAQ CRAG (rewrite, then Tavily on kapruka.com) → returns chunks or web results with source URLs. Saving to CAG happens after Reflect passes. Tavily calls are limited by `tavily.max_calls_per_day` in `settings.yaml`; if the limit is reached, answer from the FAQ chunks and say the information may be incomplete.

**Direct agent.** Handles greetings, small talk and questions answered from memory alone (e.g. "what did I send my mother last time?").

**Synthesiser.** Combines the specialist outputs and recalled memory into one draft answer. When the user shares information about a recipient, it confirms it in one short line (e.g. "Noted, no nuts for your wife.").

**Done when:** notebook `04` shows correct routing for at least 15 different example messages (including `faq` and multi-intent ones), a catalog CRAG retry, an FAQ answer from the cache, from FAQ RAG and from Tavily, and that a product question never reaches Tavily.

### Phase 4 — Reflection loop (15 marks)

`agents/reflection.py` follows the course's Reflection pattern (Draft → Reflect → Revise). **Reflect** includes the safety check, so there is no separate guardrail step.

1. **Draft** – the Synthesiser's output is the first draft.
2. **Reflect** – one step with two checks, run on every draft:
   - **LLM critic (the core, as in the course).** A critic LLM receives the user's message, the draft, the recipient profile (allergies, dietary needs, likes, dislikes, budget) and the details of each recommended product (description, tags, price, delivery result). It returns JSON:
     `{"pass": bool, "violations": [{"product_id", "type": "allergy|dietary|budget|preference|delivery|grounding", "detail"}], "preference_score": 0-1, "suggestions": [...]}`.
     The critic prompt checks **gift safety and fit**, with allergies as the top priority: allergens or unclear ingredients for an allergic recipient, dietary needs, age-restricted items (alcohol, adult products) unless the user asked for them, toys outside the child's age range, wrong size or gender for clothing, occasion mismatch (e.g. bright celebration flowers for a sympathy message), and perishable items that cannot arrive in time.
   - **Code safety check (`agents/safety_check.py`, beyond the brief).** Compares each recommended product's attributes with `state.constraints` and the recipient profile, using the roles in `config/profile_mapping.yaml`: allergens and dietary tags (`unknown` allergen + recipient has allergies = fail; a **severe** allergy also fails on `may_contain_allergens`), household allergies for shared food (cakes, hampers, food), `ingredient_flags` vs `avoid_ingredients`, `toxic_to_pets` vs the recipient's pets, `fragrant` / flowers vs pollen sensitivity, diabetic → food must be `sugar_free`, intolerances (warning, not fail), `age_restricted` (fail unless `allow_age_restricted`), toy `age_range` vs the child's age, `exclude_families`, budget, stock and delivery feasibility (perishable + district + date). No LLM. It can be switched off in `settings.yaml`.
   - Reflect **passes only if both checks pass.** The violations from both are merged into one critique.
3. **Revise** – a revise LLM fixes the draft using the merged critique. If a product must be removed, the orchestrator may run the catalog search again with stronger constraints and give the new results to the revise step. Then Reflect runs again.
4. Loop at most `max_iterations` times (default 3). If it still fails, return a safe answer that explains the problem honestly and asks the user.
5. **When Reflect passes**, the answer goes straight to the user, and Save Memory and Distill run.

In the report, explain that the LLM critic is the course's Reflection pattern, and the code safety check was added inside Reflect because one missed allergy is a serious failure. Record in LangFuse which check found each violation, so you can show how many problems the LLM critic missed.

Record every iteration in LangFuse and in the UI events (draft summary, violations found and by which check, what changed).

**Done when:** tests show that a nut-containing product for a nut-allergic recipient is always caught by Reflect (by the critic or the safety check) and replaced before the answer is sent.

### Phase 5 — Evaluation and metrics (10 marks, with the report)

- `eval/scenarios.json`: at least 25 scenarios, each with the user message, user_id, expected intents, forbidden allergens and expected district feasibility. Cover many product families, not only food: e.g. a smart watch for a father, a saree for a mother (size and colour), a soft toy for a 3-year-old, anniversary flowers, a perfume for a colleague, a voucher, and a whisky request (age-restricted). Include hard cases: allergies, a severe allergy with a "may contain" product, a household allergy on a family cake, flowers for a cat owner (lilies), a diabetic parent, a stale clothing size, a recipient found only by an alias ("amma"), a Kapruka category named by the user ("Hilton cakes"), "same as last year", tight dates to far districts (e.g. Jaffna tomorrow with a cake), low budget, out-of-stock items, preference updates, multi-intent messages, **FAQ questions** (including the same question asked 3 times in different words, to measure CAG), FAQ questions the crawled pages cannot answer (to trigger Tavily), and time-sensitive FAQ questions.
- `eval/run_eval.py` computes and saves to `reports/metrics.json`, with charts in `reports/figures/`:
  - **Crawl success:** pages succeeded / attempted, and field completeness %.
  - **Preference alignment:** % of final answers with zero violations; average preference score; violations caught by the LLM critic vs caught only by the code safety check (both inside Reflect).
  - **Router accuracy:** exact and partial intent match.
  - **Latency:** p50 / p95 per stage and end-to-end, taken from LangFuse traces (or local timings if LangFuse is off); CAG hit rate and the time and cost saved by hits.
  - **CRAG:** how often catalog CRAG and FAQ CRAG were triggered, and whether the retry improved the result; number of Tavily calls.
  - **Cost:** tokens and estimated cost per query, from LangFuse generations.
- Tag evaluation runs in LangFuse (e.g. tag `eval`) so they can be filtered from normal use. Add screenshots of LangFuse traces to `reports/figures/` for the report.
- Compare a **naive baseline** (LLM + last 5 messages, no memory or tools) with the full agent on the same scenarios. This comparison is the strongest evidence for the report.
- **Retrieval ablation:** build a small labelled set (20–30 queries, including visual ones like "red roses bouquet" or "cartoon birthday cake") with the correct products, and compare text-only vs text + image vs text + image + BM25 using Recall@5 and MRR. This shows whether the image vectors really help.

### Phase 6 — Concierge UI (bonus +10)

**Backend (`api/main.py`, FastAPI):**

- `POST /chat` – takes `{user_id, session_id, message}` and streams Server-Sent Events: one event per orchestrator step (`recall`, `route`, `catalog`, `crag_retry`, `faq`, `cache_hit`, `web_search`, `logistics`, `synthesise`, `reflect`, `revise`, `memory_saved`), then a final `answer` event with the text and product cards.
- `GET /profiles/{user_id}` – the user's recipient profiles (for the sidebar).
- `GET /users` – demo users. `GET /health`.
- CORS set for the Vite dev server. The API only calls the orchestrator; no agent logic lives here.

**Frontend (`frontend/`, React + TypeScript + Vite + Tailwind):**

- A chat window with product cards (name, price in LKR, image from the original `image_url`, availability, link to kapruka.com) and a delivery feasibility badge per product.
- Optional: an image upload button ("find something like this") that sends the photo to `POST /chat` for CLIP image search.
- A user selector (demo users) and a sidebar showing that user's recipient profiles, updating live when Distill saves a new fact.
- A **"Thinking…"** panel that shows each step as it streams in: route decision, tools called, reflection iterations and violations fixed.
- For FAQ answers, show the source links and small badges for "From cache" or "Live from kapruka.com" (Tavily).
- A **"Memory found"** badge whenever a profile fact or past gift is used, showing which fact, and a small **"Memory saved"** note when Distill stores something new.
- A `useChatStream` hook for the SSE stream, with loading and error states.
- Clean, friendly, mobile-friendly design suited to Kapruka customers.
- Add `make api` (uvicorn) and `make ui` (Vite dev server) to the Makefile, and document both in the README.

### Phase 7 — Report support

The user writes the final report. Help by creating `reports/proposal_draft.md` with this outline, filled with real numbers from `metrics.json`. The report is framed as a **pre-development proposal to Kapruka management asking for approval**, 10–15 pages:

1. Executive summary
2. Business problem (lost loyalty, memory gaps, allergy risk)
3. Proposed solution and user journey
4. System architecture (diagrams)
5. Data pipeline (crawler, enrichment, Qdrant)
6. Memory design (ST, LT-RAG, Semantic)
7. Agent design (router, specialists, reflection)
8. Evaluation results (naive vs full agent, metrics, charts)
9. Risks and mitigations (data freshness, allergen tag errors, privacy of profiles, cost)
10. Roadmap, cost estimate and next steps
11. Appendix (assumptions, delivery rules sources, sample conversations)

---

## 8. Coding standards

- Type hints everywhere. Pydantic models for every LLM JSON output and every data schema.
- One responsibility per module and function. Agents are small classes with a single public method (e.g. `run(state) -> state_update`).
- All prompts live in `llm/prompts.py`, each with a name and version.
- All thresholds and sizes (top_k, max_iterations, cache threshold, token budgets, `recall_top_k`, `recall_min_score`, `recall_load_all_threshold`, `distill_dup_threshold`, `profile.stale_after_days`, `profile.min_attribute_coverage`, the `crag.*`, `cag.*`, `router.min_confidence` and `tavily.max_calls_per_day` values) live in `config/settings.yaml`, not in code.
- Graceful errors: if a tool fails, the agent continues with a clear fallback message instead of crashing. LangFuse tracing must never break the app.
- Structured logging with `loguru`. No print debugging left in the final code. Delete one-off debug scripts.
- Tests for: image-read JSON validation and caching (the same image is never read twice), routing of product vs FAQ questions, catalog CRAG never relaxing allergies and never calling Tavily, CAG expiry and the "never cache personal answers" rule, taxonomy mapping (e.g. "Cakes > Hilton Cakes" gives vendor Hilton, "Flowers > Birthday Flowers" gives occasion birthday), family attribute extraction from specs, age-restricted items never recommended unless asked, tag rules (e.g. "eggless cake" is not tagged `eggs`, a cake with no allergen words becomes `unknown`), parsers, image download and resize (placeholders skipped), hybrid Recall (allergies are loaded even when the message does not mention them), Distill extraction (one-time requests are ignored) and add/overwrite/skip decisions (including the negation case: "she doesn't like roses any more" must be extracted as a dislike and must remove "roses" from likes), the embedding cache rebuild, turn constraint building, the delivery tool, router JSON validation, the reflection critic JSON parsing and the Reflect safety check. Include a test where an allergy is stated in the same message as the search, and check that the search results already exclude it. Also test: `profile_mapping.yaml` loads and every profile field has a role; Recall finds a recipient by alias; Distill never stores an inferred safety fact; severity only goes up automatically; a severe allergy fails on `may_contain_allergens`; a household allergy fails a shared cake; lilies fail for a cat owner; CRAG's similar-category step uses siblings from `taxonomy_raw.json` and never relaxes a safety constraint; `category_prefixes` filters work at every level. Embedding: `kind="query"` adds the configured prefix and is cached separately from `passage`. Distill gives every taste fact a `topic` and never stores a bare ambiguous value. Topic-first Recall loads "dark chocolate" (topic `chocolates_sweets`, related to `cakes_bakery`) for "find a birthday cake for my wife" even when its cosine score is below `recall_min_score`.
- Notebooks must run top to bottom and show clear outputs. They are part of the submission.

---

## 9. How to work with the user

- The user is an AI/ML engineer who knows the course material (RAG, CAG, CRAG, the four agent patterns and memory tiers). Explain decisions briefly in simple English.
- **The user has a small budget.** Prefer free or local options where quality is similar (FastEmbed embeddings, keyword rules, caching). Before any step that makes many paid API calls (enrichment, evaluation runs, re-indexing with a paid embedding model, many Tavily searches), estimate the cost on a small sample and ask first.
- Ask before: adding a new dependency, changing the architecture, or doing anything that could look like using a forbidden framework.
- After each phase, give a short summary: what was built, how to run it, what is still open.
- Keep the README updated with setup steps, how to run each part, and the list of assumptions.
