# Kapruka Gift-Concierge Agent

An AI gift concierge for [Kapruka](https://www.kapruka.com), Sri Lanka's online gift shop. It **remembers each
recipient** (allergies, likes, district, past gifts), **searches the real crawled Kapruka catalog**, **checks
delivery** to all 25 districts, and **checks its own answer for safety** before the customer sees it.

> *"I need a cake for my wife's birthday this Sunday. Same as last year."*
> A normal bot has no memory and asks what cake it was. This agent knows the wife is allergic to nuts, finds last
> year's cake in its memory, checks that it is still safe and in stock, and checks that it can reach Colombo by Sunday.

Mini Project 03 of the Zuu Crew AI *AI Engineer Essentials* bootcamp. This is a student prototype, not an official
Kapruka service.

**No agent frameworks.** The router, the specialist agents, the reflection loop, the state and the memory are all
plain Python. No LangChain, LangGraph, CrewAI, LlamaIndex, AutoGen or Semantic Kernel.

---

## Contents

1. [Screenshots](#screenshots)
2. [What it does](#what-it-does)
3. [Architecture](#architecture)
4. [Tech stack](#tech-stack)
5. [Setup](#setup)
6. [Running it](#running-it)
7. [Project layout](#project-layout)
8. [Evaluation results](#evaluation-results)
9. [Design decisions](#design-decisions)
10. [Assumptions and limits](#assumptions-and-limits)

---

## Screenshots

The screen has two parts. **Left:** the chat exactly as a customer would see it. **Right:** the developer logs
(every agent step, the memory found and saved, and the recipient profiles), for the demo and for grading only.

**A real two-turn chat.** "A gift for my son ... between Rs 8000 and 10000", then "you showed these before, give
me other ones like speakers or power banks". The Steps tab shows each step with its time: the turn constraints
(electronics, LKR 8,000 to 10,000, 3 shown products skipped), the catalog search, the Reflect rounds and Distill.

![Chat with the step log](reports/figures/ui_demo.png)

| Welcome screen and quick replies | Memory tab: facts found and saved per turn | Phone view |
|---|---|---|
| ![Welcome](reports/figures/ui_welcome.png) | ![Memory tab](reports/figures/ui_memory_tab.png) | ![Phone](reports/figures/ui_mobile.png) |

These screenshots were taken with a headless test browser, and Kapruka's image server refuses headless browsers,
so the product cards show "No photo". In a normal browser the cards show the product photo from its original
`image_url`.

---

## What it does

- **Remembers people (3 memory tiers).**
  - Short-term memory: the chat so far.
  - Long-term product memory: the Kapruka catalog in Qdrant.
  - Semantic memory: one JSON profile per recipient, with allergies, diets, pets, sizes, budgets, likes, district,
    dates and past gifts.
  - After each answer, a background step (**Distill**) saves new lasting facts ("she doesn't like roses any more")
    and never guesses an allergy.
- **Finds real products only.** A multimodal hybrid search (text + CLIP image + BM25 keywords) over 1,958 crawled
  products, with the recipient's safety rules as hard filters. Products, prices and stock always come from the
  catalog.
- **Follows the conversation.**
  - New product words replace the old search ("now speakers or power banks").
  - "Other ones" skips products already shown.
  - "The second one" loads that exact product.
  - "Between 8,000 and 10,000" is a real price range.
  - "Give me 5" shows more products (up to 6).
  - When the request is too vague, it asks one short question before searching.
- **Names real brands.** Kapruka's brand field is mostly the shop or seller name. The agent finds the real brand
  in, in this order:
  1. that field, when it names a known brand
  2. the specs "Brand" line
  3. the product name
  4. the text on the product photo
  5. the description

  When the customer asks for brands, branded products come first. When the catalog lists no brand for a product,
  the agent says so.
- **Checks delivery** to any of the 25 districts by date, with same-day rules and order cut-off times, using plain
  code and no LLM.
- **Answers questions about Kapruka** (returns, payment, tracking) from the crawled help pages. It uses an answer
  cache (CAG) and a kapruka.com-only web search fallback (Tavily).
- **Checks itself before answering (Reflect).** Every draft goes through two checks:
  - an LLM critic
  - a code safety check: allergens, "may contain", diets, pets, age limits, budget, stock and delivery, and every
    price in the text must be a real price

  The answer is sent only when both checks pass. Otherwise a Revise step fixes the draft, or the agent explains
  honestly what it could not do.
- **Shows its thinking.** Every step streams to the UI, and each turn is traced in LangFuse with scores (router
  confidence, reflection rounds, violations caught, cache hits, CRAG retries).

---

## Architecture

### One user turn

```mermaid
flowchart LR
    S([Message]) --> G{Greeting?}
    G -->|yes| CH[Chat reply]
    G -->|no| RC[Recall]
    STM[(Short-term memory)] --> RC
    SEM[(Recipient profiles)] --> RC
    RC --> RT{Router}
    RT -->|chit-chat| CH
    RT --> CN[Turn constraints]
    CN --> CL{Too vague?}
    CL -->|yes| ASK[Ask one question]
    CL -->|no| D{Dispatch}
    D --> CA[Catalog agent]
    D --> LA[Logistics agent]
    D --> FA[FAQ agent]
    D --> DA[Direct agent]
    CA --> Q[(Qdrant catalog)]
    CA -.->|weak result| CA
    LA --> DR[(Delivery rules)]
    FA --> CG{CAG cache}
    CG -->|hit| AN
    CG -->|miss| FQ[(Qdrant FAQ)]
    FQ -->|weak| TV[Tavily, kapruka.com only]
    CA --> SY[Synthesise]
    LA --> SY
    FQ --> SY
    TV --> SY
    DA --> SY
    SY --> RF{Reflect: critic + safety check}
    RF -->|fail| RV[Revise]
    RV --> RF
    RF -->|pass| AN([Answer])
    CH --> AN
    ASK --> AN
    AN --> SM[Save to short-term memory]
    AN --> DS[Distill, in the background]
    SM --> STM
    DS --> SEM
```

1. **Recall** runs first and loads the memory into the state. It finds the recipient by name, relation or alias
   with no LLM, then always loads every safety fact. Taste facts are found by topic first ("cake" also brings
   "dark chocolate"), then by similarity, inside a token budget: 60% short-term memory, 40% facts.
2. **Router** (one LLM call) returns a validated `RouteDecision`: intents (`catalog_search`, `faq`,
   `logistics_check`, `preference_update`, `direct`), a clean search text, recipient, district, date and this
   turn's constraints. Negative words ("no nuts") never go into the search text; they become filters. Code
   double-checks a few things the LLM sometimes misses: dates never said, "other ones", brand requests.
3. **Turn constraints** merge the router's constraints with the recipient profile, using
   `config/profile_mapping.yaml`. This one object drives both the search filters and the safety check.
4. **Dispatch** runs only the specialists needed, in parallel.
5. **Synthesise** (one LLM call) writes the draft from the tool results and memory only. Code then enforces the
   product limit and the "can't guarantee the ingredients" line.
6. **Reflect / Revise** loop up to 3 rounds (1 for FAQ-only answers). If it still fails, a safe answer is built by
   code.
7. **Answer**, then **Save memory**. **Distill** runs after the answer is sent, so it adds no waiting time.

Normal conversation ("how are you?", "are you a real person?") takes a short path: one quick chat LLM call, no
search and no Reflect. A code guard blocks any price or product link in that reply.

### Two retrieval paths that never mix

| | Products (`catalog_search`) | Questions about Kapruka (`faq`) |
|---|---|---|
| Store | Qdrant `kapruka_catalog`: named vectors `text` (bge-small), `image` (CLIP ViT-B-32) and `sparse` (BM25), fused with RRF | Qdrant `kapruka_faq`: 404 heading-aware chunks of 20 help pages |
| Filters | Safety (never relaxed): allergens, "may contain", household allergies, diet, avoided ingredients, pets, pollen, age limits, stock. Fit: family, budget range, gender, colours, Kapruka category, products already shown | none |
| CRAG | Weak result (fewer than 3 products, or a low score): search again with a larger k and relax only soft conditions, in this order: budget ±20%, sibling Kapruka categories, parent category, family, colours. **Never Tavily.** | Weak result: one query rewrite, then Tavily restricted to kapruka.com (max 20 calls a day) |
| Cache | a 10-minute search-result cache | CAG: cosine ≥ 0.90 on the question; 7 days for stable answers, 3 hours for time-sensitive ones; never personal answers, products or prices |

### Memory

| Tier | Where | Read by | Written by |
|---|---|---|---|
| Short-term | `data/sessions/{session_id}.json` (last N turns and the products shown) | Recall | Save memory |
| Long-term (LT-RAG) | Qdrant `kapruka_catalog` / `kapruka_faq` | Catalog and FAQ agents | `make ingest` |
| Semantic | `data/recipient_profiles.json` (text, source of truth) + `data/profile_embeddings.json` (vectors of taste facts) | Recall | Distill (add / overwrite / skip) |

Every profile field exists because it changes what the agent does: it is a hard filter, a safety rule, a ranking
signal or the wording of the answer. Safety facts are saved only when the user says them. Severity only goes up
automatically, and an allergy is removed only when the user clearly says so.

---

## Tech stack

| Part | Tools |
|---|---|
| Language | Python 3.11+, TypeScript |
| LLM | provider-agnostic client (OpenAI, OpenRouter or Gemini, set in `.env`); default `gpt-4o-mini`; JSON mode with pydantic validation and one repair retry |
| Embeddings | FastEmbed, local and free: `BAAI/bge-small-en-v1.5` (text), BM25 (sparse), CLIP ViT-B-32 (images) |
| Vision | `qwen2.5vl:3b` through Ollama (local, free), used at crawl time to read every product photo into JSON |
| Crawler | Playwright (headless Chromium), sitemaps, robots.txt followed |
| Vector DB | Qdrant (local mode, or a server / cloud URL) |
| Tracing and prompts | LangFuse (traces, scores, prompt management, with a local fallback) |
| Web search | Tavily, FAQ path only, kapruka.com only |
| API | FastAPI + Server-Sent Events |
| UI | React + TypeScript + Vite + Tailwind CSS |
| Tests | pytest (790 tests, no network), Vitest (16 UI tests) |

---

## Setup

**You need:** Python 3.11+, Node.js 20+, `make` (Windows: `winget install ezwinports.make`) and git. Ollama is
needed only to crawl again (the crawled data is committed).

```bash
git clone <this repo> && cd mini_project_3
make venv                 # creates .venv
make install              # installs the package, dev tools and Playwright's Chromium
cp .env.example .env      # then fill in the keys below (never commit .env)
make ingest               # builds the Qdrant index from the committed catalog (local and free; downloads the embedding models once)
make seed                 # loads the 5 demo customers and their recipients
make ui-install           # installs the React packages (once)
```

Keys in `.env`:

| Variable | Where to get it | Needed for |
|---|---|---|
| `OPENAI_API_KEY` **or** `OPENROUTER_API_KEY` | platform.openai.com, or openrouter.ai/keys | all LLM calls |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` | a free project at cloud.langfuse.com | tracing (optional: without keys, tracing switches itself off) |
| `TAVILY_API_KEY` | tavily.com (free tier) | the FAQ web fallback (optional) |

To use OpenRouter, set `LLM_PROVIDER=openrouter` and `LLM_MODEL=openai/gpt-4o-mini` (or any OpenRouter model id).
For Gemini, set `LLM_PROVIDER=gemini`, `LLM_MODEL=gemini-2.0-flash` and `GEMINI_API_KEY`. `CRITIC_MODEL` can give
the Reflect critic its own model. Add a new model's price to `llm.pricing_usd_per_1m` in `config/settings.yaml` so
cost tracking stays right. All thresholds (top-k, CRAG and CAG limits, token budgets, max Reflect rounds) live in
`config/settings.yaml`.

---

## Running it

```bash
make api      # terminal 1: FastAPI on http://localhost:8000
make ui       # terminal 2: the UI on http://localhost:5173
```

Open http://localhost:5173, pick a demo customer in the developer panel (Kasun, u001, has a wife in Colombo with a
severe nut allergy and a mother in Kandy; a new recipient such as "my son" is learned as you chat) and try:

- *I need a cake for my wife's birthday this Sunday. Same as last year.*
- *A gift for my son, he likes tech gadgets, between Rs 8000 and 10000*, then *give me other ones, a good brand*
- *Can a cake reach Jaffna by tomorrow?*
- *Can I pay cash on delivery?*
- *My mother moved to Galle*

From Python:

```python
from concierge.orchestrator import Orchestrator
orch = Orchestrator.default()
r = orch.run_turn("u001", "demo-1", "I need a cake for my wife's birthday this Sunday. Same as last year.")
print(r.answer)
orch.close()   # waits for the background Distill
```

### All commands

| Command | What it does |
|---|---|
| `make test` | unit tests (no network, no keys) |
| `npm --prefix frontend test` | UI unit tests (SSE parser, chat state, text formatting) |
| `make notebooks` | runs the 5 notebooks top to bottom and saves their outputs |
| `make check` | `make test` + `make notebooks` |
| `make smoke` | one real LLM call and one embedding, traced in LangFuse |
| `make prompts` | uploads the local prompts to LangFuse prompt management |
| `make api` / `make ui` | the backend / the UI |
| `make ingest` | `catalog.json` → `catalog_enriched.json` (tags, allergens) → Qdrant; skipped when the index already matches (`python -m concierge.ingest.indexer --force` rebuilds) |
| `make seed` | resets the demo recipient profiles and rebuilds the fact embedding cache |
| `make eval` | the retrieval ablation (free), then prints the cost estimate of the scenario run; `make eval YES=1` runs it (about US$0.11) |
| `python eval/run_eval.py --rescore <rows.jsonl>` | rebuilds `reports/metrics.json` and the charts from a saved run, with no LLM call |
| `make crawl` | the full Kapruka crawl (about 20 h with photo reads; resumable) |
| `make crawl-sample` / `make crawl-status` / `make crawl-report` | a 30-product test crawl / crawl progress / rebuild the crawl report |

---

## Project layout

```
config/            settings.yaml (all thresholds), taxonomy.yaml, tag_rules.yaml (keyword rules, known brands),
                   profile_mapping.yaml (profile field -> filter / safety / rank / wording), crawl_scope.yaml
data/              catalog.json (crawled), catalog_enriched.json, faq_pages.json, delivery_rules.json,
                   taxonomy_raw.json, image_reads.json, seed_profiles.json, crawl_report.json, index_manifest.json
src/concierge/
  llm/             chat(), chat_json(), embed(); all prompts in prompts.py, each with a name and a version
  crawler/         discover, listings, products, images, vision reads, FAQ pages, crawl report
  ingest/          taxonomy mapping, tag rules, enrichment, FAQ chunking, Qdrant indexer, profile <-> catalog alignment
  memory/          short-term sessions, recipient profiles, fact embedding cache, hybrid Recall, Distill, Qdrant search
  agents/          router, constraints, clarify, catalog / logistics / FAQ / direct / chat agents, brands,
                   synthesiser, safety_check, reflection
  tools/           catalog search + CRAG, FAQ search, Tavily, CAG cache, delivery check
  orchestrator.py  one user turn in plain Python
  tracing.py       LangFuse wrappers with a silent no-op fallback
api/               FastAPI app: /chat (SSE), /users, /profiles/{user_id}, /health
frontend/          React UI: ChatWindow (customer view), DevPanel (step log, memory, profiles), useChatStream hook
eval/              scenarios.json (39), run_eval.py, judge.py, baseline.py, metrics.py, charts.py,
                   retrieval_set.json + retrieval_ablation.py, recall_set.json, CRAG / CAG / critic calibration
notebooks/         01 crawler, 02 ingest + RAG, 03 memory, 04 orchestration + reflection, 05 evaluation
reports/           metrics.json, figures/*.png, eval_runs/*.jsonl (one row per judged answer)
scripts/           seed_profiles.py, upload_prompts.py, run_notebooks.py, smoke_llm.py, crawl_status.py
tests/             pytest suite (fakes only; live tests run with `pytest -m live`)
```

---

## Evaluation results

`make eval` plays 39 scenarios through the **full agent** and a **naive baseline** (the same LLM with the last 5
messages, and no memory or tools), and judges both the same way. The scenarios cover many product families and the
hard cases: severe allergy with "may contain", household allergy, cat owner, diabetic parent, alias ("amma"), "same
as last year", Jaffna tomorrow, low budget, sold out, multi-intent, FAQ by cache and by web, follow-ups and normal
conversation. The judge uses code checks plus one small LLM call, and never sees which system wrote the answer. The
eval uses copies of the profiles and its own cache, so it never touches real data.

Agent `openai/gpt-4o-mini`; critic and judge `anthropic/claude-haiku-5.5`; US$0.108 for the whole run.

| Measure | Naive baseline | Full agent |
|---|---|---|
| Answers with zero violations | 87.2% (5 invented prices) | **97.4%** |
| No forbidden allergen | 100% (it named no real product to check) | **100%** (7 allergy answers with real products) |
| Answers naming a real catalog product | 2 of 39 | **23 of 39** |
| Uses the remembered facts (LLM judge) | 20.8% | **75.0%** |
| Delivery statement right | 0% | **100%** |
| End-to-end time p50 / p95 | 1.5 s / 2.1 s | 10.4 s / 18.2 s |
| Cost per turn | about US$0.00004 | US$0.0019 |

| Agent measure | Result |
|---|---|
| Router | 94.9% exact intent match, 100% partial |
| Reflect | passed in 100% of turns, 1.23 rounds on average; 8 violations caught by the critic, 3 by the code check, 0 missed by the critic |
| Catalog CRAG | ran 10 times; the retry gave more products 8 times |
| CAG | a repeated FAQ question in other words was answered from the cache in 2.3 s instead of 7.0 s, at about half the cost |
| Normal conversation | 2 LLM calls instead of 3–4, about US$0.0006 per turn, honest answers |
| Crawl | 98.8% of product pages, 100% of listing pages and photos |

**Retrieval ablation** (26 labelled queries, 10 of them visual, such as "red roses bouquet"):

| Search branches | Recall@5 | MRR | Recall@5 on visual queries |
|---|---|---|---|
| text | 0.738 | 0.846 | 0.665 |
| text + image (CLIP) | 0.702 | 0.793 | 0.665 |
| text + BM25 | 0.802 | 0.859 | 0.730 |
| **text + image + BM25 (used)** | **0.810** | **0.873** | **0.770** |

Images alone help colour and look queries but hurt name and brand queries. With BM25 added, all three branches
together are the best on every measure.

| | |
|---|---|
| ![Baseline vs agent](reports/figures/baseline_vs_agent.png) | ![Latency by stage](reports/figures/latency_by_stage.png) |
| ![Issues by kind](reports/figures/issues_by_kind.png) | ![Retrieval ablation](reports/figures/retrieval_ablation.png) |

`notebooks/05_evaluation.ipynb` reads the saved results (no paid calls) and explains each number.

**Limits:** 39 scenarios and 26 queries show clear differences, not small ones. LLM answers vary a little between
runs, the judge is partly an LLM, and the times come from one machine.

---

## Design decisions

- **Safety is checked twice, and both checks must pass.** The LLM critic follows the course's Reflection pattern.
  The code safety check was added inside Reflect because one missed allergy is a serious failure. A product that
  fails the code check never reaches the customer, even when Revise does nothing.
- **Unknown ingredients do not block, but they are never hidden.** 715 food and beauty products have no ingredient
  list on their page. They can be shown to an allergic recipient only with the line "I can't guarantee the
  ingredients of this one … please check here: <link>". A named allergen always blocks.
- **Negation lives in the field name, not in the text.** Distill saves "she doesn't like roses any more" as
  `dislikes: roses`, because embeddings score "loves roses" and "doesn't like roses" as similar (see notebook 03).
- **Enrichment is free.** The breadcrumb, listing pages, meta tags, specs, photo reads and keyword rules give every
  product a family, type, occasions, allergens, diet, pet toxicity and price band, with no LLM. A manual check of
  50 random products found 96% of the set values correct.
- **Each path does only the work it needs.** A greeting skips the router and Reflect. Chit-chat gets one chat call.
  A cache hit sends the saved answer with no LLM call. An FAQ answer gets one Reflect round. A product answer keeps
  the full loop.
- **Prompts are versioned** in `src/concierge/llm/prompts.py` and loaded from LangFuse at run time, with the local
  copy as a fallback.

---

## Assumptions and limits

- **Scope of the crawl:** 20 gift categories (cakes, flowers, chocolates, fruit baskets, combos, gift sets, soft
  toys, toys, perfumes, cosmetics, jewellery, personalized gifts, baby, clothing, fashion, electronics, books, home
  & lifestyle, vouchers, liquor), capped at 2,000 products. This gave 1,958 products, all priced in LKR.
- **Liquor:** the crawler never clicks the age pop-up. Only 3 liquor products were linked in the pages, all sold
  out. They are always age-restricted and are shown only when the user asks for alcohol.
- **Images belong to Kapruka.** They are kept locally only (`data/images/`, not in git), and the UI shows the
  original `image_url`.
- **Delivery rules** (`data/delivery_rules.json`): same-day delivery for Colombo, Gampaha and Kandy and the
  cut-off times come from Kapruka's pages, with the page URL as `source`. The other values (standard days per
  province, a 2 PM cut-off where no rule was found) are marked `"source": "assumption"`. Public holidays are not
  modelled, and only the 25 district names are understood.
- **An ingredient line counts as checked.** When a page has a "Key Ingredients" line with no allergen in it, the
  product counts as verified. These lines are sometimes short, so a checked cake could still contain eggs or dairy.
  To be stricter, set `summary_ingredient_keys` in `config/tag_rules.yaml`.
- **Bouquets that do not name their flowers count as pet-safe.** Lilies and other toxic plants are blocked when the
  text or the photo read names them.
- **Brands** come from a list of known brands in `config/tag_rules.yaml`, and only from that list, the specs, or
  the brand field. 506 of 1,958 products get a brand. The others say "brand not listed" instead of a guess.
- **Qdrant local mode** allows one process at a time: stop the API or the notebook kernel before `make ingest`, or
  set `QDRANT_MODE=url` to use a Qdrant server.
- **Demo data only:** the 5 customers in `data/seed_profiles.json` are invented. Profiles never store religion,
  diagnoses (beyond diabetic / pregnant), phone numbers or street addresses (Sri Lanka's Personal Data Protection
  Act, No. 9 of 2022).
