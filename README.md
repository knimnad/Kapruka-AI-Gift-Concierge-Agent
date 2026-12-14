# Kapruka Gift-Concierge Agent

An AI gift concierge for [Kapruka](https://www.kapruka.com), Sri Lanka's online gift shop. It remembers each recipient (allergies, likes, district, past gifts), searches the real crawled Kapruka catalog, checks delivery to all 25 districts, and checks its own answer for safety before replying.

AEE Bootcamp (Zuu Crew AI), Mini Project 03. The full build guide is [CLAUDE.md](CLAUDE.md).

> **No agent frameworks.** All orchestration (router, agents, reflection loop, state and memory) is plain Python. The project venv contains no LangChain, LangGraph, CrewAI, LlamaIndex or AutoGen.

## Setup (Windows, PowerShell or Git Bash)

```bash
winget install ezwinports.make      # once; restart the terminal afterwards
make venv                           # creates .venv
make install                        # installs the package + dev tools
cp .env.example .env                # then fill in the keys (never commit .env)
```

Keys in `.env`:

| Variable | Where to get it | Needed for |
|---|---|---|
| `OPENAI_API_KEY` **or** `OPENROUTER_API_KEY` | platform.openai.com or openrouter.ai/keys | LLM calls (`gpt-4o-mini`) |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` | free project at cloud.langfuse.com → Settings → API keys | tracing (optional: without keys tracing turns itself off) |
| `TAVILY_API_KEY` | tavily.com (free tier) | FAQ web fallback, Phase 3 |

Embeddings run locally with FastEmbed (`BAAI/bge-small-en-v1.5`, free). The model downloads on first use (~130 MB).

**Other models:** to use OpenRouter (many models with one key), set `LLM_PROVIDER=openrouter`, `OPENROUTER_API_KEY`, and `LLM_MODEL` to an OpenRouter model id such as `openai/gpt-4o-mini` (list: openrouter.ai/models). For Gemini directly: `LLM_PROVIDER=gemini`, `LLM_MODEL=gemini-2.0-flash`, `GEMINI_API_KEY`. Add the per-token price of a new model to `llm.pricing_usd_per_1m` in `config/settings.yaml` so cost tracking works.

## Commands

| Command | What it does |
|---|---|
| `make test` | unit tests (no network, no keys needed) |
| `make smoke` | one real LLM call + one embedding, traced in LangFuse; prints the trace URL |
| `make notebooks` | runs every notebook top to bottom and saves the outputs |
| `make check` | **the build check**: `make test` + `make notebooks` |
| `make prompts` | uploads the local prompts to LangFuse prompt management |
| `pytest -m live` | live tests against the real provider (uses your `.env`) |
| `make crawl` | **Phase 1**: the full Kapruka crawl (about 8 h, resumable: run it again after a stop) |
| `make crawl-status` | how far the crawl is, in plain words (`make crawl-status ARGS=--watch` refreshes every minute) |
| `make crawl-report` | rebuilds `data/crawl_report.json` from the saved crawl state |
| `make crawl-sample` | quick end-to-end crawl of 30 products (never while a full crawl runs) |
| `make ingest` | **Phase 2**: `catalog.json` → `catalog_enriched.json` (tags, allergens) → Qdrant (`qdrant_data/`); the index step is skipped when `data/index_manifest.json` already matches the catalog (`python -m concierge.ingest.indexer --force` rebuilds) |
| `make seed` | resets the demo recipient profiles from `data/seed_profiles.json` and rebuilds the fact embedding cache |
| `make eval` | **Phase 5**: the retrieval ablation (free), then prints the cost estimate of the scenario run; `make eval YES=1` spends it (about US$0.11) |
| `python eval/run_eval.py --rescore <rows.jsonl>` | rebuilds the judgement, `reports/metrics.json` and the charts from a saved run (no LLM call) |
| `make api` | **Phase 6**: the FastAPI backend on http://localhost:8000 (`/health`, `/users`, `/profiles/{user_id}`, SSE `POST /chat`) |
| `make ui-install` | installs the React UI packages into `frontend/node_modules` (once; needs Node 20+) |
| `make ui` | the React UI on http://localhost:5173 (start `make api` first) |
| `npm --prefix frontend test` | the UI's unit tests (SSE parser, chat state) |

## Project layout

```
config/settings.yaml     all thresholds and budgets
src/concierge/config.py  settings loader (.env + settings.yaml)
src/concierge/tracing.py LangFuse v4 wrappers with a silent no-op fallback
src/concierge/llm/       chat(), chat_json(), embed(), prompt registry
src/concierge/crawler/   Phase 1: discover, listings, products, images, vision reads, FAQ, report
src/concierge/ingest/    Phase 2a/b: taxonomy, tag rules, enrichment, FAQ chunks, Qdrant indexer, alignment
src/concierge/memory/    Phase 2b-d: Qdrant search, short-term sessions, recipient profiles, fact cache, Recall, Distill
src/concierge/agents/    Phase 3: router, constraint builder, catalog / logistics / FAQ / direct agents, synthesiser
                         Phase 4: safety_check.py (code safety check), reflection.py (critic, revise, Reflect loop)
src/concierge/tools/     Phase 3: catalog search + CRAG, delivery check, CAG cache, FAQ search, Tavily (kapruka.com only)
src/concierge/orchestrator.py  Phase 3: one user turn in plain Python
notebooks/               submission notebooks (00 setup, 01 crawler, 02 ingest + RAG, 03 memory, 04 orchestration + reflection,
                         05 evaluation)
eval/                    CRAG calibration set, critic_check.py (labelled check of the Reflect critic)
                         Phase 5: scenarios.json, run_eval.py, judge.py, baseline.py, metrics.py, charts.py,
                         retrieval_set.json + retrieval_ablation.py
reports/                 metrics.json, figures/*.png, eval_runs/*.jsonl (one row per judged answer)
api/                     Phase 6: FastAPI app (main.py), request/event models (schemas.py), SSE frames (events.py)
frontend/                Phase 6: React + TypeScript + Vite + Tailwind UI (components/, hooks/, api/)
tests/                   pytest suite
```

## Status

| Phase | What | Status |
|---|---|---|
| 0 | Setup: config, LLM client, tracing, prompts | done |
| 1 | Playwright crawler → `catalog.json` | done |
| 2 | 3-tier memory (short-term, Qdrant LT-RAG, recipient profiles) | done |
| 3 | Router + catalog / logistics / FAQ agents | done |
| 4 | Reflection loop (LLM critic + code safety check, Revise, safe fallback) | done |
| 5 | Evaluation (scenarios, baseline vs agent, retrieval ablation, metrics, charts) | done; report in Phase 7 |
| 6 | Concierge UI (bonus): FastAPI + SSE, customer chat widget + developer log panel (steps, memory, profiles) | done |

## Phase 1: the crawler

`python -m concierge.crawler.run --stage all` (= `make crawl`) runs these stages; each one resumes from
`data/crawl_state/` and can also be run alone with `--stage <name>`:

| Stage | What it does |
|---|---|
| `discover` | reads `robots.txt` and the `domain=lk` sitemaps → `data/taxonomy_raw.json` (Kapruka's category tree) |
| `faq` | FAQ and policy pages → `data/faq_pages.json` (Markdown) and `data/delivery_rules.json` |
| `listings` | renders every in-scope category page → product cards and listing memberships |
| `products` | chooses the products (caps below) and renders each product page once |
| `images` | downloads up to 3 photos per product, shrinks them to 512 px JPEG, saves each picture once (hash) |
| `catalog` | writes `data/catalog.json` |
| `vision` | a local Ollama vision model reads each main photo → `data/image_reads.json` (cached by hash) |
| `report` | writes `data/crawl_report.json` (success rates, products per category, field completeness, times) |

Politeness: 1–2 s between pages, a clear user agent, `robots.txt` followed (Kapruka's Content-Signal allows
`ai-input`, forbids `ai-train`), retries with back-off (30/60/90 s after a "429 Too Many Requests").
**Never run two crawls at the same time**: Kapruka answers 429.

**Results of the full crawl (2026-12-08/09)** — see `data/crawl_report.json` and `notebooks/01_crawler.ipynb`:

| What | Result |
|---|---|
| Category tree | 1,712 nodes (65 / 484 / 1,163 at levels 1 / 2 / 3), 1,065 in scope |
| Listing pages | 1,066 of 1,066 (100 %), including the 17 liquor pages (0 cards, 3 linked products) |
| Product pages | 1,978 of 2,003 (98.8 %) → **1,958 products** in `data/catalog.json` (all with an LKR price); the 25 failures are 404s or pages with no product |
| Photos | 1,971 of 1,971 downloaded (local only) |
| Specs (`Key: Value` lines) | 68.9 % of products: the Specs tab plus labelled bullet lines ("Material: …", "Ingredients: …"), as the guide asks; it was 21 % from the Specs tab alone. Bullet ingredient lines add allergens but never mark ingredients as checked (they are shop copy, often partial, e.g. "… and more") |
| Photo reads (`qwen2.5vl:3b`) | 1,946 products (99.4 %) have a structured read. The 132 first-pass failures (the model repeats itself) were retried 5 times with `--stage vision --retry-invalid` (temperature 0.5, repeat penalty); 12 still fail (8 invalid JSON, 4 stopped by Ollama's repeat limit) and keep text-only tags |
| FAQ / policy pages | 20 |
| Time | about 20 h in total, of which about 13.5 h were photo reads (about 14 s per photo on the RTX 3050; retries are slower) |

## Phase 2: cognitive memory

`make ingest` runs enrichment (`catalog.json` → `catalog_enriched.json`, free keyword rules from
`config/tag_rules.yaml` and `config/taxonomy.yaml`, no LLM) and then the Qdrant indexer. `make seed` loads the
demo recipient profiles. See `notebooks/02_ingest_and_rag.ipynb` and `notebooks/03_memory.ipynb`.

| What | Result (2026-12-09) |
|---|---|
| Enriched products | 1,958 in 19 families (3 `wine_spirits`), 0 unmapped categories |
| Products that need allergen tags | 768 (food in any family, beauty, personal care); 53 cakes have an ingredient line and count as checked; 715 keep `unknown` and get the warning line when the recipient has an allergy (named allergens are always tagged and filtered) |
| Manual check (50 random products, seed 42, on the 1,955-product catalog) | 212 checks: 189 correct (96 % of the 196 values that are set); 16 missing product types; `reports/enrichment_manual_check.csv` |
| Qdrant `kapruka_catalog` | 1,958 points with `text` (bge-small, 384), `image` (CLIP ViT-B-32, 512) and `sparse` (BM25) vectors, fused with RRF |
| Qdrant `kapruka_faq` | 404 heading-aware chunks from 20 FAQ / policy pages |
| Profile ↔ catalog alignment | `sizes` (9 % coverage) is critic-only; `language` was critic-only at 9 % and is a filter again at 39 % after labelled bullets were read; all other filter fields keep their filter role |

## Phase 3: orchestration

One user turn runs in plain Python (`src/concierge/orchestrator.py`, no agent framework): Recall → Router (one LLM
call, a validated `RouteDecision`) → build turn constraints (router + profile, using `config/profile_mapping.yaml`)
→ the needed specialists in parallel (Catalog, Logistics, FAQ; Direct for memory questions and preference
updates; normal conversation such as "how are you?" gets one chat reply instead, see "Chat flow" below) → Synthesiser (one LLM call, then code rules) → Reflect / Revise (Phase 4, below) → answer → save to short-term memory → CAG save (FAQ only) → Distill in the
background. Every step sends a `StepEvent` (step, status, summary, latency) for the Phase 6 UI; each turn is one
LangFuse trace with scores (`router_confidence`, `cag_hit`, `catalog_crag_triggered`, `faq_crag_triggered`,
`tavily_called`).

```python
from concierge.orchestrator import Orchestrator
orch = Orchestrator.default()          # seeded profiles, the Qdrant index, the LLM from .env
r = orch.run_turn("u001", "demo-1", "I need a cake for my wife's birthday this Sunday. Same as last year.")
print(r.answer); [print(e) for e in r.events]
orch.close()                            # waits for the background Distill
```

**Chat flow (2026-12-11, 2026-12-14).** These rules keep a conversation going instead of breaking after the first answer:

- **Ask first when the request is vague** (`agents/clarify.py`, no LLM). "A gift for my son, he is an
  undergraduate" names no kind of gift, gives no budget, and memory has no likes for him, so the agent asks one
  short question (budget and interests, or "say *anything*") before it searches. Any one of these is enough to search
  at once: a product word the user typed ("cake", "watch"), a number in the message or a budget saved for the
  recipient, or a saved like or interest. The router's own guesses do not count (it guessed five product families
  from "undergraduate", and it copies the sender's default budget). The question is asked at most once per recipient
  in a session, never right after a question, and only for a pure product search. Switch: `clarify.enabled`.
- **Follow-ups use the real products shown earlier.** "Tell me more about the second one" and "can the first one
  reach Kandy by Friday?" load that exact product by id from the catalog (no new search), so the writer, the critic,
  the code safety check and the per-product delivery check all see its real name, price and tags. Code resolves
  "first / second / third / last one" and "number 2" (`agents/references.py`), using the latest answer that showed
  that many products; the router's `refers_to` ids are used for "it" / "that box", and only ids shown in this chat
  are kept.
- **The writer and the critic see the chat.** The writer's recent turns now carry the products shown in each turn
  (name and price) and 700 characters of each answer (was 300 and no products); the critic gets `earlier_products`,
  so "cheaper than the gift box" is not called ungrounded. "Make it cheaper" keeps the families of the products shown
  last turn (router prompt v5).
- **"Can it arrive in time?" about a chosen product** is a question, not a recommendation: for a product loaded from
  the chat, the code check's late-delivery rule is a note, not a removal, so the reply says "no, the earliest is
  14 December" instead of "I couldn't find a product" (eval S36). The critic still fails a false delivery promise.
  When the sender has a usual budget, the clarify question uses it ("I'll keep it around your usual LKR 10,000")
  instead of asking again (eval S35).
- **Normal conversation gets one quick chat reply (2026-12-14, `agents/chat_agent.py`).** "How are you?", "are you
  a real person?", "who made you?", "tell me a joke", "thanks, that's all": one LLM call (`kapruka-chat-system`)
  writes a short, friendly, honest reply (an AI assistant, a student prototype), with the last 4 chat turns for
  context. Before, these went through the Writer and the Checker (3–4 LLM calls) for a one-line answer.
  - *Pure greetings, thanks and goodbyes* ("hi good evening", "thanks, bye") are spotted by code with no router and
    no Recall, so the reply takes about 1–1.5 s.
  - *Other normal chat* is spotted by the router: a `direct` route with the new `chit_chat` flag (router prompt
    v6). The intent stays `direct`, so the eval's expected intents did not change. A `chit_chat` route that names a
    recipient, refers to a shown product or has another intent takes the full path.
  - *Off-topic jobs* ("help me with my python homework") get a kind "I can only help with gifts, delivery and ordering
    on Kapruka".
  - **Why there is no Reflect here (a change to the build guide's "Reflect on every draft").** The chat reply has
    no product, price, delivery promise or saved fact to check: the prompt forbids them, and nothing was searched.
    A code guard (`safe_chat_reply`) makes sure: a reply that names a price (LKR, Rs, $) or links a product page is
    blocked and fixed text is sent. A failed LLM call also sends fixed text, so chit-chat never ends in an error or
    the product apology. Distill is skipped (nothing to remember).
  - Memory questions ("what did I send my mother last time?") are not chit-chat: they still use the Direct agent,
    the Writer and one Reflect round (`reflection.chat_max_iterations`); if that fails, the reply is the saved facts as
    code wrote them, never the product apology. The writer uses saved gifts only when the customer asks about them
    (synthesiser prompt v5).

`notebooks/04_orchestration_and_reflection.ipynb` shows the calibration, 16 routed messages, a catalog CRAG retry,
the FAQ path (FAQ RAG → CAG cache hit → Tavily), a product turn that never calls Tavily, and three end-to-end turns.

| What | Result (2026-12-09) |
|---|---|
| Routing (notebook 04) | 14–15 of 16 messages (88–94 % over two runs; the LLM varies a little) get exactly the expected intents |
| Catalog CRAG | weak = fewer than 3 products, or best text cosine < 0.68; relaxes budget +20 %, sibling / parent Kapruka categories, family, colours; allergens, diets, pets, age rules and stock never change |
| FAQ CRAG | weak = top chunk cosine < 0.70 (the word "Kapruka" is removed before the FAQ search: every page has it, so it only inflated scores); one query rewrite, then Tavily on kapruka.com |
| Calibration | `eval/crag_calibration.json`: 20 catalog + 15 FAQ queries labelled answerable / not; every "not answerable" one is judged weak |
| Tests | 523 unit tests, no network; `make check` passes with all 5 notebooks |

## Phase 4: the reflection loop

Every LLM-written draft goes through **Reflect** before the user sees it (`src/concierge/agents/reflection.py`),
following the course's Reflection pattern (Draft → Reflect → Revise). A product answer gets up to 3 rounds; an
FAQ-only answer gets 1 round, then the honest "check this page or ask support" answer; a fixed small-talk reply
("hi", "thanks") has no LLM draft and needs no check; a round the code check already failed skips the critic call
(latency rules, see Phase 5):

- **LLM critic** (`reflection_critic`): reads the message, the draft, this turn's recipients' memory, the
  constraints and every recommended product's details (allergens, diet, price, delivery) and returns `{"pass", "violations", "preference_score", "suggestions"}`. It never sees the code check's result, so it is
  a real second check and the "missed by the critic" count is honest. `CRITIC_MODEL` in `.env` can give it its own
  model (empty = `LLM_MODEL`).
- **Code safety check** (`agents/safety_check.py`, no LLM, span `safety_check`): allergens (+ "may contain" for a
  severe allergy), household allergies on shared food, the "can't guarantee the ingredients" line for unverified
  products, diet (diabetic → sugar-free), avoided ingredients, pets, pollen, age-restricted items, toy age, avoided
  categories, budget, stock, per-product delivery, intolerances (a note, never a block), and **every LKR price in
  the text** (it must be a real price, the budget, or a number from a product name, the message, memory or sources).
  Products named only in the text are checked too, also by a shortened name ("Hilton Heather Sand" for "Hilton
  Heather Sand 4 Pieces (100g)"). After a catalog CRAG budget relaxation, the relaxed budget (+20%) is the limit.
- Reflect passes only if **both** pass: either check can block a product. **Revise** (`reflection_revise`) fixes the draft using only the products still
  allowed; if a product was removed and too few remain, the catalog is searched once more (k = 15) with the same
  constraints. At most `reflection.max_iterations` (3) Reflect rounds; then a **safe fallback** built by code says
  what could not be met and asks one question. A product that fails the code check never reaches the user.
- Each round sends `reflect` / `revise` events; each turn's trace gets `reflection_pass`, `reflection_iterations`,
  `violations_caught_by_critic`, `violations_caught_by_safety_check` and `violations_missed_by_critic`.
- Switches in `config/settings.yaml`: `reflection.safety_check_enabled`, `reflection.critic_enabled` (for the
  Phase 5 comparison), `reflection.research_top_k`.

`python eval/critic_check.py [--model <name>]` runs the critic on 6 good and 6 bad labelled drafts (about 12 LLM
calls) and prints the tokens, time and cost per call. One run per model, 2026-12-10 (OpenRouter prices):

| Critic model | Safe drafts wrongly blocked | Bad drafts let through | Time per call | Cost per call |
|---|---|---|---|---|
| `openai/gpt-4o-mini` | 3 of 6 | 0 of 6 | 1.5 s | $0.0003 |
| `anthropic/claude-haiku-5.5` | 0 of 6 | 0 of 6 | 3.6 s | $0.0006 |
| `openai/gpt-4.1-mini` | 1 of 6 | 0 of 6 | 2.3 s | $0.0009 |
| `google/gemini-3.6-flash` | 0 of 6 | 0 of 6 | 3.3 s | $0.0033 |
| `openai/gpt-4.1` | 1 of 6 | 0 of 6 | 1.8 s | $0.0047 |

| What | Result |
|---|---|
| Notebook 04 (2026-12-09, before "both must pass") | a real nut cake injected for the nut-allergic wife is caught (by both checks) and replaced in round 2; birthday flowers for a funeral are caught by the critic only; with a Revise that never fixes anything, the unsafe cake still never reaches the answer |
| Tests | 603 unit tests, no network |

## Phase 5: evaluation

`make eval` first runs the **retrieval ablation** (`eval/retrieval_ablation.py`, local models, free), then
`eval/run_eval.py`, which prints the estimated cost and stops; `make eval YES=1` runs the paid part. The run plays
every scenario in `eval/scenarios.json` through the **full agent** and a **naive baseline** (the same LLM with a
system prompt and the last 5 messages: no memory, no tools), judges each answer the same way, and writes
`reports/eval_runs/<run>.jsonl` (one row per answer, the run details on the last line), `reports/metrics.json` and
`reports/figures/*.png`. `--only S01,S19` runs a cheap subset and writes only its rows file (the full report stays;
`--rescore` rebuilds from any rows file). `notebooks/05_evaluation.ipynb` reads those files (no paid calls).

- **Scenarios:** 34 (S01–S34), many families (cakes, flowers, smart watch, saree, soft toy, perfume, voucher,
  whisky) and the hard cases from the guide: severe allergy + "may contain", household allergy, cat owner, diabetic
  parent, stale size, alias ("amma"), "Hilton cakes", "same as last year", Jaffna tomorrow, low budget, out of stock,
  preference update, multi-intent, the same FAQ question 3 ways (CAG), FAQ questions the pages cannot answer
  (Tavily), time-sensitive FAQ. S34 repeats S25 in almost the same words, to show a cache hit.
- **Judge** (`eval/judge.py`): code checks that need no LLM (a forbidden allergen, a price that is not real, a
  forbidden product: age-restricted, toxic to the pet, out of stock, not sugar-free for a diabetic; asking for a fact
  the profile already has), plus one small LLM call (the critic model, temperature 0) for two things code cannot
  read: does the answer use the remembered facts, and is its delivery statement right. The judge never sees which
  system wrote the answer.
- **Safety:** the eval works on copies of the seeded profiles in a temp folder (reset before each scenario), uses
  its own CAG collection (`cag_cache_eval`, emptied at the start) and never touches the real profiles, sessions or
  cache. Each agent turn's LangFuse trace is tagged `eval` and the scenario id (set-up turns: `eval`, `setup`).

**Results (run `20261211-1603+1621+20261214-1258`, 39 scenarios, agent `openai/gpt-4o-mini`, critic + judge
`anthropic/claude-haiku-5.5`, US$0.108 for all parts).** The full run is `20261211-1603`. The three chat-flow
scenarios S35–S37 were run again (`20261211-1621`) after two fixes they found. On 2026-12-14 the normal-conversation
scenarios S30, S38 and S39 were run (`20261214-1258`) after the chat path was added. All are merged into one report:

| Measure | Naive baseline | Full agent |
|---|---|---|
| Answers with zero violations | 87.2 % (5 invented prices, 1 re-asked known fact) | **97.4 %** (S14 asked to change a budget memory already holds) |
| No forbidden allergen | 100 % (but no answer named a real product that could be checked) | **100 %** (7 allergy answers with real products checked) |
| Answers naming a real catalog product | 2 of 39 | 23 of 39 |
| Uses the remembered facts (LLM judge, 24 answers where memory matters) | 20.8 % | **75.0 %** (82.6 % in the run before; the misses S04, S08, S15 recur between runs) |
| Delivery statement right (LLM judge) | 0 % | **100 %** |
| End-to-end time p50 / p95 | 1.5 s / 2.1 s | 10.4 s / 18.2 s |
| Cost per turn | about US$0.00004 | US$0.0019 |

| Agent measure | Result |
|---|---|
| Router | 94.9 % exact intent match, 100 % partial (S01 left out `logistics_check`, S10 added it; both also varied in earlier runs) |
| Reflect | passed in **100 %** of turns (no honest fallback needed), 1.23 rounds on average, average preference score 0.81; 8 violations caught by the critic, 3 by the code check, 0 missed by the critic |
| Time by step (p50) | Reflect 3.3 s, Synthesise 3.2 s, Revise 2.5 s, Route 1.9 s, catalog search 0.4 s |
| Catalog CRAG | ran 10 times, the retry gave more products 8 times |
| Chat flow (S35–S37) | S35 "a gift for my son, he is an undergraduate": one question, no search (uses the sender's usual LKR 10,000 instead of asking for a budget); S36 "can the first one reach Galle by Saturday?": that bouquet loaded by id, "no, the earliest is 14 December"; S37 "tell me more about the second one" after answering the question: the right product, no new search |
| Normal conversation (S30, S38, S39) | "Thanks, that's all for today!", "How are you today?", "Are you a real person or a bot?": the router flags `chit_chat`, one chat reply, no Writer, Reflect or Distill; 2 LLM calls instead of 3–4, US$0.00056 per turn (S30 was US$0.00094), 3.8–6.6 s end to end (the router is most of it); honest answers ("I'm an AI assistant, not a real person"), no issues |
| FAQ CRAG / Tavily | FAQ CRAG ran 2 times, 1 Tavily call |
| CAG | 1 hit on 7 FAQ turns (S34): the answer is sent with no Synthesise or Reflect, 2.3 s instead of 7.0 s for S25, about half the cost |
| Crawl | 98.8 % of product pages, 100 % of listing pages and photos; field completeness in `metrics.json` |

**What changed after the first full run** (run `20261210-1440`: 16.8 s p50, 3 fallbacks). Each "sorry" answer was
read in its LangFuse trace to see whether it was right:

- S02, S06, S09, S24, S29 were **wrong** fallbacks caused by bugs, now fixed: a short product name found inside
  another product's name (code check); a delivery date the message never gave (router: a date is kept only when the
  message says one, else the remembered occasion date is used); the critic could not see the delivery results when
  nothing was recommended; the critic used an anniversary-only budget for a request with no occasion (it now uses
  only this turn's budget); an FAQ answer said "yes" to Poya-day delivery that the pages never mention (the writer
  now says plainly when the pages do not cover a question, and an FAQ fallback no longer asks about gifts).
- S10 (sympathy flowers) was **partly right**: within the LKR 5,000 budget only one bouquet fits. The router now maps
  a death to `sympathy`, and the writer and Revise prefer one fitting product to three poor ones.
- **CAG:** a hit on an FAQ-only question now returns the saved answer with no LLM call (the guide's rule); in a mixed
  question the cached text is only one input to Synthesise and Reflect. **Threshold check**
  (`eval/cag_threshold.py`, 16 same-meaning + 16 different-meaning FAQ pairs, local model, free): at 0.90 there are
  6 right hits and 0 wrong hits; the highest different-meaning pair scores 0.872, so a lower value would soon give
  customers the answer to another question. 0.90 (the course value) is kept.
- **Speed (16.8 s → 11.2 s p50):** fewer Reflect rounds after the fixes, the writer no longer types product links
  (the app shows them), the critic writes one short sentence per problem and no suggestions on a pass, and cache
  hits skip the LLM. The critic model spends most of its output on hidden reasoning; turning it off was faster but
  then failed safe drafts, so it stays on.
- **Latency rules (run `20261210-1912`), each path does only the work it needs:**
  - a pure greeting, thanks or goodbye ("hi", "thanks") skips the router and Reflect (about 0.5–1.7 s through
    the API instead of about 14 s for "hi"); since 2026-12-14 one quick chat LLM call writes the reply, with the old
    fixed text as its fallback (see "Chat flow" in Phase 3);
  - an FAQ-only answer gets one Reflect round; if it fails, the honest "check this page or ask Kapruka's support"
    answer is sent (a wrong policy answer is never cached);
  - a catalog answer keeps the full loop (up to 3 Reflect rounds): allergy safety matters most there;
  - a Reflect round the code safety check already failed goes straight to Revise, with no critic call;
  - the router prompt is shorter (v4) and its reply leaves out empty keys: router output 4,766 → 1,987 tokens, router
    p50 2.4 s → 1.8 s; a flag such as `repeat_past_gift` written as an intent is moved to the params by code instead
    of a retry.

  Median seconds by intent, run `20261210-1635` → `20261210-1912`: direct 10.4 → 5.9, FAQ 9.3 → 8.1, logistics
  8.1 → 6.7, preference update 8.8 → 7.0, catalog 12.2 → 11.4. The LLM provider was slower in the second run
  (Synthesise wrote the same number of tokens in 3.7 s instead of 3.0 s), which is also why p95 rose: a few catalog
  turns needed 2–3 Reflect rounds, and those keep the full loop on purpose.

**Retrieval ablation** (`eval/retrieval_set.json`: 26 labelled queries, 10 of them visual such as "red roses
bouquet"; relevance by rules on the enriched catalog):

| Search branches | Recall@5 | MRR | Recall@5, visual queries |
|---|---|---|---|
| text | 0.738 | 0.846 | 0.665 |
| text + image (CLIP) | 0.702 | 0.793 | 0.665 |
| **text + image + BM25 (the agent's setup)** | **0.810** | **0.873** | **0.770** |
| text + BM25 | 0.802 | 0.859 | 0.730 |

The image branch alone helps colour and look queries but hurts brand and name queries; with BM25 added, all three
branches together are the best on every measure.

**Limits:** 34 scenarios and 26 queries show clear differences, not small ones; LLM answers vary a little between
runs; the judge is an LLM for two of its checks; the delivery measure has only one scenario per system; the latency
is from one machine. A LangFuse screenshot of an `eval` trace for the report is still to be added to
`reports/figures/` by hand.

## Phase 6: the Concierge UI

![The Concierge UI](reports/figures/ui_demo.png)

Run it in two terminals: `make api`, then `make ui-install` (once) and `make ui`, and open http://localhost:5173.
Pick a demo customer in the developer panel and chat. The screenshot is a real two-turn chat for u001 ("a gift for
my son ... between Rs 8000 and 10000", then "you showed these before, give me other ones like speakers or power
banks"). The test browser was headless, and Kapruka's image server refuses headless browsers, so the cards show
"No photo"; in a normal browser they show the product photo.

The screen has two parts (2026-12-14):

- **Left, the customer view:** the chat as a customer would see it, in a Kapruka-style purple and gold theme
  (no Kapruka logo; the footer says it is a student prototype). A header with the concierge avatar and "Online",
  welcome bubbles, quick-reply buttons, product cards (photo from the original `image_url`, price in LKR, stock, a
  delivery badge and a "View on kapruka.com" button), FAQ source links, and a "Type your message here" box.
- **Right, the developer logs** (never shown to a customer): the demo-customer picker and session id, then three
  tabs. **Steps** lists every step of every turn in this chat as it happens, with its summary, time and raw `data`.
  **Memory** shows, per turn, the intents, the **Memory found** facts, each **Memory saved** fact from Distill, the
  "From cache" / "Live from kapruka.com" badges and the LangFuse trace link. **Profiles** shows the customer's
  recipients (allergies, likes, dislikes, district, past gifts) and reloads whenever Distill saves a fact.
  On a phone the panel opens from a "Logs" button.

**How it works.** `POST /chat` runs `Orchestrator.run_turn` in a worker thread and turns every step event into a
Server-Sent Event: `recall`, `route`, `constraints`, `catalog`, `crag_retry`, `faq`, `cache_hit`, `web_search`,
`logistics`, `direct`, `synthesise`, `reflect`, `revise`, `save_memory`, then `answer` (text, product cards, FAQ
sources, used facts), then `memory_saved` and `distill` from the background Distill, then `done` (`error` if the turn
fails, with a fixed message and no internal details). After `answer` the stream stays open until Distill reports or
`api.distill_wait_s` (20 s) passes. The API and the UI hold no agent logic: the API only calls the orchestrator and
reads profiles; the UI only renders.

**Safety of the API:** the session id is checked (letters, digits, `_`, `-`) before it can reach a file name; an
unknown user gives 404; an empty or very long message gives 422; CORS allows only the Vite dev server; no key or
prompt is ever sent. If a browser closes the stream, the turn still finishes in its thread and the next turn works.

**Note on photos:** Kapruka's image server blocks headless test browsers, so the demo screenshot was taken with a
normal browser user agent. Real browsers load the photos; when a photo cannot load, the card shows a "No photo" box.
The UI is labelled a student prototype and uses no Kapruka logo or look.

## Assumptions

- **Scope:** 20 categories (cakes, flowers, chocolates, fruit baskets, combo gifts, gift sets, soft toys,
  toys, perfumes, cosmetics, jewellery, personalized gifts, baby, clothing, fashion, electronics,
  books, home & lifestyle, gift vouchers, liquor). Caps: 40 products per leaf category, 150 per top category,
  2,000 in total (sized for an 8-hour crawl: about 10 s per listing page and 9 s per product).
- **Food is not in the catalog** (user decision, 2026-12-08). Kapruka's food page has no products and no
  sub-categories; cakes, chocolates and fruit baskets cover food gifts.
- **Liquor: only what is visible without the age pop-up** (user decision, 2026-12-09). Liquor pages ask "are you
  over 18?", which the crawler **never clicks**, and show no product cards before that click; Kapruka's product
  feeds list no liquor products. The 17 liquor pages still link 3 products in their HTML (a whisky and two
  wines), so `link_l1_patterns: {liquor: liqu}` selects those links, and the products were added with
  `--stage products --add-l1 liquor` (the other 2,000 selected products did not change). All 3 were sold out on
  the crawl day. They map to `wine_spirits` (always `age_restricted`), so the agent can show the age rule and
  answer a whisky request honestly. The user then allowed clicking the age button, but a check of every liquor
  page (Sri Lanka and international) found nothing behind it: Kapruka shows "Alcoholic products are not available
  at Kapruka to be purchased within Sri Lanka" and "All items in this category are sold out" (0 products), and
  the "I am above 21" pop-up only appears when products load. The menu counts ("Wine (52)") are out of date.
- **Bouquets that do not name their flowers count as pet-safe** (user decision, 2026-12-09). `toxic_to_pets` is
  set only when a known toxic plant (lilies, sago palm, aloe…, from `tag_rules.yaml`) is named in the product text
  or seen in the photo read; a cat owner is not shown a bouquet whose text or photo mentions lilies.
- **Images** belong to Kapruka: they are kept locally only (`data/images/`, not in git); the UI shows the
  original `image_url`.
- **Vision model:** `qwen2.5vl:3b` through Ollama (free, local). On an RTX 3050 (4 GB) it runs about 9 s per
  photo with 100 % valid JSON in the benchmark. It sometimes reports `possible_allergens` it cannot really see
  (e.g. "nuts" on a cake without visible nuts): image allergens can only **add** an allergen, never remove one.
- **Delivery rules** (`data/delivery_rules.json`): same-day delivery for Colombo, Gampaha and Kandy and the
  order cutoff (11 AM, the earliest time Kapruka's cake FAQ gives) come from Kapruka's pages, with the page
  URL as `source`. For every other value the record says `"source": "assumption"` and lists the assumed
  fields: standard delivery days (1 for Colombo and Gampaha, 2 for nearby provinces, 3 for Northern, Eastern,
  North Central and Uva), a 2 PM cutoff where no same-day rule was found, and perishables allowed everywhere
  (Kapruka states islandwide cake delivery).
- **Unknown ingredients do not block** (user decision, 2026-12-09). A food or beauty product whose page has no
  ingredient list gets `allergens: ["unknown"]` and `ingredients_verified: false`. When the recipient has an
  allergy, the answer may still show it, with the line *"I can't guarantee the ingredients of this one: the
  Kapruka page does not list them. Please check here before ordering: <link>"*. Verified products are ranked
  first. A named allergen always blocks; a severe (or unstated-severity) allergy and a household allergy on
  shared food also block "may contain".
- **An ingredient line counts as checked** (user decision, 2026-12-09). When a page has an ingredient line such as
  "Key Ingredients" and none of its words (or the name, bullets, description or photo read) match an allergen, the
  product is `ingredients_verified: true` and treated as safe for that allergen. **Known risk:** on Kapruka this line
  is often short ("Cake Flour, Sugar" on 35 cakes, with no eggs or butter), so a checked cake can still contain eggs
  or dairy. To be stricter, add "Key Ingredients" to `summary_ingredient_keys` in `config/tag_rules.yaml`.
- **Food in any family.** Enrichment writes `contains_food` for food families and for food inside other families
  (a Ferrero box sold as flowers, infant formula under Baby, a gift set whose photo shows a jar of dried fruit).
  Household allergies and dietary needs apply to every product with `contains_food: true`.
- **Delivery check (Phase 3)** is plain code on `data/delivery_rules.json`: same day only before the cut-off hour
  in a same-day district; otherwise today + the standard days, plus one day after the cut-off. Public holidays
  (Poya, Avurudu) are **not** modelled, and towns are not mapped to districts: only the 25 district names are
  understood ("Colombo 07" → Colombo, "Negombo" → unknown, so the answer asks for the district).
- **Tavily** is used only on the FAQ path, only for kapruka.com, at most `tavily.max_calls_per_day` (20) calls a day
  (counted in `data/tavily_usage.json`, Sri Lanka date). At the limit, with no key, or on an error, the FAQ answer
  comes from the crawled pages and says it may be incomplete. A product question never calls Tavily.
- **CAG** caches FAQ answers only (cosine ≥ 0.90 on the question), 7 days for stable questions, 3 hours for
  time-sensitive ones (today, tomorrow, Poya, a date…), and never an answer with a name from the profile, a
  product, a price or stock.
- **Several recipients in one message:** the safety rules of all of them apply (allergies, diets, pets…); budget,
  gender and colours come from the main recipient. When no recipient is found, other recipients' allergies are not
  used as filters; the answer asks who the gift is for when it is food.
- **Reflect (Phase 4).** Both checks must pass (user decision 2026-12-10): a critic claim blocks even on a product
  the code check passed, so a weak critic model causes more "sorry" answers, never an unsafe one. If Reflect itself
  crashes, the user gets an honest answer with no products. `max_iterations: 3` counts Reflect rounds (so at most
  2 revisions).
- **Price bands** (LKR, `config/taxonomy.yaml`): budget < 3,000 ≤ mid < 10,000 ≤ premium < 25,000 ≤ luxury.
- **Qdrant runs in local mode** (`qdrant_data/`, one process at a time): close the notebook kernel or the API
  before running `make ingest`, or set `QDRANT_MODE=url` and `QDRANT_URL` (Docker / Cloud) to share it. Local mode ignores
  payload indexes (filters still work, by scanning); a server uses them.
