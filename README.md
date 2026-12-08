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
| `make ingest` / `eval` / `api` / `ui` | later phases |

## Project layout

```
config/settings.yaml     all thresholds and budgets
src/concierge/config.py  settings loader (.env + settings.yaml)
src/concierge/tracing.py LangFuse v4 wrappers with a silent no-op fallback
src/concierge/llm/       chat(), chat_json(), embed(), prompt registry
src/concierge/crawler/   Phase 1: discover, listings, products, images, vision reads, FAQ, report
notebooks/               submission notebooks (00 = setup check, 01 = crawler)
tests/                   pytest suite
```

## Status

| Phase | What | Status |
|---|---|---|
| 0 | Setup: config, LLM client, tracing, prompts | done |
| 1 | Playwright crawler → `catalog.json` | in progress (full crawl running) |
| 2 | 3-tier memory (short-term, Qdrant LT-RAG, recipient profiles) | |
| 3 | Router + catalog / logistics / FAQ agents | |
| 4 | Reflection loop | |
| 5 | Evaluation + report | |
| 6 | Concierge UI (bonus) | |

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
| Category tree | 1,712 nodes (65 / 484 / 1,163 at levels 1 / 2 / 3), 1,048 in scope |
| Listing pages | 1,049 of 1,049 (100 %) |
| Product pages | 1,975 of 2,000 (98.8 %) → **1,955 products** in `data/catalog.json` (all with an LKR price) |
| Photos | 1,968 of 1,968 downloaded (local only) |
| Photo reads (`qwen2.5vl:3b`) | 1,818 products (93 %) have a structured read; 132 reads were invalid JSON, 5 pending |
| FAQ / policy pages | 20 |
| Time | about 16 h in total, of which about 10 h were photo reads (about 16 s per photo on the RTX 3050) |

## Assumptions

- **Scope:** 19 gift categories (cakes, flowers, chocolates, fruit baskets, combo gifts, gift sets, soft toys,
  toys, perfumes, cosmetics, jewellery, personalized gifts, baby, clothing, fashion, electronics,
  books, home & lifestyle, gift vouchers). Caps: 40 products per leaf category, 150 per top category,
  2,000 in total (sized for an 8-hour crawl: about 10 s per listing page and 9 s per product).
- **Food and liquor are not in the catalog** (user decision, 2026-12-08). Kapruka's food page has no products
  and no sub-categories; cakes, chocolates and fruit baskets cover food gifts. Liquor pages ask "are you over
  18?", which the crawler never clicks, and Kapruka's product feed lists no liquor products. The agent's
  age-restricted rule still exists; with no liquor in the catalog, a whisky request gets an honest "not available".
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
