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
| `OPENAI_API_KEY` | platform.openai.com | LLM calls (`gpt-4o-mini`) |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` | free project at cloud.langfuse.com → Settings → API keys | tracing (optional: without keys tracing turns itself off) |
| `TAVILY_API_KEY` | tavily.com (free tier) | FAQ web fallback, Phase 3 |

Embeddings run locally with FastEmbed (`BAAI/bge-small-en-v1.5`, free). The model downloads on first use (~130 MB).

To use Gemini instead of OpenAI, set `LLM_PROVIDER=gemini`, `LLM_MODEL=gemini-2.0-flash` and `GEMINI_API_KEY`.

## Commands

| Command | What it does |
|---|---|
| `make test` | unit tests (no network, no keys needed) |
| `make smoke` | one real LLM call + one embedding, traced in LangFuse; prints the trace URL |
| `make notebooks` | runs every notebook top to bottom and saves the outputs |
| `make check` | **the build check**: `make test` + `make notebooks` |
| `make prompts` | uploads the local prompts to LangFuse prompt management |
| `pytest -m live` | live tests against the real provider (uses your `.env`) |
| `make crawl` / `ingest` / `eval` / `api` / `ui` | later phases |

## Project layout

```
config/settings.yaml     all thresholds and budgets
src/concierge/config.py  settings loader (.env + settings.yaml)
src/concierge/tracing.py LangFuse v4 wrappers with a silent no-op fallback
src/concierge/llm/       chat(), chat_json(), embed(), prompt registry
notebooks/               submission notebooks (00 = setup check)
tests/                   pytest suite
```

## Status

| Phase | What | Status |
|---|---|---|
| 0 | Setup: config, LLM client, tracing, prompts | done |
| 1 | Playwright crawler → `catalog.json` | next |
| 2 | 3-tier memory (short-term, Qdrant LT-RAG, recipient profiles) | |
| 3 | Router + catalog / logistics / FAQ agents | |
| 4 | Reflection loop | |
| 5 | Evaluation + report | |
| 6 | Concierge UI (bonus) | |

## Assumptions

Filled in from Phase 1 onward (e.g. delivery rules marked `"source": "assumption"`).
