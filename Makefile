# Kapruka Gift-Concierge — common tasks. Windows: `winget install ezwinports.make`.
ifeq ($(OS),Windows_NT)
  SHELL := cmd.exe
  PY := .venv\Scripts\python.exe
else
  PY := .venv/bin/python
endif

.PHONY: venv install kernel test smoke prompts notebooks check crawl crawl-sample crawl-report crawl-status ingest seed eval api ui ui-install

venv:            ## create the project virtualenv
	python -m venv .venv

install:         ## install the package + dev tools into .venv, and register the notebook kernel
	$(PY) -m pip install -e ".[dev]"
	$(PY) -m playwright install chromium
	$(PY) -m ipykernel install --user --name kapruka --display-name "Python (kapruka-concierge)"

kernel:          ## (re)register the 'kapruka' Jupyter kernel pointing at .venv
	$(PY) -m ipykernel install --user --name kapruka --display-name "Python (kapruka-concierge)"

test:            ## unit tests (no network, no keys)
	$(PY) -m pytest -q

smoke:           ## one real LLM call, traced in LangFuse (needs .env keys)
	$(PY) scripts/smoke_llm.py

prompts:         ## upload local prompts to LangFuse prompt management
	$(PY) scripts/upload_prompts.py

notebooks:       ## run every notebook top to bottom, saving outputs
	$(PY) scripts/run_notebooks.py

check: test notebooks   ## THE build check: unit tests + all notebooks

# ---- later phases: each phase replaces its stub ----
crawl:           ## Phase 1: full crawl (resumable; log in data/crawl_state/crawl.log)
	$(PY) -m concierge.crawler.run --stage all

crawl-sample:    ## Phase 1: quick end-to-end check on 30 products (never while a full crawl runs: 429s)
	$(PY) -m concierge.crawler.run --stage all --sample 30

crawl-report:    ## Phase 1: rebuild data/crawl_report.json from the saved crawl state
	$(PY) -m concierge.crawler.run --stage report

crawl-status:    ## Phase 1: how far the crawl is (add ARGS=--watch to refresh every minute)
	$(PY) scripts/crawl_status.py $(ARGS)

ingest:          ## Phase 2: catalog.json -> catalog_enriched.json -> Qdrant (indexer added in Task 13)
	$(PY) -m concierge.ingest.enrich
	$(PY) -m concierge.ingest.indexer

seed:            ## Phase 2: reset demo recipient profiles from data/seed_profiles.json + rebuild fact cache
	$(PY) scripts/seed_profiles.py

eval:            ## Phase 5: retrieval ablation (free), then the scenario run (paid: add YES=1)
	$(PY) eval/retrieval_ablation.py
	$(PY) eval/run_eval.py $(if $(YES),--yes,)

api:             ## Phase 6: FastAPI backend on http://localhost:8000 (SSE /chat for the UI)
	$(PY) -m uvicorn api.main:app --port 8000

ui-install:      ## Phase 6: install the React UI packages (once)
	npm --prefix frontend install

ui:              ## Phase 6: React UI dev server on http://localhost:5173 (start `make api` first)
	npm --prefix frontend run dev
