# Kapruka Gift-Concierge — common tasks. Windows: `winget install ezwinports.make`.
ifeq ($(OS),Windows_NT)
  SHELL := cmd.exe
  PY := .venv\Scripts\python.exe
else
  PY := .venv/bin/python
endif

.PHONY: venv install test smoke prompts notebooks check crawl ingest eval api ui

venv:            ## create the project virtualenv
	python -m venv .venv

install:         ## install the package + dev tools into .venv
	$(PY) -m pip install -e ".[dev]"

test:            ## unit tests (no network, no keys)
	$(PY) -m pytest -q

smoke:           ## one real LLM call, traced in LangFuse (needs .env keys)
	$(PY) scripts/smoke_llm.py

prompts:         ## upload local prompts to LangFuse prompt management
	$(PY) scripts/upload_prompts.py

# ---- later phases: each phase replaces its stub ----
crawl:           ## Phase 1
	@echo Phase 1 crawler - not built yet
	@exit 1

ingest:          ## Phase 2
	@echo Phase 2 ingest - not built yet
	@exit 1

eval:            ## Phase 5
	@echo Phase 5 evaluation - not built yet
	@exit 1

api:             ## Phase 6 (uvicorn)
	@echo Phase 6 API - not built yet
	@exit 1

ui:              ## Phase 6 (npm --prefix frontend run dev)
	@echo Phase 6 UI - not built yet
	@exit 1
