# Phase 0 — Project Setup Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A clean, tested project skeleton with config loading, a provider-agnostic LLM client (`chat`, `chat_json`, `embed`) with retries and token/latency/cost tracking, LangFuse tracing that silently no-ops without keys, and a versioned prompt registry. Phase 0 is done when one smoke LLM call shows up as a trace in LangFuse.

**Architecture:** Package `concierge` under `src/`. `config.py` merges `config/settings.yaml` (thresholds) with `.env` (secrets, provider/model names) into one validated pydantic `Settings`. `llm/client.py` wraps the `openai` SDK; Gemini goes through the same SDK via its OpenAI-compatible `base_url`, so there is one code path. `tracing.py` wraps LangFuse v4 and swaps to pass-through functions when disabled. Nothing in the codebase calls the `openai` SDK or LangFuse directly except these two modules.

**Tech Stack:** Python 3.11, `openai` 2.x, `pydantic` 2, `python-dotenv`, `pyyaml`, `loguru`, `tiktoken`, `fastembed`, `numpy`, `langfuse` 4.14.x, `pytest`.

**Spec:** `mini_project_3/CLAUDE.md` §1, §4, §5, §6 "Tracing with LangFuse", §7 Phase 0, §8. Roadmap: `docs/superpowers/plans/2026-12-06-00-roadmap.md`.

## Global Constraints

- No agent frameworks: no LangChain / LangGraph / CrewAI / LlamaIndex / AutoGen / Semantic Kernel imports anywhere. The project venv must not contain them.
- Dependencies in `pyproject.toml` only (no `requirements.txt`). Allowed list from CLAUDE.md §1. **`pyyaml` is not on the list → needs the user's OK** (needed to read `settings.yaml`).
- All keys come from `.env` via `python-dotenv`; `.env.example` has empty values; `.env` is in `.gitignore`. Never put keys or raw env values into trace inputs or logs.
- All thresholds live in `config/settings.yaml`, not code.
- LangFuse tracing must never break the app: missing keys, bad keys or an unreachable host → the call still succeeds.
- Logging via `loguru`; no `print` in library code (scripts may print results).
- Type hints everywhere; pydantic models for every schema.
- Windows dev machine: commands must work in PowerShell and Git Bash. GNU make is installed with `winget install ezwinports.make`.

## Review Focus

1. **Missing `OPENAI_API_KEY`** → importing `concierge.llm.client` and running the unit tests must still work; the error appears only on the first real call, with a message naming the missing variable. (Task 3 test `test_missing_api_key_raises_on_call_not_import`.)
2. **LLM wraps JSON in ```json fences or adds prose** → `chat_json` strips fences and parses; it does not burn the retry. (Task 4 test `test_chat_json_strips_code_fences`.)
3. **JSON invalid twice** → exactly 2 LLM calls, then `LLMJSONError` holding the last raw text; never an infinite loop. (Task 4 test `test_chat_json_gives_up_after_one_retry`.)
4. **LangFuse keys set but the SDK raises** (wrong host, network down) → helper functions swallow the error and log one warning. (Task 2 test `test_helpers_swallow_langfuse_errors`.)
5. **Secrets leaking into traces** → `chat()` sends messages and model name to the generation, never the client config or headers. (Task 3 test `test_generation_metadata_has_no_secrets`.)

---

## File Structure

```
mini_project_3/
├── CLAUDE.md                      (exists)
├── README.md                      Task 6
├── pyproject.toml                 Task 1
├── Makefile                       Task 6
├── .env.example  .gitignore       Task 1
├── config/settings.yaml           Task 1
├── config/{crawl_scope,taxonomy,tag_rules}.yaml   created in Phases 1–2
├── data/{raw,images,sessions}/.gitkeep            Task 1
├── src/concierge/__init__.py      Task 1
├── src/concierge/config.py        Task 1  — Settings, get_settings()
├── src/concierge/tracing.py       Task 2  — observe, trace_turn, update_generation, score_trace, fetch_prompt, flush
├── src/concierge/llm/__init__.py
├── src/concierge/llm/client.py    Tasks 3–5 — LLMClient, chat, chat_json, embed, UsageTracker
├── src/concierge/llm/prompts.py   Task 5  — Prompt registry
├── src/concierge/{crawler,ingest,memory,agents,tools}/__init__.py   Task 1 (empty packages)
├── scripts/smoke_llm.py           Task 6
├── scripts/upload_prompts.py      Task 5
├── api/ eval/ notebooks/ reports/figures/ frontend/   Task 1 (.gitkeep only)
└── tests/
    ├── conftest.py                Task 1 — isolates env (no real keys in unit tests)
    ├── test_config.py             Task 1
    ├── test_tracing.py            Task 2
    ├── test_llm_chat.py           Task 3
    ├── test_llm_json.py           Task 4
    ├── test_embed_and_prompts.py  Task 5
```

---

### Task 1: Skeleton, dependencies and config

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `.env.example`, `config/settings.yaml`, `src/concierge/__init__.py`, `src/concierge/config.py`, empty package `__init__.py` files, `.gitkeep` files listed above, `tests/conftest.py`
- Test: `tests/test_config.py`

**Interfaces:**
- Produces: `concierge.config.get_settings() -> Settings` (cached with `functools.lru_cache`; `get_settings.cache_clear()` used by tests). `Settings` fields: `env: EnvSettings`, `llm: LLMSettings`, `embeddings: EmbedSettings`, `tracing: TracingSettings`, plus `recall`, `distill`, `profile`, `short_term`, `catalog_search`, `crag`, `cag`, `router`, `reflection`, `tavily` section models. `PROJECT_ROOT: Path` (the `mini_project_3` folder). `load_settings(yaml_path: Path, env: Mapping[str, str]) -> Settings` (pure, for tests).

- [ ] **Step 1: Create a project venv and its own git repo**

`mini_project_3` is its **own repository** (remote `https://github.com/knimnad/Kapruka-AI-Gift-Concierge-Agent.git`, branch `main`). It is nested inside the AEE-Bootcamp working copy, so add `mini_project_3/` to the parent's `.git/info/exclude` (local only) so the parent repo never picks it up.

```bash
cd mini_project_3
python -m venv .venv
git init -b main
git remote add origin https://github.com/knimnad/Kapruka-AI-Gift-Concierge-Agent.git
```

- [ ] **Step 2: Write `pyproject.toml`**

Package name `kapruka-gift-concierge`, `requires-python = ">=3.11"`, src layout (`[tool.setuptools.packages.find] where = ["src"]`). Dependencies: `openai>=2.0`, `pydantic>=2.7`, `python-dotenv>=1.0`, `pyyaml>=6.0`, `loguru>=0.7`, `tiktoken>=0.7`, `numpy>=1.26`, `fastembed>=0.4`, `langfuse>=4.14,<5`. Optional `dev = ["pytest>=8", "pytest-timeout", "ipykernel", "nbconvert", "nbformat"]` (notebook tooling for running and checking the submission notebooks; dev-only, not used by the agent). Later phases add their deps (playwright, qdrant-client, pillow, tavily-python, fastapi, uvicorn, pandas, rank-bm25). `[tool.pytest.ini_options] testpaths = ["tests"]`, `markers = ["live: needs real API keys"]`, `addopts = "-m 'not live'"`.

Run: `.venv/Scripts/python -m pip install -e ".[dev]"`
Expected: installs cleanly; `pip list | grep -i langchain` prints nothing.

- [ ] **Step 3: Write `.gitignore` and `.env.example`**

`.gitignore`: `.env`, `.venv/`, `__pycache__/`, `*.pyc`, `.pytest_cache/`, `qdrant_data/`, `data/images/*`, `data/sessions/*`, `data/raw/*` (but keep `!**/.gitkeep`), `node_modules/`, `frontend/dist/`, `.ipynb_checkpoints/`.

`.env.example` (all values empty or non-secret defaults):

```
# LLM
LLM_PROVIDER=openai            # openai | gemini
LLM_MODEL=gpt-4o-mini
OPENAI_API_KEY=
GEMINI_API_KEY=
# Text embeddings (one model for the whole project)
EMBED_PROVIDER=fastembed       # fastembed | openai
EMBED_MODEL=BAAI/bge-small-en-v1.5
# CLIP (Phase 2b)
CLIP_IMAGE_MODEL=Qdrant/clip-ViT-B-32-vision
CLIP_TEXT_MODEL=Qdrant/clip-ViT-B-32-text
# Vision LLM (Phase 1)
VISION_PROVIDER=ollama         # ollama | gemini
VISION_MODEL=qwen2.5vl:3b
OLLAMA_HOST=http://localhost:11434
# Qdrant
QDRANT_MODE=local              # local | url
QDRANT_PATH=./qdrant_data
QDRANT_URL=
QDRANT_API_KEY=
# LangFuse
TRACING_ENABLED=true
LANGFUSE_PUBLIC_KEY=
LANGFUSE_SECRET_KEY=
LANGFUSE_BASE_URL=https://cloud.langfuse.com
# Tavily (FAQ CRAG fallback only)
TAVILY_API_KEY=
```

- [ ] **Step 4: Write `config/settings.yaml`**

Values from CLAUDE.md where it gives them; the rest are starting defaults, tuned in later phases.

```yaml
llm:
  temperature: 0.2
  timeout_s: 60
  max_retries: 3            # transient API errors
  backoff_base_s: 1.0       # 1, 2, 4 s
  json_validation_retries: 1
  pricing_usd_per_1m:       # used for cost tracking
    gpt-4o-mini: {input: 0.15, output: 0.60}
    gemini-2.0-flash: {input: 0.10, output: 0.40}
embeddings:
  batch_size: 64
  cache_size: 2048          # in-process LRU for repeated texts
  query_prefix: "Represent this sentence for searching relevant passages: "   # BGE; "" for models without one
tracing:
  flush_on_exit: true
short_term:
  max_turns: 10
  token_budget: 1500
recall:
  st_share: 0.6
  lt_share: 0.4
  token_budget: 2500
  recall_top_k: 5
  recall_min_score: 0.35
  recall_load_all_threshold: 15
  fact_embed_template: "{value}"   # or "{topic}: {value}"; chosen by the labelled recall test (Phase 2e)
distill:
  distill_dup_threshold: 0.90
  min_message_chars: 12
profile:
  min_attribute_coverage: 0.30   # below this, a fit field becomes critic-only (never safety fields)
  stale_after_days:              # older facts are used but trigger one confirm question
    sizes_kids: 120
    sizes_adult: 365
    budget_lkr: 365
    district: 730
catalog_search:
  top_k: 5
  prefetch_k: 30
  branches: {text: true, image: true, sparse: true}
  result_cache_ttl_s: 600
crag:
  catalog_min_score: 0.30
  catalog_min_results: 3
  catalog_retry_k: 15
  budget_relax_pct: 20
  faq_min_score: 0.55
  faq_retry_k: 10
cag:
  threshold: 0.90
  ttl_stable_hours: 168
  ttl_time_sensitive_hours: 3
router:
  min_confidence: 0.6
reflection:
  max_iterations: 3
  safety_check_enabled: true
tavily:
  max_calls_per_day: 20
```

- [ ] **Step 5: Write the failing tests** in `tests/test_config.py`, plus `tests/conftest.py` with an autouse fixture that deletes every variable named in `.env.example` from `os.environ` and calls `get_settings.cache_clear()`, so unit tests never see real keys.

```python
def test_loads_yaml_thresholds(tmp_path):
    s = load_settings(PROJECT_ROOT / "config/settings.yaml", env={})
    assert s.cag.threshold == 0.90
    assert s.distill.distill_dup_threshold == 0.90
    assert s.reflection.max_iterations == 3
    assert s.recall.recall_load_all_threshold == 15
    assert s.profile.min_attribute_coverage == 0.30
    assert s.profile.stale_after_days["sizes_kids"] == 120

def test_env_defaults_when_unset():
    s = load_settings(PROJECT_ROOT / "config/settings.yaml", env={})
    assert s.env.llm_provider == "openai"
    assert s.env.llm_model == "gpt-4o-mini"
    assert s.env.embed_model == "BAAI/bge-small-en-v1.5"
    assert s.env.openai_api_key is None

def test_env_overrides():
    s = load_settings(PROJECT_ROOT / "config/settings.yaml",
                      env={"LLM_PROVIDER": "gemini", "LLM_MODEL": "gemini-2.0-flash"})
    assert s.env.llm_provider == "gemini"

def test_bad_provider_rejected():
    with pytest.raises(ValidationError):
        load_settings(PROJECT_ROOT / "config/settings.yaml", env={"LLM_PROVIDER": "foo"})

def test_missing_section_rejected(tmp_path):
    p = tmp_path / "s.yaml"; p.write_text("llm: {temperature: 0.2}\n")
    with pytest.raises(ValidationError):
        load_settings(p, env={})

def test_secret_fields_hidden_in_repr():
    s = load_settings(PROJECT_ROOT / "config/settings.yaml", env={"OPENAI_API_KEY": "sk-test-123"})
    assert "sk-test-123" not in repr(s)
```

- [ ] **Step 6: Run to verify they fail**

Run: `.venv/Scripts/python -m pytest tests/test_config.py -v`
Expected: FAIL, `ModuleNotFoundError: concierge.config`.

- [ ] **Step 7: Implement `src/concierge/config.py`**

`EnvSettings` holds the `.env` keys from Step 3 as snake_case fields. `llm_provider: Literal["openai","gemini"]`, `embed_provider: Literal["fastembed","openai"]`, `qdrant_mode: Literal["local","url"]`, `tracing_enabled: bool`. Secret fields (`*_api_key`, `langfuse_secret_key`) are `SecretStr | None`, so `repr` hides them. Empty strings count as `None`. Each YAML section is its own `BaseModel` with `extra="forbid"` and every field required. `get_settings()` calls `load_dotenv(PROJECT_ROOT / ".env")` and then `load_settings(PROJECT_ROOT / "config/settings.yaml", os.environ)`. Do not use pydantic-settings; it is not on the allowed list.

- [ ] **Step 8: Run tests**

Run: `.venv/Scripts/python -m pytest tests/test_config.py -v`
Expected: 6 passed.

- [ ] **Step 9: Commit** 

```bash
git add mini_project_3
git commit -m "feat(mp3): project skeleton and settings loader"
```

---

### Task 2: Tracing (LangFuse v4 with a no-op fallback)

**Files:**
- Create: `src/concierge/tracing.py`
- Test: `tests/test_tracing.py`

**Interfaces:**
- Consumes: `get_settings()` (Task 1).
- Produces:
  - `is_enabled() -> bool`: true only if `TRACING_ENABLED` is true and both LangFuse keys are set.
  - `observe(name: str | None = None, *, as_type: Literal["span","generation"] | None = None) -> Callable[[F], F]`: returns `langfuse.observe(name=..., as_type=...)` when enabled, otherwise the identity decorator. Decided when the decorator is applied.
  - `trace_turn(*, session_id: str, user_id: str, tags: list[str] | None = None) -> ContextManager`: wraps `langfuse.propagate_attributes(session_id=, user_id=, tags=)` or `contextlib.nullcontext()`.
  - `update_generation(*, model: str, usage: dict[str, int], cost_usd: float | None, input: Any = None, output: Any = None, metadata: dict | None = None) -> None`: calls `get_client().update_current_generation(model=, usage_details=, cost_details={"total": cost_usd}, input=, output=, metadata=)`.
  - `score_trace(name: str, value: float) -> None`: calls `get_client().score_current_trace(name=, value=)`.
  - `get_trace_url() -> str | None`, `flush() -> None`.
  - `fetch_prompt(name: str, fallback: str) -> str`: calls `get_client().get_prompt(name, fallback=fallback).compile()` when enabled; returns `fallback` on any error or when disabled.
  - Every helper is wrapped in `try/except Exception` and logs at most one `loguru` warning per helper name, then returns quietly.

- [ ] **Step 1: Write the failing tests**

```python
def test_disabled_without_keys():
    assert tracing.is_enabled() is False

def test_observe_is_identity_when_disabled():
    def f(x): return x + 1
    assert tracing.observe(name="t")(f) is f

def test_trace_turn_noop_when_disabled():
    with tracing.trace_turn(session_id="s", user_id="u", tags=["x"]):
        pass

def test_fetch_prompt_returns_fallback_when_disabled():
    assert tracing.fetch_prompt("kapruka-router-system", fallback="LOCAL") == "LOCAL"

def test_enabled_with_keys(monkeypatch):
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-x")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-x")
    get_settings.cache_clear()
    assert tracing.is_enabled() is True

def test_helpers_swallow_langfuse_errors(monkeypatch, enabled_tracing):
    class Boom:
        def __getattr__(self, n): raise RuntimeError("langfuse down")
    monkeypatch.setattr(tracing, "_client", lambda: Boom())
    tracing.update_generation(model="m", usage={"input": 1, "output": 1}, cost_usd=0.0)
    tracing.score_trace("reflection_pass", 1)
    assert tracing.fetch_prompt("p", fallback="F") == "F"
    tracing.flush()   # none of these raise
```

Shared fixtures in `conftest.py`: `settings` = `load_settings(..., env={})`; `settings_with_key` = same with `OPENAI_API_KEY="sk-test-key"`; `FakeSDK`, `MSG`, `dummy_req()` and `dummy_resp(code)` helpers live in `tests/fakes.py`. `enabled_tracing` is a fixture in `conftest.py` that sets fake LangFuse keys and `LANGFUSE_BASE_URL=http://127.0.0.1:9` (unreachable), so nothing reaches the network.

- [ ] **Step 2: Run to verify they fail**

Run: `.venv/Scripts/python -m pytest tests/test_tracing.py -v`. Expected: FAIL, module not found.

- [ ] **Step 3: Implement `src/concierge/tracing.py`**

`_client()` returns `langfuse.get_client()` (the SDK reads `LANGFUSE_*` from the env that `get_settings()` already loaded). Keep all `langfuse` imports inside functions, so importing `concierge.tracing` costs nothing when tracing is disabled.

- [ ] **Step 4: Run tests.** Expected: 6 passed.

- [ ] **Step 5: Commit** `feat(mp3): langfuse tracing with no-op fallback`

---

### Task 3: LLM client — `chat()` with retries and usage tracking

**Files:**
- Create: `src/concierge/llm/__init__.py`, `src/concierge/llm/client.py`
- Test: `tests/test_llm_chat.py`

**Interfaces:**
- Consumes: `get_settings()`, `tracing.observe`, `tracing.update_generation`.
- Produces:
  - `Message = dict[str, str]` (`{"role": ..., "content": ...}`).
  - `class LLMResponse(BaseModel)`: `text: str`, `model: str`, `input_tokens: int`, `output_tokens: int`, `latency_ms: float`, `cost_usd: float | None`.
  - `class UsageTracker`: `record(name: str, r: LLMResponse) -> None`, `totals() -> dict` (`calls`, `input_tokens`, `output_tokens`, `cost_usd`, `latency_ms`), `by_name() -> dict[str, dict]`, `reset() -> None`. Thread-safe (`threading.Lock`), because Phase 3 dispatches in parallel. A module-level `usage_tracker` instance is used by eval in Phase 5.
  - `class LLMError(RuntimeError)`, `class LLMConfigError(LLMError)`.
  - `class LLMClient`: `__init__(self, settings: Settings, sdk_client: Any | None = None, sleep: Callable[[float], None] = time.sleep)`; `chat(self, messages: list[Message], *, name: str = "chat", model: str | None = None, temperature: float | None = None, response_format: dict | None = None) -> LLMResponse`.
  - Module functions `get_client() -> LLMClient` (lazy singleton) and `chat(messages, **kw) -> LLMResponse`, which delegates.
- Provider mapping: `openai` → `OpenAI(api_key=OPENAI_API_KEY, timeout=llm.timeout_s, max_retries=0)`. `gemini` → `OpenAI(api_key=GEMINI_API_KEY, base_url="https://generativelanguage.googleapis.com/v1beta/openai/", ...)`. The SDK's own retries are off (`max_retries=0`) because we run our own loop.

- [ ] **Step 1: Write the failing tests.** `FakeSDK` mimics `client.chat.completions.create(**kw)` and returns objects with `.choices[0].message.content` and `.usage.prompt_tokens/.completion_tokens`. It can be scripted to raise first.

```python
def test_chat_returns_text_and_usage(settings):
    c = LLMClient(settings, sdk_client=FakeSDK(["hello"], usage=(10, 5)))
    r = c.chat([{"role": "user", "content": "hi"}])
    assert r.text == "hello" and r.input_tokens == 10 and r.output_tokens == 5
    assert r.cost_usd == pytest.approx(10 * 0.15e-6 + 5 * 0.60e-6)
    assert r.latency_ms >= 0

def test_retries_transient_then_succeeds(settings):
    sdk = FakeSDK([openai.APITimeoutError(request=dummy_req()), "ok"])
    sleeps = []
    r = LLMClient(settings, sdk_client=sdk, sleep=sleeps.append).chat(MSG)
    assert r.text == "ok" and sleeps == [1.0]

def test_gives_up_after_max_retries(settings):
    sdk = FakeSDK([openai.APITimeoutError(request=dummy_req())] * 4)
    with pytest.raises(LLMError):
        LLMClient(settings, sdk_client=sdk, sleep=lambda s: None).chat(MSG)
    assert sdk.calls == 4          # 1 + max_retries(3)

def test_non_transient_error_not_retried(settings):
    sdk = FakeSDK([openai.BadRequestError("bad", response=dummy_resp(400), body=None)])
    with pytest.raises(LLMError):
        LLMClient(settings, sdk_client=sdk, sleep=lambda s: None).chat(MSG)
    assert sdk.calls == 1

def test_missing_api_key_raises_on_call_not_import(settings):
    import concierge.llm.client as m        # import must succeed
    with pytest.raises(LLMConfigError, match="OPENAI_API_KEY"):
        m.LLMClient(settings).chat(MSG)

def test_usage_tracker_accumulates(settings):
    c = LLMClient(settings, sdk_client=FakeSDK(["a", "b"], usage=(10, 5)))
    usage_tracker.reset(); c.chat(MSG, name="router"); c.chat(MSG, name="router")
    assert usage_tracker.totals()["calls"] == 2
    assert usage_tracker.by_name()["router"]["input_tokens"] == 20

def test_generation_metadata_has_no_secrets(settings_with_key, monkeypatch):
    seen = {}
    monkeypatch.setattr(tracing, "update_generation", lambda **kw: seen.update(kw))
    LLMClient(settings_with_key, sdk_client=FakeSDK(["x"])).chat(MSG)
    assert "sk-test" not in repr(seen)
```

Transient = `APITimeoutError`, `APIConnectionError`, `RateLimitError`, `InternalServerError`. Backoff = `backoff_base_s * 2**attempt`.

- [ ] **Step 2: Run to verify they fail.** `pytest tests/test_llm_chat.py -v` → FAIL.

- [ ] **Step 3: Implement.** Wrap `LLMClient.chat`'s inner call with `@tracing.observe(name=..., as_type="generation")`. The name must be dynamic, so define a small inner function per call or use a fixed name `llm_call` and pass `name` in metadata. Choose the inner-function approach, so the trace shows `router`, `synthesiser` and so on as the generation name. Cost: look up `llm.pricing_usd_per_1m[model]`; if the model is missing, `cost_usd=None`. Log every call at DEBUG: name, model, tokens, latency.

- [ ] **Step 4: Run tests.** Expected: 7 passed.

- [ ] **Step 5: Commit** `feat(mp3): llm chat client with retries and usage tracking`

---

### Task 4: `chat_json()` with pydantic validation retry

**Files:**
- Modify: `src/concierge/llm/client.py`
- Test: `tests/test_llm_json.py`

**Interfaces:**
- Produces: `LLMClient.chat_json(self, messages: list[Message], schema: type[T], *, name: str = "chat_json", model: str | None = None, temperature: float | None = 0.0) -> T`, the module function `chat_json(...)`, and `class LLMJSONError(LLMError)` with `.raw: str` and `.validation_error: str`.
- Behaviour: request `response_format={"type": "json_object"}`. Parse the text with `extract_json(text: str) -> str`, which strips ```json fences and otherwise takes the substring from the first `{` or `[` to the last matching `}` or `]`, then call `schema.model_validate_json`. On `ValidationError` or `JSONDecodeError`, append the assistant's raw text and a user message `"Your previous reply was not valid for the required schema. Error: <error>. Reply again with ONLY valid JSON matching the schema."`, then call once more (`llm.json_validation_retries` = 1). The system prompt gets the schema hint `schema.model_json_schema()` appended once.

- [ ] **Step 1: Write the failing tests**

```python
class Pick(BaseModel):
    intent: Literal["faq", "catalog_search"]
    confidence: float

def test_chat_json_valid_first_try(settings):
    sdk = FakeSDK(['{"intent":"faq","confidence":0.9}'])
    out = LLMClient(settings, sdk_client=sdk).chat_json(MSG, Pick)
    assert out == Pick(intent="faq", confidence=0.9) and sdk.calls == 1

def test_chat_json_strips_code_fences(settings):
    sdk = FakeSDK(['Sure!\n```json\n{"intent":"faq","confidence":0.5}\n```'])
    assert LLMClient(settings, sdk_client=sdk).chat_json(MSG, Pick).intent == "faq"
    assert sdk.calls == 1

def test_chat_json_retries_once_with_error(settings):
    sdk = FakeSDK(['{"intent":"weather","confidence":0.9}', '{"intent":"faq","confidence":0.9}'])
    out = LLMClient(settings, sdk_client=sdk).chat_json(MSG, Pick)
    assert out.intent == "faq" and sdk.calls == 2
    assert "not valid" in sdk.last_messages[-1]["content"]

def test_chat_json_gives_up_after_one_retry(settings):
    sdk = FakeSDK(["nope", "still nope", "never reached"])
    with pytest.raises(LLMJSONError) as e:
        LLMClient(settings, sdk_client=sdk).chat_json(MSG, Pick)
    assert sdk.calls == 2 and e.value.raw == "still nope"

def test_chat_json_requests_json_mode(settings):
    sdk = FakeSDK(['{"intent":"faq","confidence":1}'])
    LLMClient(settings, sdk_client=sdk).chat_json(MSG, Pick)
    assert sdk.last_kwargs["response_format"] == {"type": "json_object"}
```

- [ ] **Step 2: Run to verify they fail.**
- [ ] **Step 3: Implement** `extract_json` and `chat_json`. Both attempts are recorded in the usage tracker under the same `name`.
- [ ] **Step 4: Run tests.** Expected: 5 passed.
- [ ] **Step 5: Commit** `feat(mp3): chat_json with pydantic validation retry`

---

### Task 5: `embed()` and the prompt registry

**Files:**
- Modify: `src/concierge/llm/client.py`
- Create: `src/concierge/llm/prompts.py`, `scripts/upload_prompts.py`
- Test: `tests/test_embed_and_prompts.py`

**Interfaces:**
- Produces:
  - `embed(texts: list[str], kind: Literal["query", "passage"] = "passage") -> np.ndarray` (shape `(n, dim)`, float32, L2-normalised). For `kind="query"` the text is prefixed with `embeddings.query_prefix` before embedding. We add the prefix ourselves instead of relying on FastEmbed's `query_embed`, so the behaviour is explicit and the same for every provider. Use rule (CLAUDE.md §4): asymmetric search → query vs passage; symmetric comparisons → passage vs passage and `embedding_model_name() -> str`, `embedding_dim() -> int`. Internals the tests touch: `_embed_uncached(texts: list[str]) -> np.ndarray` (receives the already-prefixed texts; only cache misses reach it, as one batch; the cache key is `sha256(model|kind|text)`) and `clear_embed_cache() -> None`. Provider `fastembed` uses `fastembed.TextEmbedding(model_name=EMBED_MODEL)`, loaded lazily once. Provider `openai` uses `client.embeddings.create`. Results are cached in-process by `sha256(model|text)` (LRU, `embeddings.cache_size`). An empty list returns shape `(0, dim)`. The model is chosen only from `.env`.
  - The CLIP pair `embed_image` / `embed_text_for_images` is **not** in Phase 0; it is added to this file in Phase 2b.
  - `prompts.py`: `@dataclass(frozen=True) class Prompt: name: str; version: int; text: str`. A `REGISTRY: dict[str, Prompt]`, `register(p: Prompt) -> Prompt`, and `get_prompt_text(name: str) -> str`, which returns `tracing.fetch_prompt(name, fallback=REGISTRY[name].text)`. Phase 0 registers one prompt: `kapruka-smoke-system` v1 (`"You are the Kapruka Gift-Concierge. Reply in one short friendly sentence."`). Names follow the `kapruka-<role>` pattern, for example `kapruka-router-system`.
  - `scripts/upload_prompts.py`: for each registry prompt, calls `get_client().create_prompt(name=p.name, prompt=p.text, labels=["production"], type="text", config={"local_version": p.version})`. It exits with a clear message when tracing is disabled.

- [ ] **Step 1: Write the failing tests**

```python
def test_embed_shape_and_norm():          # real FastEmbed, small model, ~130 MB first download
    v = embed(["dark chocolate", "red roses"])
    assert v.shape == (2, 384) and v.dtype == np.float32
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-3)

def test_embed_empty():
    assert embed([]).shape == (0, 384)

def test_embed_uses_cache(monkeypatch):
    calls = []
    def fake_uncached(texts):
        calls.append(list(texts)); return np.ones((len(texts), 384), np.float32) / np.sqrt(384)
    monkeypatch.setattr(client, "_embed_uncached", fake_uncached)
    client.clear_embed_cache()
    embed(["same text"]); embed(["same text", "other"])
    assert calls == [["same text"], ["other"]]   # only misses reach the model

def test_query_kind_adds_prefix_and_caches_separately(monkeypatch, settings):
    calls = []
    def fake_uncached(texts):
        calls.append(list(texts)); return np.ones((len(texts), 384), np.float32) / np.sqrt(384)
    monkeypatch.setattr(client, "_embed_uncached", fake_uncached)
    client.clear_embed_cache()
    embed(["red roses"], kind="passage"); embed(["red roses"], kind="query")
    assert calls == [["red roses"], [settings.embeddings.query_prefix + "red roses"]]

def test_query_passage_retrieval_sanity():   # real model
    q = embed(["a birthday gift with chocolate for my wife"], kind="query")[0]
    facts = embed(["dark chocolate", "car tyres", "gardening tools"], kind="passage")
    assert int(np.argmax(facts @ q)) == 0

def test_similar_texts_score_higher():
    a, b, c = embed(["chocolate cake", "choco birthday cake", "car tyre"])
    assert a @ b > a @ c

def test_registry_names_unique_and_versioned():
    assert all(p.version >= 1 for p in REGISTRY.values())
    assert "kapruka-smoke-system" in REGISTRY

def test_get_prompt_text_falls_back_locally():
    assert get_prompt_text("kapruka-smoke-system") == REGISTRY["kapruka-smoke-system"].text
```

- [ ] **Step 2: Run to verify they fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run tests.** Expected: 8 passed. The first run downloads the bge-small model.
- [ ] **Step 5: Commit** `feat(mp3): fastembed embed() and versioned prompt registry`

---

### Task 6: Smoke call, Makefile, README and the live check

**Files:**
- Create: `scripts/smoke_llm.py`, `Makefile`, `README.md`, `tests/test_live_smoke.py` (marked `live`)

**Interfaces:**
- Consumes: everything above.
- `scripts/smoke_llm.py`: inside `trace_turn(session_id="smoke", user_id="dev", tags=["smoke"])`, runs a function decorated `@observe(name="smoke_turn")` that calls `chat()` with `get_prompt_text("kapruka-smoke-system")` and the user message `"Say hello to a customer from Kandy."`. It then calls `embed(["hello"])`, prints the reply, tokens, latency, cost and `get_trace_url()`, and calls `flush()`. Exit code 1 with a clear message if `OPENAI_API_KEY` is missing.

- [ ] **Step 1: Write `Makefile`**

Use the venv's Python on both OSes: `PY ?= .venv/Scripts/python` on Windows (detect with `ifeq ($(OS),Windows_NT)`), otherwise `.venv/bin/python`. Targets:
- `install`: `$(PY) -m pip install -e ".[dev]"`
- `test`: `$(PY) -m pytest -q`
- `smoke`: `$(PY) scripts/smoke_llm.py`
- `prompts`: `$(PY) scripts/upload_prompts.py`

Stub targets that `echo "Phase N — not built yet"` and exit 1: `crawl` (Phase 1), `ingest` (Phase 2), `eval` (Phase 5), `api` (Phase 6, uvicorn), `ui` (Phase 6, `npm --prefix frontend run dev`). Each phase replaces its stub.

- [ ] **Step 2: Write `README.md`.** Sections: what the project is (two lines); setup (`winget install ezwinports.make`, venv, `make install`, copy `.env.example` → `.env`); how to get free LangFuse cloud keys; `make test`, `make smoke`; a phase status table; an "Assumptions" section (empty for now, filled from Phase 1); the "no agent frameworks" note.

- [ ] **Step 3: Add `tests/test_live_smoke.py`** (`@pytest.mark.live`, skipped unless `OPENAI_API_KEY` is set). It makes one real `chat()` call and asserts `r.text` is non-empty and `r.input_tokens > 0`. Run it explicitly with `pytest -m live`.

- [ ] **Step 4: Run the full unit suite**

Run: `make test`
Expected: all tests pass (about 30), no network calls except the FastEmbed model download.

- [ ] **Step 5: Live check (needs the user's `.env`)**

Run: `make smoke`, then `.venv/Scripts/python -m pytest -m live -v`.
Expected: a one-line greeting, token counts, cost around $0.00002, and a LangFuse trace URL. In the LangFuse UI: one trace `smoke_turn`, session `smoke`, tag `smoke`, with a child generation showing model `gpt-4o-mini`, usage and cost.

- [ ] **Step 6: Framework audit**

Run: `.venv/Scripts/python -m pip list | grep -iE "langchain|langgraph|crewai|llama|autogen|semantic"`
Expected: no output.

- [ ] **Step 7: Commit** `feat(mp3): smoke script, Makefile and README`

---

### Task 7: Setup notebook and the build check

The user wants notebooks kept runnable and checked as part of every build.

**Files:**
- Create: `notebooks/00_setup_check.ipynb`, `scripts/run_notebooks.py`
- Modify: `Makefile`

**Interfaces:**
- `scripts/run_notebooks.py [paths...]`: executes each notebook in place with `nbconvert`'s `ExecutePreprocessor` (kernel `python3` from the venv, timeout 600 s per cell, cwd = `notebooks/`). Prints `PASS`/`FAIL` per notebook and exits 1 on any failure. With no args, runs `notebooks/*.ipynb` in name order.
- `notebooks/00_setup_check.ipynb` sections, each with a short markdown explanation: (1) loaded settings (secrets shown as set or missing, never their values); (2) tracing enabled?; (3) `embed()` demo: query vs passage cosine table for 3 facts; (4) one `chat()` call and one `chat_json()` call with a tiny pydantic model. This section is skipped with a clear message if `OPENAI_API_KEY` is missing; (5) the usage tracker totals; (6) the LangFuse trace URL, then `flush()`.
- Makefile: `notebooks: $(PY) scripts/run_notebooks.py`; `check: test notebooks` is **the build check**, run at the end of every task and every phase.

- [ ] **Step 1: Write `scripts/run_notebooks.py`** and run it on an empty folder. Expected: `no notebooks found`, exit 0.
- [ ] **Step 2: Write `notebooks/00_setup_check.ipynb`.**
- [ ] **Step 3: Run** `make check`. Expected: all unit tests pass and `PASS notebooks/00_setup_check.ipynb`, with outputs saved in the notebook.
- [ ] **Step 4: Commit and push** `feat: setup notebook and build check (phase 0 done)`, then `git push -u origin main`.
- [ ] **Step 5: Stop.** Give the user a phase summary: what was built, how to run it, what is still open. Wait for approval before writing the Phase 1 plan.


