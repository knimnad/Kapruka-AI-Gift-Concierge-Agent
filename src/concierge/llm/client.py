"""Provider-agnostic LLM client: chat(), chat_json(), embed().

- One code path for OpenAI and Gemini: Gemini is reached through its OpenAI-compatible endpoint.
- Our own retry loop (exponential backoff) on transient errors; the SDK's retries are off.
- Every call records tokens, latency and cost in `usage_tracker` and in the LangFuse generation.
- Missing keys fail on the first call, never on import, so tests and notebooks always import.
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Literal, TypeVar

import numpy as np
import openai
from loguru import logger
from pydantic import BaseModel, ValidationError

from concierge import tracing
from concierge.config import Settings, get_settings

Message = dict[str, str]

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# provider -> (.env variable holding the key, base URL; None = OpenAI default)
PROVIDERS: dict[str, tuple[str, str | None]] = {
    "openai": ("OPENAI_API_KEY", None),
    "gemini": ("GEMINI_API_KEY", GEMINI_BASE_URL),
    "openrouter": ("OPENROUTER_API_KEY", OPENROUTER_BASE_URL),
}
TRANSIENT_ERRORS: tuple[type[Exception], ...] = (
    openai.APITimeoutError,
    openai.APIConnectionError,
    openai.RateLimitError,
    openai.InternalServerError,
)


class LLMError(RuntimeError):
    """The LLM call failed after retries, or failed with a non-transient error."""


class LLMConfigError(LLMError):
    """Configuration problem, e.g. a missing API key."""


class LLMJSONError(LLMError):
    """The model did not return JSON matching the schema, even after the retry."""

    def __init__(self, message: str, raw: str, validation_error: str) -> None:
        super().__init__(message)
        self.raw = raw
        self.validation_error = validation_error


T = TypeVar("T", bound=BaseModel)

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S | re.I)
SCHEMA_HINT = "\n\nReply with ONLY a JSON object that matches this JSON schema:\n"
RETRY_MSG = (
    "Your previous reply was not valid for the required schema. Error: {error}. "
    "Reply again with ONLY valid JSON matching the schema."
)


def extract_json(text: str) -> str:
    """Pull the JSON out of a reply: strip code fences, else take the outermost {...} or [...]."""
    fenced = _FENCE.search(text)
    if fenced:
        text = fenced.group(1)
    text = text.strip()
    starts = [i for i in (text.find("{"), text.find("[")) if i != -1]
    if not starts:
        return text
    start = min(starts)
    end = text.rfind("}" if text[start] == "{" else "]")
    return text[start : end + 1] if end > start else text[start:]


def _with_schema_hint(messages: list[Message], schema: type[BaseModel]) -> list[Message]:
    hint = SCHEMA_HINT + json.dumps(schema.model_json_schema(), separators=(",", ":"))
    out = [dict(m) for m in messages]  # never mutate the caller's list
    if out and out[0]["role"] == "system":
        out[0]["content"] += hint
    else:
        out.insert(0, {"role": "system", "content": hint.strip()})
    return out


class LLMResponse(BaseModel):
    text: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    cost_usd: float | None


class UsageTracker:
    """Thread-safe running totals of tokens, cost and latency, overall and per call name."""

    _FIELDS = ("calls", "input_tokens", "output_tokens", "cost_usd", "latency_ms")

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._by_name: dict[str, dict[str, float]] = {}

    def record(self, name: str, r: LLMResponse) -> None:
        with self._lock:
            row = self._by_name.setdefault(name, dict.fromkeys(self._FIELDS, 0))
            row["calls"] += 1
            row["input_tokens"] += r.input_tokens
            row["output_tokens"] += r.output_tokens
            row["cost_usd"] += r.cost_usd or 0.0
            row["latency_ms"] += r.latency_ms

    def by_name(self) -> dict[str, dict[str, float]]:
        with self._lock:
            return {k: dict(v) for k, v in self._by_name.items()}

    def totals(self) -> dict[str, float]:
        with self._lock:
            out = dict.fromkeys(self._FIELDS, 0)
            for row in self._by_name.values():
                for f in self._FIELDS:
                    out[f] += row[f]
            return out

    def reset(self) -> None:
        with self._lock:
            self._by_name.clear()


usage_tracker = UsageTracker()


def api_key_for_provider(env: Any) -> tuple[Any, str]:
    """(key or None, name of the .env variable) for the configured LLM provider."""
    var, _ = PROVIDERS[env.llm_provider]
    return getattr(env, var.lower()), var


class LLMClient:
    def __init__(
        self,
        settings: Settings,
        sdk_client: Any | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.settings = settings
        self._sdk = sdk_client
        self._sleep = sleep

    # ----- SDK construction (lazy, so a missing key only fails on use) -----

    def _sdk_client(self) -> Any:
        if self._sdk is not None:
            return self._sdk
        env, llm = self.settings.env, self.settings.llm
        key, key_name = api_key_for_provider(env)
        base_url = PROVIDERS[env.llm_provider][1]
        if key is None:
            raise LLMConfigError(f"{key_name} is not set. Add it to .env (see .env.example).")
        self._sdk = openai.OpenAI(
            api_key=key.get_secret_value(), base_url=base_url, timeout=llm.timeout_s, max_retries=0
        )
        return self._sdk

    def _cost(self, model: str, input_tokens: int, output_tokens: int) -> float | None:
        price = self.settings.llm.pricing_usd_per_1m.get(model)
        if price is None:
            return None
        return (input_tokens * price.input + output_tokens * price.output) / 1_000_000

    # ----- public API -----

    def chat(
        self,
        messages: list[Message],
        *,
        name: str = "chat",
        model: str | None = None,
        temperature: float | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> LLMResponse:
        """One chat completion, traced as a LangFuse generation called `name`."""
        model = model or self.settings.env.llm_model
        temperature = self.settings.llm.temperature if temperature is None else temperature

        @tracing.observe(name=name, as_type="generation")
        def _generation(messages: list[Message]) -> LLMResponse:
            return self._call_with_retries(name, messages, model, temperature, response_format)

        return _generation(messages)

    def _call_with_retries(
        self,
        name: str,
        messages: list[Message],
        model: str,
        temperature: float,
        response_format: dict[str, Any] | None,
    ) -> LLMResponse:
        sdk = self._sdk_client()
        llm = self.settings.llm
        kwargs: dict[str, Any] = {"model": model, "messages": messages, "temperature": temperature}
        if response_format is not None:
            kwargs["response_format"] = response_format

        start = time.perf_counter()
        for attempt in range(llm.max_retries + 1):
            try:
                raw = sdk.chat.completions.create(**kwargs)
                break
            except TRANSIENT_ERRORS as err:
                if attempt == llm.max_retries:
                    raise LLMError(f"{name}: gave up after {attempt + 1} attempts: {err}") from err
                delay = llm.backoff_base_s * 2**attempt
                logger.warning("{}: transient error ({}), retry {} in {:.1f}s", name, type(err).__name__, attempt + 1, delay)
                self._sleep(delay)
            except openai.OpenAIError as err:
                raise LLMError(f"{name}: {type(err).__name__}: {err}") from err

        latency_ms = (time.perf_counter() - start) * 1000
        usage = getattr(raw, "usage", None)
        in_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
        out_tok = int(getattr(usage, "completion_tokens", 0) or 0)
        result = LLMResponse(
            text=raw.choices[0].message.content or "",
            model=model,
            input_tokens=in_tok,
            output_tokens=out_tok,
            latency_ms=latency_ms,
            cost_usd=self._cost(model, in_tok, out_tok),
        )
        usage_tracker.record(name, result)
        tracing.update_generation(
            model=model,
            usage={"input": in_tok, "output": out_tok},
            cost_usd=result.cost_usd,
            input=messages,
            output=result.text,
            metadata={"latency_ms": round(latency_ms, 1), "attempts": attempt + 1},
        )
        logger.debug("{}: model={} tokens={}/{} latency={:.0f}ms", name, model, in_tok, out_tok, latency_ms)
        return result

    def chat_json(
        self,
        messages: list[Message],
        schema: type[T],
        *,
        name: str = "chat_json",
        model: str | None = None,
        temperature: float | None = 0.0,
    ) -> T:
        """Chat in JSON mode and validate with pydantic; on invalid output retry once with the error.

        JSON mode returns an object, so list outputs must be wrapped in a model field.
        """
        convo = _with_schema_hint(messages, schema)
        attempts = 1 + self.settings.llm.json_validation_retries
        raw, error = "", ""
        for attempt in range(attempts):
            raw = self.chat(
                convo, name=name, model=model, temperature=temperature,
                response_format={"type": "json_object"},
            ).text
            try:
                return schema.model_validate_json(extract_json(raw))
            except (ValidationError, json.JSONDecodeError, ValueError) as err:
                error = str(err).splitlines()[0] if isinstance(err, json.JSONDecodeError) else str(err)
                logger.warning("{}: invalid JSON on attempt {}: {}", name, attempt + 1, error[:200])
                convo = convo + [
                    {"role": "assistant", "content": raw},
                    {"role": "user", "content": RETRY_MSG.format(error=error)},
                ]
        raise LLMJSONError(f"{name}: no valid {schema.__name__} after {attempts} attempts", raw, error)


_default_client: LLMClient | None = None
_default_lock = threading.Lock()


def get_client() -> LLMClient:
    """Lazy process-wide client built from `get_settings()`."""
    global _default_client
    with _default_lock:
        if _default_client is None:
            _default_client = LLMClient(get_settings())
        return _default_client


def chat(messages: list[Message], **kwargs: Any) -> LLMResponse:
    return get_client().chat(messages, **kwargs)


def chat_json(messages: list[Message], schema: type[T], **kwargs: Any) -> T:
    return get_client().chat_json(messages, schema, **kwargs)


# ---------------------------------------------------------------------------
# Text embeddings: one model for the whole project (CLAUDE.md §4)
# ---------------------------------------------------------------------------
#
# kind="query"   -> asymmetric search side (user message, search_text); gets embeddings.query_prefix
# kind="passage" -> stored content, and both sides of symmetric comparisons (fact vs fact, CAG)

EmbedKind = Literal["query", "passage"]

_embed_cache: "OrderedDict[str, np.ndarray]" = OrderedDict()
_embed_lock = threading.Lock()
_text_model: Any = None
_text_dim: int | None = None


def embedding_model_name() -> str:
    return get_settings().env.embed_model


def _load_text_model() -> Any:
    global _text_model
    if _text_model is None:
        env = get_settings().env
        if env.embed_provider == "fastembed":
            from fastembed import TextEmbedding

            logger.info("Loading embedding model {}", env.embed_model)
            _text_model = TextEmbedding(model_name=env.embed_model)
        else:
            if env.openai_api_key is None:
                raise LLMConfigError("OPENAI_API_KEY is not set but EMBED_PROVIDER=openai.")
            _text_model = openai.OpenAI(api_key=env.openai_api_key.get_secret_value(), max_retries=3)
    return _text_model


def embedding_dim() -> int:
    global _text_dim
    if _text_dim is None:
        env = get_settings().env
        if env.embed_provider == "fastembed":
            from fastembed import TextEmbedding

            _text_dim = int(TextEmbedding.get_embedding_size(env.embed_model))
        else:
            _text_dim = int(_embed_uncached(["dimension probe"]).shape[1])
    return _text_dim


def _embed_uncached(texts: list[str]) -> np.ndarray:
    """Embed texts as given (any query prefix is already applied). Returns float32 (n, dim)."""
    model = _load_text_model()
    if get_settings().env.embed_provider == "fastembed":
        batch = get_settings().embeddings.batch_size
        vecs = list(model.embed(texts, batch_size=batch))
    else:
        resp = model.embeddings.create(model=embedding_model_name(), input=texts)
        vecs = [d.embedding for d in resp.data]
    return np.asarray(vecs, dtype=np.float32)


def clear_embed_cache() -> None:
    with _embed_lock:
        _embed_cache.clear()


def _l2(vecs: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    return (vecs / np.where(norms == 0, 1.0, norms)).astype(np.float32)


def embed(texts: list[str], kind: EmbedKind = "passage") -> np.ndarray:
    """L2-normalised float32 vectors, shape (len(texts), dim). Repeated texts come from an LRU cache."""
    if kind not in ("query", "passage"):
        raise ValueError(f"kind must be 'query' or 'passage', got {kind!r}")
    settings = get_settings()
    if not texts:
        return np.zeros((0, embedding_dim()), dtype=np.float32)
    prefix = settings.embeddings.query_prefix if kind == "query" else ""
    model = settings.env.embed_model
    prepared = [prefix + t for t in texts]
    keys = [hashlib.sha256(f"{model}|{kind}|{t}".encode()).hexdigest() for t in prepared]

    with _embed_lock:
        found = {k: _embed_cache[k] for k in keys if k in _embed_cache}
        for k in found:
            _embed_cache.move_to_end(k)
    missing = [(k, t) for k, t in dict(zip(keys, prepared)).items() if k not in found]
    if missing:
        vecs = _embed_uncached([t for _, t in missing])
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        vecs = vecs / np.where(norms == 0, 1.0, norms)
        with _embed_lock:
            for (k, _), v in zip(missing, vecs):
                _embed_cache[k] = v
                found[k] = v
            while len(_embed_cache) > settings.embeddings.cache_size:
                _embed_cache.popitem(last=False)
    return np.stack([found[k] for k in keys]).astype(np.float32)


# ---------------------------------------------------------------------------
# CLIP image/text embeddings (one shared space, separate from the text model) and BM25 sparse vectors
# ---------------------------------------------------------------------------

_model_lock = threading.Lock()
_clip_image_model: Any = None
_clip_text_model: Any = None
_sparse_model: Any = None
_clip_dim: int | None = None


def _load_clip_image() -> Any:
    global _clip_image_model
    with _model_lock:
        if _clip_image_model is None:
            from fastembed import ImageEmbedding

            name = get_settings().env.clip_image_model
            logger.info("Loading CLIP image model {}", name)
            _clip_image_model = ImageEmbedding(model_name=name)
    return _clip_image_model


def _load_clip_text() -> Any:
    global _clip_text_model
    with _model_lock:
        if _clip_text_model is None:
            from fastembed import TextEmbedding

            name = get_settings().env.clip_text_model
            logger.info("Loading CLIP text model {}", name)
            _clip_text_model = TextEmbedding(model_name=name)
    return _clip_text_model


def _load_sparse() -> Any:
    global _sparse_model
    with _model_lock:
        if _sparse_model is None:
            from fastembed import SparseTextEmbedding

            name = get_settings().embeddings.sparse_model
            logger.info("Loading sparse model {}", name)
            _sparse_model = SparseTextEmbedding(model_name=name)
    return _sparse_model


def clip_dim() -> int:
    """Size of the CLIP vectors (512 for ViT-B-32); image and text sides always match."""
    global _clip_dim
    if _clip_dim is None:
        _clip_dim = int(embed_text_for_images(["dimension probe"]).shape[1])
    return _clip_dim


def embed_image(paths: list[Path]) -> np.ndarray:
    """CLIP vectors for image files, L2-normalised float32, shape (n, clip_dim())."""
    if not paths:
        return np.zeros((0, clip_dim()), dtype=np.float32)
    model = _load_clip_image()
    batch = get_settings().embeddings.batch_size
    vecs = np.asarray(list(model.embed([str(p) for p in paths], batch_size=batch)), dtype=np.float32)
    return _l2(vecs)


def embed_text_for_images(texts: list[str]) -> np.ndarray:
    """CLIP text-encoder vectors, for text-to-image search against `embed_image` vectors."""
    if not texts:
        return np.zeros((0, clip_dim()), dtype=np.float32)
    model = _load_clip_text()
    vecs = np.asarray(list(model.embed(texts, batch_size=get_settings().embeddings.batch_size)), dtype=np.float32)
    return _l2(vecs)


class SparseVec(BaseModel):
    indices: list[int]
    values: list[float]


def embed_sparse(texts: list[str], kind: EmbedKind) -> list[SparseVec]:
    """BM25 sparse vectors. `query` uses the query encoder (no term-frequency weighting), `passage` the document one.
    The IDF part is applied by Qdrant (`Modifier.IDF` on the collection)."""
    if kind not in ("query", "passage"):
        raise ValueError(f"kind must be 'query' or 'passage', got {kind!r}")
    if not texts:
        return []
    model = _load_sparse()
    raw = model.query_embed(texts) if kind == "query" else model.embed(texts,
                                                                       batch_size=get_settings().embeddings.batch_size)
    return [SparseVec(indices=[int(i) for i in r.indices.tolist()], values=[float(v) for v in r.values.tolist()])
            for r in raw]
