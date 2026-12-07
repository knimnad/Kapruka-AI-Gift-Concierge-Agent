"""Provider-agnostic LLM client: chat(), chat_json(), embed().

- One code path for OpenAI and Gemini: Gemini is reached through its OpenAI-compatible endpoint.
- Our own retry loop (exponential backoff) on transient errors; the SDK's retries are off.
- Every call records tokens, latency and cost in `usage_tracker` and in the LangFuse generation.
- Missing keys fail on the first call, never on import, so tests and notebooks always import.
"""
from __future__ import annotations

import threading
import time
from typing import Any, Callable

import openai
from loguru import logger
from pydantic import BaseModel

from concierge import tracing
from concierge.config import Settings, get_settings

Message = dict[str, str]

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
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
        if env.llm_provider == "openai":
            key, key_name, base_url = env.openai_api_key, "OPENAI_API_KEY", None
        else:
            key, key_name, base_url = env.gemini_api_key, "GEMINI_API_KEY", GEMINI_BASE_URL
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
