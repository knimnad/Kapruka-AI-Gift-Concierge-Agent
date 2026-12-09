"""LangFuse tracing (SDK v4) with a silent no-op fallback.

Rules (CLAUDE.md §6 "Tracing with LangFuse"):
- If tracing is off or the keys are missing, every function here is a pass-through.
- If LangFuse errors (bad host, network down), the app keeps working: helpers swallow the
  error and log one warning per helper.
- Nothing here sends keys or raw .env values.

v4 API used: `langfuse.observe`, `langfuse.get_client`, `langfuse.propagate_attributes`,
`client.update_current_generation`, `client.score_current_trace`, `client.get_prompt`,
`client.get_trace_url`, `client.flush`.
"""
from __future__ import annotations

import contextlib
import contextvars
import time
from typing import Any, Callable, Iterator, Literal, TypeVar

from loguru import logger

from concierge.config import get_settings

F = TypeVar("F", bound=Callable[..., Any])

_warned: set[str] = set()

# Circuit breaker for *synchronous* LangFuse calls (prompt fetch, trace URL lookup).
# After one failure we skip remote calls for `tracing.remote_cooldown_s`, so an outage
# never adds seconds of blocking latency to every turn. Span export is already async.
# One breaker per kind of call, so a missing prompt (404) does not block the trace URL.
_now: Callable[[], float] = time.monotonic
_down_until: dict[str, float] = {}


def _remote_available(kind: str) -> bool:
    return _now() >= _down_until.get(kind, 0.0)


def _trip_breaker(kind: str) -> None:
    _down_until[kind] = _now() + get_settings().tracing.remote_cooldown_s


def reset_breaker() -> None:
    _down_until.clear()


def _warn_once(helper: str, err: Exception) -> None:
    if helper not in _warned:
        _warned.add(helper)
        logger.warning("LangFuse {} failed, continuing without it: {}", helper, err)


def is_enabled() -> bool:
    env = get_settings().env
    return bool(env.tracing_enabled and env.langfuse_public_key and env.langfuse_secret_key)


def _client() -> Any:
    from langfuse import get_client  # imported lazily: free when tracing is off

    return get_client()


def observe(name: str | None = None, *, as_type: Literal["span", "generation"] | None = None) -> Callable[[F], F]:
    """`@observe(...)` that becomes the identity decorator when tracing is off."""
    if not is_enabled():
        return lambda fn: fn
    try:
        from langfuse import observe as lf_observe

        return lf_observe(name=name, as_type=as_type)
    except Exception as err:  # pragma: no cover - only if the SDK import itself breaks
        _warn_once("observe", err)
        return lambda fn: fn


@contextlib.contextmanager
def trace_turn(
    *, session_id: str, user_id: str, tags: list[str] | None = None, name: str = "turn"
) -> Iterator[None]:
    """One LangFuse trace per user turn (CLAUDE.md §6).

    Opens a root span named `name` with session, user and tags attached, so every observed call
    inside the block (router, specialists, reflection…) nests under the same trace, and
    `get_trace_url()` works anywhere inside it. Errors from the app's own code are never swallowed;
    only LangFuse setup errors are.
    """
    stack = contextlib.ExitStack()
    if is_enabled():
        try:
            from langfuse import propagate_attributes

            stack.enter_context(
                propagate_attributes(session_id=session_id, user_id=user_id, tags=tags, trace_name=name)
            )
            stack.enter_context(_client().start_as_current_observation(name=name, as_type="span"))
        except Exception as err:
            _warn_once("trace_turn", err)
    with stack:
        yield


def update_generation(
    *,
    model: str,
    usage: dict[str, int],
    cost_usd: float | None,
    input: Any = None,
    output: Any = None,
    metadata: dict[str, Any] | None = None,
) -> None:
    if not is_enabled():
        return
    try:
        _client().update_current_generation(
            model=model,
            usage_details=usage,
            cost_details={"total": cost_usd} if cost_usd is not None else None,
            input=input,
            output=output,
            metadata=metadata,
        )
    except Exception as err:
        _warn_once("update_generation", err)


def submit_in_context(pool: Any, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """`pool.submit` that runs `fn` in a copy of the caller's context, so spans made in a worker thread nest
    under the current turn's trace (LangFuse / OpenTelemetry keep the current span in contextvars)."""
    ctx = contextvars.copy_context()
    return pool.submit(ctx.run, fn, *args, **kwargs)


def score_trace(name: str, value: float) -> None:
    if not is_enabled():
        return
    try:
        _client().score_current_trace(name=name, value=value)
    except Exception as err:
        _warn_once("score_trace", err)


def get_trace_url() -> str | None:
    """URL of the current trace. Call it inside `trace_turn` or an observed function."""
    if not is_enabled() or not _remote_available("trace_url"):
        return None
    try:
        return _client().get_trace_url()
    except Exception as err:
        _trip_breaker("trace_url")
        _warn_once("get_trace_url", err)
        return None


def fetch_prompt(name: str, fallback: str) -> str:
    """Prompt text from LangFuse prompt management, or the local fallback.

    Fails fast (no SDK retries, short timeout) and trips the circuit breaker on failure, so a
    LangFuse outage costs at most one short timeout per cooldown window, not one per prompt.
    """
    if not is_enabled() or not _remote_available("prompt"):
        return fallback
    try:
        prompt = _client().get_prompt(
            name,
            fallback=fallback,
            max_retries=0,
            fetch_timeout_seconds=get_settings().tracing.prompt_fetch_timeout_s,
        )
        if getattr(prompt, "is_fallback", False):
            _trip_breaker("prompt")  # the SDK hid the failure (or 404) and handed back our fallback
        return prompt.compile()
    except Exception as err:
        _trip_breaker("prompt")
        _warn_once("fetch_prompt", err)
        return fallback


def flush() -> None:
    if not is_enabled():
        return
    try:
        _client().flush()
    except Exception as err:
        _warn_once("flush", err)
