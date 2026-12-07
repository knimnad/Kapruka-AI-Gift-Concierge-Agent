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
from typing import Any, Callable, ContextManager, Literal, TypeVar

from loguru import logger

from concierge.config import get_settings

F = TypeVar("F", bound=Callable[..., Any])

_warned: set[str] = set()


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


def trace_turn(*, session_id: str, user_id: str, tags: list[str] | None = None) -> ContextManager[Any]:
    """Attach session, user and tags to every observation created inside the block."""
    if not is_enabled():
        return contextlib.nullcontext()
    try:
        from langfuse import propagate_attributes

        return propagate_attributes(session_id=session_id, user_id=user_id, tags=tags)
    except Exception as err:
        _warn_once("trace_turn", err)
        return contextlib.nullcontext()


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


def score_trace(name: str, value: float) -> None:
    if not is_enabled():
        return
    try:
        _client().score_current_trace(name=name, value=value)
    except Exception as err:
        _warn_once("score_trace", err)


def get_trace_url() -> str | None:
    if not is_enabled():
        return None
    try:
        return _client().get_trace_url()
    except Exception as err:
        _warn_once("get_trace_url", err)
        return None


def fetch_prompt(name: str, fallback: str) -> str:
    """Prompt text from LangFuse prompt management, or the local fallback."""
    if not is_enabled():
        return fallback
    try:
        return _client().get_prompt(name, fallback=fallback).compile()
    except Exception as err:
        _warn_once("fetch_prompt", err)
        return fallback


def flush() -> None:
    if not is_enabled():
        return
    try:
        _client().flush()
    except Exception as err:
        _warn_once("flush", err)
