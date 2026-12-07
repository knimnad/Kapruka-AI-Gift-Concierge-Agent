from concierge import tracing
from concierge.config import get_settings


def test_disabled_without_keys():
    assert tracing.is_enabled() is False


def test_disabled_when_flag_off_even_with_keys(monkeypatch, enabled_tracing):
    monkeypatch.setenv("TRACING_ENABLED", "false")
    get_settings.cache_clear()
    assert tracing.is_enabled() is False


def test_enabled_with_keys(enabled_tracing):
    assert tracing.is_enabled() is True


def test_observe_is_identity_when_disabled():
    def f(x):
        return x + 1
    assert tracing.observe(name="t")(f) is f


def test_observe_wraps_when_enabled(enabled_tracing):
    def f(x):
        return x + 1
    wrapped = tracing.observe(name="t", as_type="generation")(f)
    assert wrapped is not f


def test_trace_turn_noop_when_disabled():
    with tracing.trace_turn(session_id="s", user_id="u", tags=["x"]):
        pass


def test_fetch_prompt_returns_fallback_when_disabled():
    assert tracing.fetch_prompt("kapruka-router-system", fallback="LOCAL") == "LOCAL"


def test_helpers_are_noops_when_disabled():
    tracing.update_generation(model="m", usage={"input": 1, "output": 1}, cost_usd=0.0)
    tracing.score_trace("reflection_pass", 1)
    assert tracing.get_trace_url() is None
    tracing.flush()


def test_helpers_swallow_langfuse_errors(monkeypatch, enabled_tracing):
    class Boom:
        def __getattr__(self, n):
            raise RuntimeError("langfuse down")

    monkeypatch.setattr(tracing, "_client", lambda: Boom())
    tracing.update_generation(model="m", usage={"input": 1, "output": 1}, cost_usd=0.0)
    tracing.score_trace("reflection_pass", 1)
    assert tracing.fetch_prompt("p", fallback="F") == "F"
    assert tracing.get_trace_url() is None
    with tracing.trace_turn(session_id="s", user_id="u"):
        pass
    tracing.flush()  # none of these raise
