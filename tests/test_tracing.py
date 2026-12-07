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


# ---- Final review fixes ----

def test_trace_url_available_inside_trace_turn(monkeypatch, enabled_tracing):
    """Review #1: one root span per turn, so the trace URL exists anywhere inside the block."""
    import langfuse

    monkeypatch.setattr(langfuse.Langfuse, "_get_project_id", lambda self: "PROJ")
    with tracing.trace_turn(session_id="s", user_id="u", name="turn"):
        url = tracing.get_trace_url()
    assert url is not None and "/project/PROJ/traces/" in url


def test_observed_calls_in_a_turn_share_one_trace(enabled_tracing):
    """Review #1: chat() calls inside one turn must not become separate root traces."""
    seen = []

    @tracing.observe(name="inner", as_type="generation")
    def inner():
        seen.append(tracing._client().get_current_trace_id())

    with tracing.trace_turn(session_id="s", user_id="u"):
        outer = tracing._client().get_current_trace_id()
        inner()
        inner()
    assert outer is not None and seen == [outer, outer]


def test_trace_turn_does_not_swallow_app_errors(enabled_tracing):
    import pytest

    with pytest.raises(ZeroDivisionError):
        with tracing.trace_turn(session_id="s", user_id="u"):
            1 / 0


class _FakePromptClient:
    def __init__(self, text, is_fallback):
        self._text, self.is_fallback = text, is_fallback

    def compile(self):
        return self._text


class _FakeLF:
    def __init__(self, remote_ok):
        self.remote_ok, self.calls = remote_ok, []

    def get_prompt(self, name, **kw):
        self.calls.append(kw)
        if self.remote_ok:
            return _FakePromptClient("REMOTE", is_fallback=False)
        return _FakePromptClient(kw["fallback"], is_fallback=True)


def test_fetch_prompt_fails_fast(monkeypatch, enabled_tracing):
    """Review #2: no SDK retries and a short timeout on prompt fetches."""
    lf = _FakeLF(remote_ok=True)
    monkeypatch.setattr(tracing, "_client", lambda: lf)
    assert tracing.fetch_prompt("kapruka-x", fallback="LOCAL") == "REMOTE"
    assert lf.calls[0]["max_retries"] == 0
    assert lf.calls[0]["fetch_timeout_seconds"] == get_settings().tracing.prompt_fetch_timeout_s


def test_fetch_prompt_circuit_breaker(monkeypatch, enabled_tracing):
    """Review #2: after a failed fetch, skip remote calls for remote_cooldown_s, then try again."""
    lf = _FakeLF(remote_ok=False)
    now = [1000.0]
    monkeypatch.setattr(tracing, "_client", lambda: lf)
    monkeypatch.setattr(tracing, "_now", lambda: now[0])
    assert tracing.fetch_prompt("kapruka-x", fallback="LOCAL") == "LOCAL"
    assert tracing.fetch_prompt("kapruka-y", fallback="LOCAL2") == "LOCAL2"
    assert len(lf.calls) == 1  # second call skipped the network
    now[0] += get_settings().tracing.remote_cooldown_s + 1
    tracing.fetch_prompt("kapruka-x", fallback="LOCAL")
    assert len(lf.calls) == 2  # cooldown over: tries again


def test_get_trace_url_respects_circuit_breaker(monkeypatch, enabled_tracing):
    calls = []

    class Down:
        def get_trace_url(self):
            calls.append(1)
            raise RuntimeError("down")

    monkeypatch.setattr(tracing, "_client", lambda: Down())
    monkeypatch.setattr(tracing, "_now", lambda: 5000.0)
    assert tracing.get_trace_url() is None and tracing.get_trace_url() is None
    assert len(calls) == 1


def test_prompt_fallback_does_not_block_trace_url(monkeypatch, enabled_tracing):
    """A missing prompt (404) only pauses prompt fetches; the trace URL must still be fetched."""
    class LF(_FakeLF):
        def get_trace_url(self):
            return "https://lf/project/P/traces/abc"

    lf = LF(remote_ok=False)  # prompt not uploaded -> SDK returns our fallback
    monkeypatch.setattr(tracing, "_client", lambda: lf)
    assert tracing.fetch_prompt("kapruka-x", fallback="LOCAL") == "LOCAL"
    assert tracing.get_trace_url() == "https://lf/project/P/traces/abc"
