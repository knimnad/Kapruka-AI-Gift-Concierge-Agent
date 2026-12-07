import openai
import pytest

from concierge import tracing
from concierge.config import load_settings
from concierge.llm.client import LLMClient, LLMConfigError, LLMError, usage_tracker
from tests.conftest import SETTINGS_YAML
from tests.fakes import MSG, FakeSDK, dummy_req, dummy_resp


def test_chat_returns_text_and_usage(settings):
    c = LLMClient(settings, sdk_client=FakeSDK(["hello"], usage=(10, 5)))
    r = c.chat([{"role": "user", "content": "hi"}])
    assert r.text == "hello" and r.input_tokens == 10 and r.output_tokens == 5
    assert r.model == "gpt-4o-mini"
    assert r.cost_usd == pytest.approx(10 * 0.15e-6 + 5 * 0.60e-6)
    assert r.latency_ms >= 0


def test_unknown_model_has_no_cost(settings):
    r = LLMClient(settings, sdk_client=FakeSDK(["x"])).chat(MSG, model="some-new-model")
    assert r.cost_usd is None


def test_retries_transient_then_succeeds(settings):
    sdk = FakeSDK([openai.APITimeoutError(request=dummy_req()), "ok"])
    sleeps: list[float] = []
    r = LLMClient(settings, sdk_client=sdk, sleep=sleeps.append).chat(MSG)
    assert r.text == "ok" and sleeps == [1.0]


def test_backoff_doubles(settings):
    sdk = FakeSDK([openai.APIConnectionError(request=dummy_req())] * 3 + ["ok"])
    sleeps: list[float] = []
    LLMClient(settings, sdk_client=sdk, sleep=sleeps.append).chat(MSG)
    assert sleeps == [1.0, 2.0, 4.0]


def test_gives_up_after_max_retries(settings):
    sdk = FakeSDK([openai.APITimeoutError(request=dummy_req())] * 4)
    with pytest.raises(LLMError):
        LLMClient(settings, sdk_client=sdk, sleep=lambda s: None).chat(MSG)
    assert sdk.calls == 4  # 1 + max_retries(3)


def test_non_transient_error_not_retried(settings):
    sdk = FakeSDK([openai.BadRequestError("bad", response=dummy_resp(400), body=None)])
    with pytest.raises(LLMError):
        LLMClient(settings, sdk_client=sdk, sleep=lambda s: None).chat(MSG)
    assert sdk.calls == 1


def test_missing_api_key_raises_on_call_not_import(settings):
    import concierge.llm.client as m  # import must succeed

    with pytest.raises(LLMConfigError, match="OPENAI_API_KEY"):
        m.LLMClient(settings).chat(MSG)


def test_gemini_needs_gemini_key():
    s = load_settings(SETTINGS_YAML, env={"LLM_PROVIDER": "gemini", "LLM_MODEL": "gemini-2.0-flash"})
    with pytest.raises(LLMConfigError, match="GEMINI_API_KEY"):
        LLMClient(s).chat(MSG)


def test_usage_tracker_accumulates(settings):
    c = LLMClient(settings, sdk_client=FakeSDK(["a", "b"], usage=(10, 5)))
    usage_tracker.reset()
    c.chat(MSG, name="router")
    c.chat(MSG, name="router")
    assert usage_tracker.totals()["calls"] == 2
    assert usage_tracker.by_name()["router"]["input_tokens"] == 20


def test_generation_metadata_has_no_secrets(settings_with_key, monkeypatch):
    seen: dict = {}
    monkeypatch.setattr(tracing, "update_generation", lambda **kw: seen.update(kw))
    LLMClient(settings_with_key, sdk_client=FakeSDK(["x"])).chat(MSG)
    assert seen["model"] == "gpt-4o-mini" and seen["usage"] == {"input": 10, "output": 5}
    assert "sk-test" not in repr(seen)


def test_openrouter_needs_openrouter_key():
    s = load_settings(SETTINGS_YAML, env={"LLM_PROVIDER": "openrouter", "LLM_MODEL": "openai/gpt-4o-mini"})
    with pytest.raises(LLMConfigError, match="OPENROUTER_API_KEY"):
        LLMClient(s).chat(MSG)


def test_openrouter_uses_openrouter_base_url():
    s = load_settings(SETTINGS_YAML, env={"LLM_PROVIDER": "openrouter", "LLM_MODEL": "openai/gpt-4o-mini",
                                          "OPENROUTER_API_KEY": "sk-or-test"})
    sdk = LLMClient(s)._sdk_client()
    assert str(sdk.base_url).startswith("https://openrouter.ai/api/v1")


def test_openrouter_model_has_price(settings):
    s = load_settings(SETTINGS_YAML, env={"LLM_PROVIDER": "openrouter", "LLM_MODEL": "openai/gpt-4o-mini"})
    r = LLMClient(s, sdk_client=FakeSDK(["x"], usage=(10, 5))).chat(MSG)
    assert r.cost_usd == pytest.approx(10 * 0.15e-6 + 5 * 0.60e-6)


def test_api_key_for_provider_names_the_variable():
    from concierge.llm.client import api_key_for_provider

    s = load_settings(SETTINGS_YAML, env={"LLM_PROVIDER": "openrouter", "OPENROUTER_API_KEY": "sk-or-1"})
    key, var = api_key_for_provider(s.env)
    assert var == "OPENROUTER_API_KEY" and key.get_secret_value() == "sk-or-1"
