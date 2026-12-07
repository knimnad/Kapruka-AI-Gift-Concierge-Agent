"""Live checks against the real provider. Run explicitly: pytest -m live"""
import pytest

from concierge.config import get_settings

pytestmark = pytest.mark.live


def test_live_chat_returns_text():
    get_settings.cache_clear()
    from concierge.llm.client import LLMClient, api_key_for_provider

    key, var = api_key_for_provider(get_settings().env)
    if key is None:
        pytest.skip(f"{var} not set")

    r = LLMClient(get_settings()).chat([{"role": "user", "content": "Reply with the word: ok"}], name="live_test")
    assert r.text.strip() and r.input_tokens > 0
