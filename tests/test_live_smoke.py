"""Live checks against the real provider. Run explicitly: pytest -m live"""
import pytest

from concierge.config import get_settings

pytestmark = pytest.mark.live


def test_live_chat_returns_text():
    get_settings.cache_clear()
    if get_settings().env.openai_api_key is None:
        pytest.skip("OPENAI_API_KEY not set")
    from concierge.llm.client import LLMClient

    r = LLMClient(get_settings()).chat([{"role": "user", "content": "Reply with the word: ok"}], name="live_test")
    assert r.text.strip() and r.input_tokens > 0
