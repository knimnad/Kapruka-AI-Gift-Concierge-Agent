"""Shared fixtures. Unit tests never see real keys: every .env variable is removed first."""
from __future__ import annotations

import re

import pytest

from concierge import tracing
from concierge.config import PROJECT_ROOT, get_settings, load_settings

ENV_VARS = re.findall(r"^([A-Z_]+)=", (PROJECT_ROOT / ".env.example").read_text(), flags=re.M)
SETTINGS_YAML = PROJECT_ROOT / "config" / "settings.yaml"


@pytest.fixture(autouse=True)
def _isolated_env(monkeypatch, request):
    if request.node.get_closest_marker("live"):
        yield  # live tests use the real .env
        return
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    # Stop get_settings() from re-loading the real .env during unit tests.
    monkeypatch.setattr("concierge.config.load_dotenv", lambda *a, **k: False)
    get_settings.cache_clear()
    tracing.reset_breaker()
    yield
    get_settings.cache_clear()
    tracing.reset_breaker()


@pytest.fixture
def settings():
    return load_settings(SETTINGS_YAML, env={})


@pytest.fixture
def settings_with_key():
    return load_settings(SETTINGS_YAML, env={"OPENAI_API_KEY": "sk-test-key"})


@pytest.fixture
def enabled_tracing(monkeypatch):
    """Fake LangFuse keys and an unreachable host: tracing is 'on' but nothing reaches the network."""
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-test")
    monkeypatch.setenv("LANGFUSE_BASE_URL", "http://127.0.0.1:9")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
