"""Tavily web search: kapruka.com only, daily limit, never crashes (Review Focus 4). No network."""
from __future__ import annotations

import json
from datetime import date

from concierge.config import get_settings
from concierge.tools.web_search import TavilySearch

RESULTS = {"results": [
    {"url": "https://www.kapruka.com/shop/faq", "title": "FAQ", "content": "Returns within 7 days", "score": 0.9},
    {"url": "https://evil.example.com/kapruka.com", "title": "x", "content": "y", "score": 0.8},
    {"url": "https://kapruka.com.evil.net/faq", "title": "x", "content": "y", "score": 0.7},
    {"url": "https://kapruka.com/about", "title": "About", "content": "About us", "score": 0.6},
]}


class FakeClient:
    made = 0

    def __init__(self, api_key=None, raise_=False):
        FakeClient.made += 1
        self.raise_, self.kwargs = raise_, None

    def search(self, query, **kwargs):
        self.kwargs = kwargs
        if self.raise_:
            raise RuntimeError("tavily down")
        return RESULTS


def make(tmp_path, today=date(2026, 12, 9), key="k", raise_=False):
    day = [today]
    t = TavilySearch(key, client_factory=lambda api_key: FakeClient(api_key, raise_), usage_path=tmp_path / "u.json",
                     today_fn=lambda: day[0])
    return t, day


def test_domain_filter_and_request(tmp_path):
    t, _ = make(tmp_path)
    hits = t.search("return policy")
    assert [h.url for h in hits] == ["https://www.kapruka.com/shop/faq", "https://kapruka.com/about"]
    assert t._client.kwargs["include_domains"] == ["kapruka.com"]
    assert t._client.kwargs["max_results"] == get_settings().tavily.max_results


def test_counter_limit_and_reset(tmp_path):
    t, day = make(tmp_path)
    limit = get_settings().tavily.max_calls_per_day
    for _ in range(limit):
        assert t.search("q")
    assert t.calls_today() == limit
    assert t.search("q") == [] and t.last_reason == "daily limit reached"
    assert t.calls_today() == limit
    day[0] = date(2026, 12, 10)
    assert t.calls_today() == 0 and t.search("q")
    assert json.loads((tmp_path / "u.json").read_text()) == {"date": "2026-12-10", "calls": 1}


def test_raising_client_returns_empty_and_does_not_count(tmp_path):
    t, _ = make(tmp_path, raise_=True)
    assert t.search("q") == [] and t.calls_today() == 0 and t.last_reason


def test_empty_key_never_builds_client(tmp_path):
    FakeClient.made = 0
    for key in (None, ""):
        t, _ = make(tmp_path, key=key)
        assert t.search("q") == [] and t.last_reason == "no Tavily key"
    assert FakeClient.made == 0


def test_corrupt_counter_file_is_reset(tmp_path):
    (tmp_path / "u.json").write_text("{bad")
    t, _ = make(tmp_path)
    assert t.calls_today() == 0
