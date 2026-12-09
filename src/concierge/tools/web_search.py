"""Tavily web search for the FAQ path only (CLAUDE.md §6 FAQ CRAG). Never used for products.

Only kapruka.com results are kept (any other host is dropped). Calls are limited by `tavily.max_calls_per_day`,
counted in a small JSON file per Asia/Colombo day. A missing key, the limit, or a Tavily error all give `[]`
with `last_reason` set, so the FAQ agent can say the answer may be incomplete.
"""
from __future__ import annotations

import json
import threading
from collections.abc import Callable
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from loguru import logger

from concierge import tracing
from concierge.agents.types import WebHit
from concierge.config import PROJECT_ROOT, get_settings
from concierge.crawler.store import write_json_atomic
from concierge.tools.cag_cache import is_kapruka_url

_LOCK = threading.Lock()


def _colombo_today() -> date:
    return datetime.now(ZoneInfo("Asia/Colombo")).date()


def _default_factory(api_key: str):
    from tavily import TavilyClient
    return TavilyClient(api_key=api_key)


class TavilySearch:
    def __init__(self, api_key: str | None, *, client_factory: Callable = _default_factory,
                 usage_path: Path | None = None, today_fn: Callable[[], date] = _colombo_today) -> None:
        self._key = api_key or ""
        self.client_factory, self.today_fn = client_factory, today_fn
        self.usage_path = usage_path or PROJECT_ROOT / get_settings().tavily.usage_path
        self._client = None
        self.last_reason: str | None = None

    @classmethod
    def default(cls) -> "TavilySearch":
        key = get_settings().env.tavily_api_key
        return cls(key.get_secret_value() if key else None)

    def _read(self) -> dict:
        try:
            data = json.loads(self.usage_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("date") == self.today_fn().isoformat():
                return {"date": data["date"], "calls": int(data.get("calls", 0))}
        except (OSError, ValueError, TypeError):
            pass
        return {"date": self.today_fn().isoformat(), "calls": 0}

    def calls_today(self) -> int:
        return self._read()["calls"]

    @tracing.observe(name="web_search")
    def search(self, query: str) -> list[WebHit]:
        self.last_reason = None
        if not self._key:
            self.last_reason = "no Tavily key"
            return []
        cfg = get_settings().tavily
        with _LOCK:
            usage = self._read()
            if usage["calls"] >= cfg.max_calls_per_day:
                self.last_reason = "daily limit reached"
                return []
            try:
                if self._client is None:
                    self._client = self.client_factory(self._key)
                res = self._client.search(query, include_domains=["kapruka.com"], max_results=cfg.max_results)
            except Exception as exc:  # network, quota or key errors: treated like the daily limit
                logger.warning("Tavily search failed: {}", type(exc).__name__)
                self.last_reason = "web search failed"
                return []
            usage["calls"] += 1
            write_json_atomic(self.usage_path, usage)
        hits = []
        for r in (res or {}).get("results", []):
            url = r.get("url") or ""
            if not is_kapruka_url(url):
                continue
            hits.append(WebHit(url=url, title=r.get("title") or "", content=r.get("content") or "",
                               score=float(r.get("score") or 0.0)))
        return hits
