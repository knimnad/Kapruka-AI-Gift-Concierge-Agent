"""Offline stand-ins for the network: FakeTransport serves pages from a dict."""
from __future__ import annotations

from typing import Any

from concierge.crawler.fetch import PoliteFetcher, TransportError
from concierge.crawler.robots import RobotsRules
from concierge.crawler.scope import CrawlScope


class FakeTransport:
    """`pages[url]` is the body (str/bytes), an int (HTTP error status), an Exception (raised),
    or a list of those (one per call, the last one repeats)."""

    def __init__(self, pages: dict[str, Any]):
        self.pages = dict(pages)
        self.calls: list[str] = []
        self.started = self.closed = False

    async def start(self) -> None:
        self.started = True

    async def close(self) -> None:
        self.closed = True

    def _next(self, url: str) -> Any:
        self.calls.append(url)
        if url not in self.pages:
            raise TransportError(404)
        value = self.pages[url]
        if isinstance(value, list):
            value = value.pop(0) if len(value) > 1 else value[0]
        if isinstance(value, BaseException):
            raise value
        if isinstance(value, int):
            raise TransportError(value)
        return value

    async def fetch_text(self, url: str, timeout_s: float) -> str:
        v = self._next(url)
        return v.decode("utf-8") if isinstance(v, bytes) else v

    async def fetch_bytes(self, url: str, timeout_s: float) -> bytes:
        v = self._next(url)
        return v.encode("utf-8") if isinstance(v, str) else v

    async def render_html(self, url: str, timeout_s: float, wait_selector: str | None, scroll: bool) -> str:
        return await self.fetch_text(url, timeout_s)


async def no_sleep(_seconds: float) -> None:
    return None


def fake_fetcher(pages: dict[str, Any], scope: CrawlScope, robots: RobotsRules | None = None) -> PoliteFetcher:
    return PoliteFetcher(scope, robots, transport=FakeTransport(pages), sleep=no_sleep, rng=lambda: 0.0)
