"""PoliteFetcher: the only crawler code that talks to the network.

Every request goes through the same rules (CLAUDE.md §7 Phase 1, "Robustness"):
- robots.txt is checked first (for URLs on the robots file's own host); a disallowed URL is never fetched,
- a polite delay per host (`delay_s` + random jitter for www.kapruka.com, `image_delay_s` for other hosts),
- retries with backoff (1 s, 2 s, 4 s … or the server's Retry-After) on 429, 5xx, timeouts and
  connection errors; other 4xx fail at once,
- a timeout on every request.

The real transport is Playwright: a headless Chromium page for HTML pages (`render_html`) and the
browser context's APIRequestContext for plain files (`fetch_text` / `fetch_bytes`).
Tests pass a fake transport instead.
"""
from __future__ import annotations

import asyncio
import random
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Protocol
from urllib.parse import urlsplit

from loguru import logger

from concierge.crawler.robots import RobotsRules
from concierge.crawler.scope import CrawlScope

TRANSIENT_STATUS = {429, 500, 502, 503, 504, 520, 522, 524}
RATE_LIMIT_BACKOFF_S = 30.0  # wait 30 s, 60 s, 90 s after a 429 without Retry-After


class TransportError(Exception):
    """Raised by a transport for an HTTP error status."""

    def __init__(self, status: int | None, retry_after: float | None = None, reason: str = ""):
        super().__init__(f"HTTP {status} {reason}".strip())
        self.status = status
        self.retry_after = retry_after
        self.reason = reason


class FetchError(Exception):
    def __init__(self, url: str, status: int | None, reason: str):
        super().__init__(f"{url}: {reason}")
        self.url = url
        self.status = status
        self.reason = reason


class Disallowed(FetchError):
    pass


class Transport(Protocol):
    async def start(self) -> None: ...
    async def close(self) -> None: ...
    async def fetch_text(self, url: str, timeout_s: float) -> str: ...
    async def fetch_bytes(self, url: str, timeout_s: float) -> bytes: ...
    async def render_html(self, url: str, timeout_s: float, wait_selector: str | None, scroll: bool) -> str: ...


@dataclass
class FetchStats:
    attempted: int = 0
    succeeded: int = 0
    failed: int = 0
    retries: int = 0
    by_status: Counter = field(default_factory=Counter)

    def as_dict(self) -> dict[str, Any]:
        return {
            "attempted": self.attempted,
            "succeeded": self.succeeded,
            "failed": self.failed,
            "retries": self.retries,
            "by_status": {str(k): v for k, v in sorted(self.by_status.items(), key=lambda kv: str(kv[0]))},
        }


def _is_transient(err: BaseException) -> bool:
    if isinstance(err, TransportError):
        return err.status in TRANSIENT_STATUS
    return isinstance(err, (TimeoutError, asyncio.TimeoutError, ConnectionError, OSError))


class PoliteFetcher:
    def __init__(
        self,
        scope: CrawlScope,
        robots: RobotsRules | None = None,
        *,
        transport: Transport | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        clock: Callable[[], float] = time.monotonic,
        rng: Callable[[], float] = random.random,
    ):
        self.scope = scope
        self.robots = robots  # set after discover() has read robots.txt
        self.transport: Transport = transport or PlaywrightTransport(scope)
        self.stats = FetchStats()
        self._sleep, self._clock, self._rng = sleep, clock, rng
        self._last: dict[str, float] = {}
        self._base_host = urlsplit(scope.base_url).netloc

    async def __aenter__(self) -> "PoliteFetcher":
        await self.transport.start()
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.transport.close()

    # ---------- public API ----------

    async def fetch_text(self, url: str) -> str:
        return await self._request(url, lambda: self.transport.fetch_text(url, self.scope.timeout_s))

    async def fetch_bytes(self, url: str) -> bytes:
        return await self._request(url, lambda: self.transport.fetch_bytes(url, self.scope.timeout_s))

    async def render_html(self, url: str, *, wait_selector: str | None = None, scroll: bool = False) -> str:
        return await self._request(
            url, lambda: self.transport.render_html(url, self.scope.timeout_s, wait_selector, scroll)
        )

    # ---------- politeness ----------

    def _allowed(self, url: str) -> bool:
        if self.robots is None or urlsplit(url).netloc != self._base_host:
            return True
        return self.robots.allowed(url)

    async def _wait_turn(self, host: str) -> None:
        if host == self._base_host:
            gap = self.scope.delay_s + self.scope.jitter_s * self._rng()
        else:
            gap = self.scope.image_delay_s
        last = self._last.get(host)
        if last is not None:
            wait = gap - (self._clock() - last)
            if wait > 0:
                await self._sleep(wait)

    async def _request(self, url: str, call: Callable[[], Awaitable[Any]]) -> Any:
        if not self._allowed(url):
            raise Disallowed(url, None, "disallowed by robots.txt")
        host = urlsplit(url).netloc
        self.stats.attempted += 1
        for attempt in range(self.scope.max_retries + 1):
            await self._wait_turn(host)
            try:
                result = await call()
            except Exception as err:  # noqa: BLE001 - every failure is classified below
                self._last[host] = self._clock()
                status = getattr(err, "status", None)
                if status is not None:
                    self.stats.by_status[status] += 1
                if not _is_transient(err) or attempt == self.scope.max_retries:
                    self.stats.failed += 1
                    raise FetchError(url, status, str(err) or type(err).__name__) from err
                backoff = 2.0**attempt
                retry_after = getattr(err, "retry_after", None)
                if retry_after:
                    backoff = max(backoff, float(retry_after))
                elif status == 429:  # "too many requests" with no Retry-After: back off for real
                    backoff = max(backoff, RATE_LIMIT_BACKOFF_S * (attempt + 1))
                self.stats.retries += 1
                logger.debug("retry {} for {} in {:.0f}s ({})", attempt + 1, url, backoff, err)
                await self._sleep(backoff)
                continue
            self._last[host] = self._clock()
            self.stats.succeeded += 1
            self.stats.by_status[200] += 1
            return result
        raise AssertionError("unreachable")  # pragma: no cover


# ---------- the real transport ----------

def _retry_after(headers: dict[str, str]) -> float | None:
    value = headers.get("retry-after")
    try:
        return float(value) if value else None
    except ValueError:
        return None


BLOCKED_TYPES = {"image", "font", "media", "stylesheet"}


def should_block(resource_type: str, url: str) -> bool:
    """A page load needs only Kapruka's document, scripts and data calls. Pictures, fonts, styles and
    other sites (analytics, ads) are blocked: less load on Kapruka (fewer 429s) and no tracking."""
    if resource_type in BLOCKED_TYPES:
        return True
    host = urlsplit(url).netloc.lower()
    return not (host == "kapruka.com" or host.endswith(".kapruka.com"))


class PlaywrightTransport:
    """Headless Chromium. Only Kapruka's HTML, scripts and data calls are loaded (see should_block)."""

    def __init__(self, scope: CrawlScope):
        self.scope = scope
        self._pw: Any = None
        self._browser: Any = None
        self._context: Any = None
        self._page: Any = None

    async def start(self) -> None:
        from playwright.async_api import async_playwright

        self._pw = await async_playwright().start()
        self._browser = await self._pw.chromium.launch(headless=True)
        self._context = await self._browser.new_context(user_agent=self.scope.user_agent, locale="en-US")
        self._page = await self._context.new_page()

        async def block(route: Any) -> None:
            if should_block(route.request.resource_type, route.request.url):
                await route.abort()
            else:
                await route.continue_()

        await self._page.route("**/*", block)

    async def close(self) -> None:
        for closer in (self._context, self._browser):
            if closer is not None:
                try:
                    await closer.close()
                except Exception:  # noqa: BLE001 - closing must never fail the crawl
                    pass
        if self._pw is not None:
            await self._pw.stop()

    async def _get(self, url: str, timeout_s: float) -> Any:
        from playwright.async_api import Error as PWError

        try:
            resp = await self._context.request.get(url, timeout=timeout_s * 1000)
        except PWError as err:
            raise _map_playwright_error(err) from err
        if resp.status >= 400:
            raise TransportError(resp.status, _retry_after(resp.headers), resp.status_text)
        return resp

    async def fetch_text(self, url: str, timeout_s: float) -> str:
        return await (await self._get(url, timeout_s)).text()

    async def fetch_bytes(self, url: str, timeout_s: float) -> bytes:
        return await (await self._get(url, timeout_s)).body()

    async def render_html(self, url: str, timeout_s: float, wait_selector: str | None, scroll: bool) -> str:
        from playwright.async_api import Error as PWError
        from playwright.async_api import TimeoutError as PWTimeout

        try:
            resp = await self._page.goto(url, wait_until="domcontentloaded", timeout=timeout_s * 1000)
        except PWError as err:
            raise _map_playwright_error(err) from err
        if resp is not None and resp.status >= 400:
            raise TransportError(resp.status, _retry_after(resp.headers), resp.status_text)
        if wait_selector:
            try:
                await self._page.wait_for_selector(wait_selector, timeout=10_000)
            except PWTimeout:
                pass  # a page without that element (e.g. an empty listing) is still a valid page
        if scroll:
            await self._page.mouse.wheel(0, 20_000)
            await self._page.wait_for_timeout(800)
        return await self._page.content()


def _map_playwright_error(err: Exception) -> Exception:
    """Playwright errors → TimeoutError / ConnectionError, so the retry rules apply."""
    name = type(err).__name__
    msg = str(err)
    if name == "TimeoutError" or "Timeout" in msg:
        return TimeoutError(msg.splitlines()[0])
    if "net::" in msg or "ECONN" in msg or "socket" in msg.lower():
        return ConnectionError(msg.splitlines()[0])
    return TransportError(None, reason=msg.splitlines()[0])
