import asyncio

import pytest

from concierge.crawler.fetch import Disallowed, FetchError, PoliteFetcher, TransportError
from concierge.crawler.robots import RobotsRules

from .conftest import BASE
from .fakes import FakeTransport

UA = "Mozilla/5.0 (compatible; KaprukaGiftConciergeStudentBot/0.1)"
PAGE = f"{BASE}/lk/online/cakes"
IMG = "https://static2.kapruka.com/product-image/x.jpg"


class Clock:
    """Fake time: sleeping moves the clock forward, so delays are measured exactly."""

    def __init__(self):
        self.now = 100.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    async def sleep(self, s: float) -> None:
        self.sleeps.append(s)
        self.now += s


def make(scope, pages, robots=None, clock=None):
    clock = clock or Clock()
    t = FakeTransport(pages)
    f = PoliteFetcher(scope, robots, transport=t, sleep=clock.sleep, clock=clock, rng=lambda: 0.0)
    return f, t, clock


def run(coro):
    return asyncio.run(coro)


def test_waits_delay_between_requests_same_host(scope):
    f, t, clock = make(scope, {PAGE: "a", PAGE + "/x": "b"})

    async def go():
        async with f:
            await f.fetch_text(PAGE)
            await f.fetch_text(PAGE + "/x")

    run(go())
    assert t.started and t.closed
    assert sum(clock.sleeps) == pytest.approx(scope.delay_s)  # first request: no wait


def test_jitter_is_added(scope):
    clock = Clock()
    t = FakeTransport({PAGE: "a"})
    f = PoliteFetcher(scope, None, transport=t, sleep=clock.sleep, clock=clock, rng=lambda: 0.5)
    run(f.fetch_text(PAGE))
    run(f.fetch_text(PAGE))
    assert sum(clock.sleeps) == pytest.approx(scope.delay_s + 0.5 * scope.jitter_s)


def test_image_host_uses_image_delay(scope):
    f, _, clock = make(scope, {IMG: b"x"})
    run(f.fetch_bytes(IMG))
    run(f.fetch_bytes(IMG))
    assert sum(clock.sleeps) == pytest.approx(scope.image_delay_s)


def test_no_wait_if_enough_time_passed(scope):
    f, _, clock = make(scope, {PAGE: "a"})
    run(f.fetch_text(PAGE))
    clock.now += 10
    run(f.fetch_text(PAGE))
    assert clock.sleeps == []


def test_retries_transient_then_succeeds(scope):
    f, t, clock = make(scope, {PAGE: [503, 503, "ok"]})
    assert run(f.fetch_text(PAGE)) == "ok"
    assert f.stats.retries == 2 and f.stats.succeeded == 1 and f.stats.by_status[503] == 2
    backoffs = [s for s in clock.sleeps if s in (1.0, 2.0)]
    assert backoffs[:2] == [1.0, 2.0]
    assert len(t.calls) == 3


def test_timeout_and_connection_errors_are_retried(scope):
    f, _, _ = make(scope, {PAGE: [TimeoutError("slow"), ConnectionError("reset"), "ok"]})
    assert run(f.fetch_text(PAGE)) == "ok"


def test_retry_after_is_honoured(scope):
    f, _, clock = make(scope, {PAGE: [TransportError(429, retry_after=7.0), "ok"]})
    run(f.fetch_text(PAGE))
    assert 7.0 in clock.sleeps


def test_429_without_retry_after_backs_off_long(scope):
    # live 2026-12-08: Kapruka answered 429 when two crawlers ran at once; 1-4 s was too short
    f, _, clock = make(scope, {PAGE: [429, 429, "ok"]})
    assert run(f.fetch_text(PAGE)) == "ok"
    assert [s for s in clock.sleeps if s >= 30] == [30.0, 60.0]


def test_no_retry_on_404(scope):
    f, t, _ = make(scope, {PAGE: 404})
    with pytest.raises(FetchError) as e:
        run(f.fetch_text(PAGE))
    assert e.value.status == 404 and e.value.url == PAGE and len(t.calls) == 1
    assert f.stats.failed == 1


def test_gives_up_after_max_retries(scope):
    f, t, _ = make(scope, {PAGE: 500})
    with pytest.raises(FetchError) as e:
        run(f.fetch_text(PAGE))
    assert len(t.calls) == scope.max_retries + 1 and e.value.status == 500


def test_disallowed_url_never_reaches_transport(scope):
    robots = RobotsRules.parse("User-agent: *\nDisallow: /lk/online/\n", UA)
    f, t, _ = make(scope, {PAGE: "a"}, robots=robots)
    with pytest.raises(Disallowed):
        run(f.fetch_text(PAGE))
    assert t.calls == [] and f.stats.attempted == 0


def test_robots_only_applies_to_its_own_host(scope):
    robots = RobotsRules.parse("User-agent: *\nDisallow: /\n", UA)
    f, _, _ = make(scope, {IMG: b"img"}, robots=robots)
    assert run(f.fetch_bytes(IMG)) == b"img"  # static2.kapruka.com is another host


def test_render_html_uses_transport(scope):
    f, t, _ = make(scope, {PAGE: "<html>x</html>"})
    assert run(f.render_html(PAGE, wait_selector="div.catalogueV2Repeater")) == "<html>x</html>"
    assert t.calls == [PAGE] and f.stats.attempted == 1


def test_page_requests_blocked():
    # live 2026-12-08: one listing page made ~14 requests to www.kapruka.com plus Google / Cloudflare
    # trackers; the site answered 429. Only the document, scripts and data calls are needed.
    from concierge.crawler.fetch import should_block

    assert should_block("document", f"{PAGE}") is False
    assert should_block("script", "https://www.kapruka.com/js/app.js") is False
    assert should_block("xhr", "https://www.kapruka.com/api/x") is False
    for kind in ("image", "font", "media", "stylesheet"):
        assert should_block(kind, "https://www.kapruka.com/x") is True
    assert should_block("script", "https://www.googletagmanager.com/gtag/js") is True
    assert should_block("xhr", "https://stats.g.doubleclick.net/x") is True
    assert should_block("script", "https://static.cloudflareinsights.com/beacon.min.js") is True
