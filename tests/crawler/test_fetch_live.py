"""Live check against the real site (run with: pytest -m live tests/crawler/test_fetch_live.py)."""
import asyncio

import pytest

from concierge.crawler.fetch import PoliteFetcher
from concierge.crawler.robots import RobotsRules
from concierge.crawler.scope import load_scope

pytestmark = pytest.mark.live

LISTING = "https://www.kapruka.com/lk/online/cakes/price/kapruka_cakes"


def test_live_robots_and_listing():
    scope = load_scope()

    async def go():
        async with PoliteFetcher(scope) as f:
            f.robots = RobotsRules.parse(await f.fetch_text(f"{scope.base_url}/robots.txt"), scope.user_agent)
            html = await f.render_html(LISTING, wait_selector="div.catalogueV2Repeater", scroll=True)
            return f, html

    f, html = asyncio.run(go())
    assert f.robots.content_signal.get("ai-input") == "yes"
    assert html.count("catalogueV2Repeater") >= 1
    assert f.stats.succeeded == 2 and f.stats.failed == 0
