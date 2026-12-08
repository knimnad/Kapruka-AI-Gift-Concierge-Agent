"""FAQ / policy pages → data/faq_pages.json (clean Markdown, for the FAQ RAG path in Phase 2b).

Seeds: the FAQ index, returns & refunds, office locations, order tracking and same-day delivery
pages; plus every topic FAQ linked from the index (/shop/cake-faqs/, /faq/kids-toys, ...).
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urljoin, urlsplit

from loguru import logger

from concierge.crawler.fetch import FetchError
from concierge.crawler.html_markdown import html_to_markdown
from concierge.crawler.parsers import SITE, parse_html
from concierge.crawler.store import DATA_DIR, write_json_atomic

FAQ_PATH = DATA_DIR / "faq_pages.json"
FAQ_INDEX = f"{SITE}/shop/faq"
FAQ_SEED_URLS: list[str] = [
    FAQ_INDEX,
    f"{SITE}/shop/returns-refunds-and-other-policies-of-kapruka",
    f"{SITE}/contactUs/officeLocations.jsp",
    f"{SITE}/contactUs/orderStatus.jsp",
    f"{SITE}/online/samedaydelivery",
]


class PageRenderer(Protocol):
    async def render_html(self, url: str, *, wait_selector: str | None = None, scroll: bool = False) -> str: ...


def _repair(href: str) -> str | None:
    """Fix the broken hrefs Kapruka has ('www.kapruka.com/shop/x/%20target=') or give up (None)."""
    href = href.strip()
    for junk in ("%20", " ", '"'):
        href = href.split(junk, 1)[0]
    if href.startswith("www."):
        href = "https://" + href
    url = urljoin(FAQ_INDEX, href)
    parts = urlsplit(url)
    if parts.scheme not in {"http", "https"} or parts.netloc not in {"www.kapruka.com", "kapruka.com"}:
        return None
    return f"{SITE}{parts.path}"


def faq_links(index_html: str) -> list[str]:
    links: list[str] = []
    for a in parse_html(index_html).find_all("a"):
        url = _repair(a.attrs.get("href", ""))
        if not url:
            continue
        path = urlsplit(url).path.lower()
        if path.startswith(("/shop/", "/faq/")) and "faq" in path and url not in links:
            links.append(url)
    return links


def section_of(url: str) -> str:
    path = urlsplit(url).path.lower()
    if "return" in path or "refund" in path:
        return "returns"
    if "officelocation" in path:
        return "offices"
    if "orderstatus" in path or "track" in path:
        return "tracking"
    if "delivery" in path:
        return "delivery"
    return "faq"


def _title(html: str) -> str:
    doc = parse_html(html)
    for node in (doc.find("h1"), doc.find("title")):
        if node is not None:
            text = " ".join(node.text().split())
            if text:
                return text
    return ""


def _entry(url: str, html: str) -> dict[str, Any]:
    html = html.replace(chr(0xFFFD), "-")  # Kapruka's pages carry broken dash characters
    return {
        "url": url,
        "title": _title(html),
        "section": section_of(url),
        "markdown": html_to_markdown(html, url),
        "scraped_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


async def crawl_faq(fetcher: PageRenderer) -> list[dict[str, Any]]:
    """Fetch every seed and every FAQ topic page once. A page that fails is logged and skipped."""
    pages: list[dict[str, Any]] = []
    queue = list(FAQ_SEED_URLS)
    seen: set[str] = set()
    while queue:
        url = queue.pop(0)
        if url in seen:
            continue
        seen.add(url)
        try:
            html = await fetcher.render_html(url)
        except FetchError as err:
            logger.warning("FAQ page {} failed: {}", url, err)
            continue
        if url == FAQ_INDEX:
            queue[1:1] = [u for u in faq_links(html) if u not in seen]  # topic pages right after the index
        entry = _entry(url, html)
        if entry["markdown"]:
            pages.append(entry)
    logger.info("FAQ pages: {} saved", len(pages))
    return pages


def merge_faq(old: list[dict[str, Any]], new: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """This run's pages, then every earlier page this run did not get (a 429 or a slow page must not
    erase a good page, or the delivery facts read from it)."""
    fresh = {p["url"] for p in new}
    kept = [p for p in old if p["url"] not in fresh]
    if kept:
        logger.warning("FAQ: kept the earlier copy of {} page(s) not fetched this time: {}",
                       len(kept), ", ".join(p["url"] for p in kept))
    return [*new, *kept]


def load_faq(path: Path = FAQ_PATH) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def write_faq(pages: list[dict[str, Any]], path: Path = FAQ_PATH) -> None:
    write_json_atomic(path, pages)
