"""Listing pages: every in-scope category page → product cards, listing memberships, real menu names.

Then `select_products` chooses which products to crawl: leaves only, the first `leaf_cap` cards of
each leaf, round-robin across an L1's leaves up to `max_products_per_l1`, and the total shared
fairly across L1s up to `max_products_total`.
"""
from __future__ import annotations

import re
from collections import defaultdict
from itertools import zip_longest
from typing import Any, Iterable, Protocol

from loguru import logger

from concierge.crawler.discover import CategoryNode, category_id, leaves, nodes_in_scope
from concierge.crawler.fetch import FetchError
from concierge.crawler.parsers import canonical_product_url, parse_listing
from concierge.crawler.scope import CrawlScope
from concierge.crawler.store import JsonlCheckpoint

CARD_SELECTOR = "div.catalogueV2Repeater"
_COUNT_RE = re.compile(r"\s*\(\d[\d,]*\)$")  # "Plush Animals (173)" → "Plush Animals"
GENERIC_MENU_LABELS = {"all items", "all", "view all", "see all", "more", "show all", "shop all", "home"}


class PageRenderer(Protocol):
    async def render_html(self, url: str, *, wait_selector: str | None = None, scroll: bool = False) -> str: ...


def listing_name(tree: dict[str, CategoryNode], node_id: str) -> str:
    """'cakes/kapruka_cakes/birthday' → 'Cakes > Kapruka Cakes > Birthday' (names of node and ancestors)."""
    names: list[str] = []
    current: str | None = node_id
    while current:
        node = tree[current]
        names.append(node.name)
        current = node.parent
    return " > ".join(reversed(names))


def latest_records(records: Iterable[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """listing_id → its latest record (a retried page replaces its earlier error record)."""
    out: dict[str, dict[str, Any]] = {}
    for r in records:
        out[r["listing_id"]] = r
    return out


async def crawl_listings(
    fetcher: PageRenderer, tree: dict[str, CategoryNode], scope: CrawlScope, ckpt: JsonlCheckpoint
) -> None:
    """Render every in-scope category page once. Pages that failed before are tried again."""
    ok = {lid for lid, r in latest_records(ckpt.records()).items() if not r.get("error")}
    todo = [
        n for n in sorted(nodes_in_scope(tree, scope), key=lambda n: n.id)
        if n.id not in ok and n.id.split("/", 1)[0] not in scope.feed_l1_patterns
    ]
    logger.info("listing pages: {} to crawl, {} already done", len(todo), len(ok))
    for i, node in enumerate(todo, 1):
        record: dict[str, Any] = {
            "listing_id": node.id,
            "url": node.url,
            "listing_name": listing_name(tree, node.id),
            "cards": [],
            "menu_names": {},
            "product_links": [],
            "error": None,
        }
        try:
            html = await fetcher.render_html(node.url, wait_selector=CARD_SELECTOR, scroll=True)
            page = parse_listing(html, node.url)
            record["cards"] = [c.model_dump() for c in page.cards]
            record["menu_names"] = page.menu_names
            record["product_links"] = page.product_links
        except FetchError as err:
            record["error"] = f"{err.status or ''} {err.reason}".strip()
            logger.warning("listing {} failed: {}", node.url, record["error"])
        ckpt.append(record, key=node.id)
        if i % 25 == 0 or i == len(todo):
            logger.info("listing pages {}/{}", i, len(todo))


def apply_menu_names(tree: dict[str, CategoryNode], records: Iterable[dict[str, Any]]) -> dict[str, CategoryNode]:
    """Replace slug names with the names Kapruka's menus show. Only exact URL matches; generic labels
    ("All Items", "View All") are ignored, product counts are removed; the first name seen wins."""
    named: set[str] = set()
    for r in records:
        for href, text in (r.get("menu_names") or {}).items():
            node_id = category_id(href)
            label = _COUNT_RE.sub("", " ".join((text or "").split()))
            if not node_id or node_id not in tree or node_id in named or not label:
                continue
            if label.lower() in GENERIC_MENU_LABELS:
                continue
            tree[node_id] = tree[node_id].model_copy(update={"name": label, "name_source": "menu"})
            named.add(node_id)
    return tree


def memberships(
    records: Iterable[dict[str, Any]], tree: dict[str, CategoryNode] | None = None
) -> dict[str, list[str]]:
    """Canonical product URL → sorted unique listing names.

    With a tree, names are rebuilt from it (so menu names applied after the crawl are used), and a
    parent (non-leaf) page only tags products also found in a leaf under it: landing pages often show
    promotions from other categories (the Home Lifestyle page shows Christmas cakes).
    Without a tree, the stored names are used as they are.
    """
    latest = latest_records(records)
    cards: dict[str, set[str]] = {
        lid: {u for u in (canonical_product_url(c["url"]) for c in r.get("cards") or []) if u}
        for lid, r in latest.items()
    }
    leaf_cards = {lid: urls for lid, urls in cards.items() if tree is not None and lid in tree and not tree[lid].children}
    out: dict[str, set[str]] = defaultdict(set)
    for lid, urls in cards.items():
        node = tree.get(lid) if tree is not None else None
        name = listing_name(tree, lid) if node is not None else latest[lid]["listing_name"]
        if node is not None and node.children:
            under: set[str] = set()
            for leaf_id, leaf_urls in leaf_cards.items():
                if leaf_id.startswith(lid + "/"):
                    under |= leaf_urls
            urls = urls & under
        for url in urls:
            out[url].add(name)
    return {url: sorted(names) for url, names in out.items()}


def _leaf_groups(
    latest: dict[str, dict[str, Any]], tree: dict[str, CategoryNode], l1: str, scope: CrawlScope,
    feed_urls: list[str],
) -> list[list[str]]:
    groups: list[list[str]] = []
    for leaf in sorted(leaves(tree, l1), key=lambda n: n.id):
        r = latest.get(leaf.id)
        if not r or r.get("error"):
            continue
        urls = [u for u in (canonical_product_url(c["url"]) for c in r.get("cards") or []) if u]
        groups.append(list(dict.fromkeys(urls))[: scope.leaf_cap])
    pattern = scope.feed_l1_patterns.get(l1)
    if pattern:
        feed = [u for u in (canonical_product_url(f) for f in feed_urls) if u and pattern in u.rsplit("/", 1)[-1]]
        groups.append(list(dict.fromkeys(feed))[: scope.leaf_cap])
    link_pattern = scope.link_l1_patterns.get(l1)
    if link_pattern:
        pages = [r for lid, r in sorted(latest.items()) if lid.split("/", 1)[0] == l1 and not r.get("error")]
        links = [u for r in pages for u in (canonical_product_url(x) for x in r.get("product_links") or [])
                 if u and link_pattern in u.rsplit("/", 1)[-1]]
        groups.append(list(dict.fromkeys(links))[: scope.leaf_cap])
    return groups


def select_products(
    records: Iterable[dict[str, Any]], tree: dict[str, CategoryNode], scope: CrawlScope,
    feed_urls: Iterable[str] = (),
) -> list[str]:
    """Choose the canonical product URLs to crawl (see the module docstring)."""
    latest = latest_records(records)
    feed = list(feed_urls)
    seen: set[str] = set()
    per_l1: list[list[str]] = []
    for l1 in scope.include_l1:
        chosen: list[str] = []
        for row in zip_longest(*_leaf_groups(latest, tree, l1, scope, feed)):
            for url in row:
                if url is None or url in seen:
                    continue
                if len(chosen) >= scope.max_products_per_l1:
                    break
                seen.add(url)
                chosen.append(url)
        per_l1.append(chosen)
        logger.debug("selected {} products for {}", len(chosen), l1)

    selected: list[str] = []
    for row in zip_longest(*per_l1):  # share the total cap fairly: one from each L1 in turn
        for url in row:
            if url is not None and len(selected) < scope.max_products_total:
                selected.append(url)
    logger.info("selected {} products from {} L1 categories", len(selected), sum(1 for c in per_l1 if c))
    return selected
