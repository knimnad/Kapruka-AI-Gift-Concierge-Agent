"""Discover: robots.txt + sitemaps → Kapruka's category tree (data/taxonomy_raw.json) and product URLs.

Kapruka category URLs (the /lk/ site, prices in LKR):
    L1  /lk/online/<l1>
    L2  /lk/online/<l1>/price/<l2>
    L3  /lk/online/<l1>/price/<l2>/lanka/<l3>
The tree keeps Kapruka's own structure; names start from the URL slug and are replaced by the
real menu / breadcrumb names when the listing crawler sees them.
"""
from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol
from urllib.parse import quote, unquote, urlsplit

from loguru import logger
from pydantic import BaseModel, ConfigDict

from concierge.crawler.robots import RobotsRules
from concierge.crawler.scope import CrawlScope, normalize_l1
from concierge.crawler.store import DATA_DIR, write_json_atomic

TREE_PATH = DATA_DIR / "taxonomy_raw.json"

CATEGORY_SITEMAPS = ("sitemap_category_root.jsp", "sitemap_category_sub.jsp", "sitemap_category_sub_sub.jsp")
PRODUCT_SITEMAP = "sitemap_productfeed.jsp"

_CATEGORY_RE = re.compile(r"^/lk/online/([^/]+)(?:/price/([^/]+)(?:/lanka/([^/]+))?)?/?$")
_SLASH_IN_SLUG = re.compile(r"%2f", re.I)


class CategoryNode(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    name_source: Literal["slug", "menu", "breadcrumb"] = "slug"
    url: str
    level: Literal[1, 2, 3]
    parent: str | None
    children: list[str] = []


class TextFetcher(Protocol):
    async def fetch_text(self, url: str) -> str: ...


@dataclass
class DiscoverResult:
    tree: dict[str, CategoryNode]
    product_feed_urls: list[str]
    robots: RobotsRules


# ---------- pure functions ----------

def parse_sitemap(xml: str) -> list[str]:
    """All <loc> values of a <sitemapindex> or <urlset>, namespaced or not. Bad XML → []."""
    try:
        root = ET.fromstring(xml.strip().encode("utf-8"))
    except ET.ParseError:
        return []
    return [el.text.strip() for el in root.iter() if el.tag.rsplit("}", 1)[-1] == "loc" and el.text and el.text.strip()]


def slug_name(slug: str) -> str:
    """URL slug → readable name: 'home_-and-_garden' → 'Home & Garden', 'mini_%2f_bento_cakes' → 'Mini / Bento Cakes'."""
    text = unquote(slug).replace("_-and-_", " & ").replace("/", " / ").replace("_", " ")
    return " ".join(w if w in {"&", "/"} else w[:1].upper() + w[1:] for w in text.split())


def _slugs(url: str) -> list[str] | None:
    parts = urlsplit(url)
    if parts.query:
        return None
    m = _CATEGORY_RE.match(parts.path.replace(" ", "%20"))
    if not m:
        return None
    raw = [s for s in m.groups() if s]
    return [normalize_l1(raw[0])] + [s.lower() for s in raw[1:]]


def category_id(url: str) -> str | None:
    """A category URL → its tree id ('…/lk/online/cakes/price/kapruka_cakes' → 'cakes/kapruka_cakes')."""
    slugs = _slugs(url.strip().split("#", 1)[0].rstrip("/"))
    return "/".join(slugs) if slugs else None


def _category_url(base: str, slugs: list[str]) -> str:
    path = f"/lk/online/{slugs[0]}"
    if len(slugs) > 1:
        path += f"/price/{slugs[1]}"
    if len(slugs) > 2:
        path += f"/lanka/{slugs[2]}"
    return base + path


def build_tree(category_urls: list[str]) -> dict[str, CategoryNode]:
    """Category URLs → {id: node}. Missing parents are created; space/underscore L1 slugs merge."""
    tree: dict[str, CategoryNode] = {}
    seen_url: dict[str, str] = {}
    for url in category_urls:
        slugs = _slugs(url)
        if slugs is None:
            continue
        parts = urlsplit(url)
        # Keep the path as the sitemap gives it, except "/" inside a slug: the sitemap writes "%2f", which
        # the site answers with 400 ("/" gives 404); the site's own menu writes "-and-", which works.
        path = _SLASH_IN_SLUG.sub("-and-", quote(parts.path, safe="/%"))
        seen_url["/".join(slugs)] = f"{parts.scheme}://{parts.netloc}{path}"
        base = f"{parts.scheme}://{parts.netloc}"
        for depth in range(1, len(slugs) + 1):
            node_id = "/".join(slugs[:depth])
            if node_id not in tree:
                tree[node_id] = CategoryNode(
                    id=node_id,
                    name=slug_name(slugs[depth - 1]),
                    url=_category_url(base, slugs[:depth]),
                    level=depth,
                    parent="/".join(slugs[: depth - 1]) or None,
                )
            if depth > 1:
                parent = tree["/".join(slugs[: depth - 1])]
                if node_id not in parent.children:
                    parent.children.append(node_id)
    for node_id, url in seen_url.items():  # prefer the URL exactly as the sitemap gives it
        tree[node_id].url = url
    return tree


def nodes_in_scope(tree: dict[str, CategoryNode], scope: CrawlScope) -> list[CategoryNode]:
    wanted = set(scope.include_l1)
    return [n for n in tree.values() if n.id.split("/", 1)[0] in wanted]


def leaves(tree: dict[str, CategoryNode], l1: str) -> list[CategoryNode]:
    return [n for n in tree.values() if n.id.split("/", 1)[0] == l1 and not n.children]


def save_tree(tree: dict[str, CategoryNode], path: Path = TREE_PATH) -> None:
    write_json_atomic(path, {k: v.model_dump() for k, v in sorted(tree.items())})


def load_tree(path: Path = TREE_PATH) -> dict[str, CategoryNode]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {k: CategoryNode(**v) for k, v in data.items()}


# ---------- network step ----------

def _is_lk(url: str) -> bool:
    return "domain=lk" in url and not re.search(r"domain=lk[st]\b", url)


async def discover(fetcher: TextFetcher, scope: CrawlScope) -> DiscoverResult:
    robots = RobotsRules.parse(await fetcher.fetch_text(f"{scope.base_url}/robots.txt"), scope.user_agent)
    index_urls = robots.sitemaps or [f"{scope.base_url}/sitemap.xml"]
    children: list[str] = []
    for index in index_urls:
        children += parse_sitemap(await fetcher.fetch_text(index))

    category_urls: list[str] = []
    product_urls: list[str] = []
    for sm in children:
        if not _is_lk(sm) or not robots.allowed(sm):
            continue
        is_category = any(name in sm for name in CATEGORY_SITEMAPS)
        is_product = PRODUCT_SITEMAP in sm
        if not (is_category or is_product):
            continue
        locs = [u for u in parse_sitemap(await fetcher.fetch_text(sm)) if robots.allowed(u)]
        logger.info("sitemap {}: {} URLs", sm, len(locs))
        (category_urls if is_category else product_urls).extend(locs)

    tree = build_tree(category_urls)
    feed = list(dict.fromkeys(u for u in product_urls if "/lk/buyonline/" in u))
    logger.info("category tree: {} nodes, product feed: {} URLs", len(tree), len(feed))
    return DiscoverResult(tree=tree, product_feed_urls=feed, robots=robots)
