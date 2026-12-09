"""Product pages → raw product records (checkpointed), then the raw catalog (data/catalog.json).

The crawler only extracts what the page shows; nothing is guessed here. Each canonical URL is
fetched once; a stopped crawl resumes, and pages that failed are tried again on the next run.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Protocol

from loguru import logger

from concierge.crawler.fetch import FetchError
from concierge.crawler.parsers import canonical_product_url, merge_specs, parse_product
from concierge.crawler.scope import CrawlScope
from concierge.crawler.store import DATA_DIR, JsonlCheckpoint, write_json_atomic

CATALOG_PATH = DATA_DIR / "catalog.json"
RAW_DIR = DATA_DIR / "raw"
_INTERNAL_KEYS = {"raw_snapshot", "error"}
NO_PRODUCT_DATA = "no product data on page"


def _has_product_data(p: dict[str, Any]) -> bool:
    # live 2026-12-08: a removed product redirects to its category page, which has a name (the
    # page title) and a breadcrumb but no LKR price; every real product page shows one
    return bool(p.get("name")) and p.get("price_lkr") is not None


class PageRenderer(Protocol):
    async def render_html(self, url: str, *, wait_selector: str | None = None, scroll: bool = False) -> str: ...


def latest_products(records: Iterable[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Canonical URL → its latest record (a retried page replaces its earlier error record).
    A saved record that is not a real product page becomes an error record, so the catalog,
    the report and the next crawl's retry all see it the same way."""
    out: dict[str, dict[str, Any]] = {}
    for r in records:
        url = canonical_product_url(r.get("url") or "") or r.get("url")
        if url:
            out[url] = r if r.get("error") or _has_product_data(r) else {"url": url, "error": NO_PRODUCT_DATA}
    return out


def _group(record: dict[str, Any]) -> str:
    return str(record.get("item_group") or "unknown")




async def crawl_products(
    fetcher: PageRenderer, urls: list[str], scope: CrawlScope, ckpt: JsonlCheckpoint, raw_dir: Path = RAW_DIR
) -> None:
    latest = latest_products(ckpt.records())
    ok = {u for u, r in latest.items() if not r.get("error")}
    snapshots = Counter(_group(r) for r in latest.values() if r.get("raw_snapshot"))
    todo = [u for u in dict.fromkeys(filter(None, map(canonical_product_url, urls))) if u not in ok]
    logger.info("product pages: {} to crawl, {} already done", len(todo), len(ok))

    for i, url in enumerate(todo, 1):
        record: dict[str, Any]
        try:
            html = await fetcher.render_html(url, wait_selector="h1")
            record = parse_product(html, url)
            if not _has_product_data(record):
                record = {"url": url, "error": NO_PRODUCT_DATA}
        except FetchError as err:
            record = {"url": url, "error": f"{err.status or ''} {err.reason}".strip()}
        except Exception as err:  # noqa: BLE001 - a parser bug on one page must not stop the crawl
            record = {"url": url, "error": f"parse failed: {type(err).__name__}: {err}"}
        if record.get("error"):
            logger.warning("product {} failed: {}", url, record["error"])
        elif snapshots[_group(record)] < scope.raw_snapshots_per_group:
            raw_dir.mkdir(parents=True, exist_ok=True)
            path = raw_dir / f"{record['id']}.html"
            path.write_text(html, encoding="utf-8")
            record["raw_snapshot"] = path.name
            snapshots[_group(record)] += 1
        ckpt.append(record, key=url)
        if i % 50 == 0 or i == len(todo):
            logger.info("product pages {}/{}", i, len(todo))


def build_catalog(
    product_records: Iterable[dict[str, Any]],
    memberships: dict[str, list[str]],
    image_records: Iterable[dict[str, Any]] = (),
    image_reads: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Raw catalog: one record per product, de-duplicated by SKU then URL (first wins, listing
    memberships merged), with image paths/status and the vision read of the main image."""
    images = {r["id"]: r for r in image_records}
    reads = image_reads or {}
    by_key: dict[str, dict[str, Any]] = {}
    names: dict[str, set[str]] = {}
    for url, rec in latest_products(product_records).items():
        if rec.get("error"):
            continue
        key = f"sku:{rec['sku']}" if rec.get("sku") else f"url:{url}"
        names.setdefault(key, set()).update(memberships.get(url, []))
        if key not in by_key:
            by_key[key] = {k: v for k, v in rec.items() if k not in _INTERNAL_KEYS}

    catalog: list[dict[str, Any]] = []
    for key, product in by_key.items():
        img = images.get(product["id"], {})
        hashes = img.get("image_hashes") or []
        entry = reads.get(hashes[0]) if hashes else None
        # records crawled before labelled bullets were parsed get them here (same rule as parse_product)
        product["specs"], product["spec_keys_from_bullets"] = merge_specs(product.get("specs") or {},
                                                                          product.get("bullets") or [])
        product["listing_memberships"] = sorted(names[key])
        product["image_paths"] = list(img.get("image_paths") or [])
        product["image_status"] = img.get("image_status") or "missing"
        product["image_read"] = entry["read"] if entry and entry.get("status") == "ok" else None
        catalog.append(product)
    return sorted(catalog, key=lambda p: p["id"])


def write_catalog(catalog: list[dict[str, Any]], path: Path = CATALOG_PATH) -> None:
    write_json_atomic(path, catalog)
    logger.info("wrote {} products to {}", len(catalog), path)
