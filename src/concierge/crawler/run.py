"""Phase 1 crawl, stage by stage. Every stage resumes from data/crawl_state/.

    python -m concierge.crawler.run --stage all
    python -m concierge.crawler.run --stage products --sample 30

Stages: discover → faq → listings → products → images → catalog → vision → catalog → report.
`all` runs them in that order; the catalog is written before the (slow, local) vision stage, so a
usable data/catalog.json exists early, and again after it with the image reads.
"""
from __future__ import annotations

import argparse
import asyncio
import ctypes
import json
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any

from loguru import logger

from concierge.config import get_settings
from concierge.crawler.delivery_rules import build_delivery_rules, write_delivery_rules
from concierge.crawler.discover import TREE_PATH, discover, load_tree, save_tree
from concierge.crawler.faq_crawler import FAQ_PATH, crawl_faq, load_faq, merge_faq, write_faq
from concierge.crawler.fetch import PoliteFetcher
from concierge.crawler.image_reader import ImageReadCache, VisionReader, read_images
from concierge.crawler.images import download_images
from concierge.crawler.listing_crawler import apply_menu_names, crawl_listings, memberships, select_products
from concierge.crawler.product_crawler import build_catalog, crawl_products, latest_products, write_catalog
from concierge.crawler.product_crawler import CATALOG_PATH
from concierge.crawler.report import REPORT_PATH, build_report
from concierge.crawler.robots import RobotsRules
from concierge.crawler.scope import CrawlScope, load_scope
from concierge.crawler.store import STATE_DIR, JsonlCheckpoint, write_json_atomic

STAGES = ("discover", "faq", "listings", "products", "images", "catalog", "vision", "report")
ALL_ORDER = ("discover", "faq", "listings", "products", "images", "catalog", "vision", "catalog", "report")


class State:
    """Paths of the resumable crawl state."""

    def __init__(self, root: Path = STATE_DIR):
        self.root = Path(root)
        self.robots = self.root / "robots.txt"
        self.feed = self.root / "product_feed.json"
        self.selected = self.root / "selected.json"
        self.listings = JsonlCheckpoint(self.root / "listings.jsonl")
        self.products = JsonlCheckpoint(self.root / "products.jsonl")
        self.images = JsonlCheckpoint(self.root / "images.jsonl")
        self.log = self.root / "crawl.log"
        self.reads = self.root.parent / "image_reads.json"  # data/image_reads.json


def _robots(state: State, scope: CrawlScope) -> RobotsRules | None:
    if not state.robots.exists():
        return None
    return RobotsRules.parse(state.robots.read_text(encoding="utf-8"), scope.user_agent)


def _keep_awake(on: bool) -> None:
    """Stop Windows from sleeping while the crawl runs (only for this process)."""
    if sys.platform != "win32":
        return
    es_continuous, es_system_required = 0x80000000, 0x00000001
    ctypes.windll.kernel32.SetThreadExecutionState(es_continuous | (es_system_required if on else 0))


async def stage_discover(state: State, scope: CrawlScope, tree_path: Path) -> None:
    async with PoliteFetcher(scope) as f:
        robots_text = await f.fetch_text(f"{scope.base_url}/robots.txt")
        state.root.mkdir(parents=True, exist_ok=True)
        state.robots.write_text(robots_text, encoding="utf-8")
        result = await discover(f, scope)
    save_tree(result.tree, tree_path)
    write_json_atomic(state.feed, result.product_feed_urls)
    logger.info("discover: {} category nodes, {} feed product URLs, content signal {}",
                len(result.tree), len(result.product_feed_urls), result.robots.content_signal)


async def stage_faq(state: State, scope: CrawlScope) -> None:
    """Help pages → data/faq_pages.json, then data/delivery_rules.json from them."""
    async with PoliteFetcher(scope, _robots(state, scope)) as f:
        pages = merge_faq(load_faq(), await crawl_faq(f))
    write_faq(pages)
    rules = build_delivery_rules(pages)
    write_delivery_rules(rules)
    sourced = sum(1 for d in rules["districts"] if d["source"] != "assumption")
    logger.info("faq: {} pages; delivery rules: {} districts from Kapruka pages, {} assumed, {} general rules",
                len(pages), sourced, len(rules["districts"]) - sourced, len(rules["general"]))


async def stage_listings(state: State, scope: CrawlScope, tree_path: Path) -> None:
    tree = load_tree(tree_path)
    async with PoliteFetcher(scope, _robots(state, scope)) as f:
        await crawl_listings(f, tree, scope, state.listings)
        logger.info("listings fetch stats: {}", f.stats.as_dict())


def selected_urls(state: State, scope: CrawlScope, tree_path: Path, sample: int | None,
                  add_l1: list[str] | None = None) -> list[str]:
    """The product selection is made once and saved, so a resumed crawl keeps the same products.

    `add_l1` appends the products of L1s added to the scope later (their own caps), and keeps the rest."""
    feed = json.loads(state.feed.read_text(encoding="utf-8")) if state.feed.exists() else []
    if state.selected.exists():
        urls = json.loads(state.selected.read_text(encoding="utf-8"))
        if add_l1:
            sub = scope.model_copy(update={"include_l1": list(add_l1),
                                           "feed_l1_patterns": {k: v for k, v in scope.feed_l1_patterns.items()
                                                                if k in add_l1}})
            new = [u for u in select_products(state.listings.records(), load_tree(tree_path), sub, feed)
                   if u not in set(urls)]
            if new:
                urls = urls + new
                write_json_atomic(state.selected, urls)
                logger.info("selection: {} products added for {}", len(new), ", ".join(add_l1))
    else:
        urls = select_products(state.listings.records(), load_tree(tree_path), scope, feed)
        write_json_atomic(state.selected, urls)
    return urls[:sample] if sample else urls


async def stage_products(state: State, scope: CrawlScope, tree_path: Path, sample: int | None,
                         add_l1: list[str] | None = None) -> None:
    urls = selected_urls(state, scope, tree_path, sample, add_l1)
    async with PoliteFetcher(scope, _robots(state, scope)) as f:
        await crawl_products(f, urls, scope, state.products)
        logger.info("products fetch stats: {}", f.stats.as_dict())


def _products_in_order(state: State, scope: CrawlScope, tree_path: Path, sample: int | None) -> list[dict[str, Any]]:
    latest = latest_products(state.products.records())
    order = selected_urls(state, scope, tree_path, sample) if state.selected.exists() else list(latest)
    return [latest[u] for u in order if u in latest and not latest[u].get("error")]


async def stage_images(state: State, scope: CrawlScope, tree_path: Path, sample: int | None) -> None:
    products = _products_in_order(state, scope, tree_path, sample)
    async with PoliteFetcher(scope, _robots(state, scope)) as f:
        await download_images(f, products, scope, state.images)
        logger.info("images fetch stats: {}", f.stats.as_dict())


def stage_vision(state: State, scope: CrawlScope, retry_invalid: bool = False) -> None:
    retry = scope.vision.retry if retry_invalid else None
    reader = VisionReader(get_settings(), timeout_s=scope.vision.timeout_s,
                          sampling=retry.sampling() if retry else None)
    stats = read_images(reader, state.images.records(), ImageReadCache(state.reads), scope,
                        retry_invalid=retry is not None, attempts=retry.attempts if retry else 1)
    logger.info("vision: {}", stats)


def stage_catalog(state: State, tree_path: Path, catalog_path: Path | None = None) -> int:
    listing_records = list(state.listings.records())
    tree = apply_menu_names(load_tree(tree_path), listing_records)
    save_tree(tree, tree_path)
    catalog = build_catalog(
        state.products.records(), memberships(listing_records, tree), state.images.records(),
        ImageReadCache(state.reads).all(),
    )
    if catalog_path is None:
        write_catalog(catalog)
    else:
        write_catalog(catalog, catalog_path)
    return len(catalog)


_STAGE_DONE = re.compile(r"=== stage (\w+) finished in ([\d.]+) min ===")


def stage_minutes(log: Path) -> dict[str, float]:
    """Minutes per stage, summed over every run in the log (a resumed crawl has several runs)."""
    out: dict[str, float] = {}
    if log.exists():
        for m in _STAGE_DONE.finditer(log.read_text(encoding="utf-8", errors="ignore")):
            out[m.group(1)] = round(out.get(m.group(1), 0.0) + float(m.group(2)), 1)
    return out


def stage_report(state: State, scope: CrawlScope, tree_path: Path, catalog_path: Path = CATALOG_PATH,
                 faq_path: Path = FAQ_PATH, report_path: Path = REPORT_PATH) -> dict[str, Any]:
    catalog = json.loads(catalog_path.read_text(encoding="utf-8")) if catalog_path.exists() else []
    faq = json.loads(faq_path.read_text(encoding="utf-8")) if faq_path.exists() else []
    minutes = stage_minutes(state.log)
    report = build_report(
        load_tree(tree_path), state.listings.records(), state.products.records(), state.images.records(),
        ImageReadCache(state.reads).all(), faq_pages=faq, catalog=catalog, scope=scope,
        total_seconds=round(60 * sum(minutes.values()), 1) if minutes else None,
    )
    report["stage_minutes"] = minutes
    robots = _robots(state, scope)
    report["robots"] = {"content_signal": robots.content_signal if robots else None,
                        "sitemaps": robots.sitemaps if robots else []}
    write_json_atomic(report_path, report)
    logger.info("report: {} products, listings {}, products {}", report["catalog_products"],
                report["pages"]["listings"], report["pages"]["products"])
    return report


def run(stage: str, *, sample: int | None = None, state: State | None = None, scope: CrawlScope | None = None,
        tree_path: Path = TREE_PATH, add_l1: list[str] | None = None, retry_invalid: bool = False) -> None:
    state = state or State()
    scope = scope or load_scope()
    for name in (ALL_ORDER if stage == "all" else (stage,)):
        t0 = time.monotonic()
        logger.info("=== stage {} started ===", name)
        if name == "discover":
            asyncio.run(stage_discover(state, scope, tree_path))
        elif name == "faq":
            asyncio.run(stage_faq(state, scope))
        elif name == "listings":
            asyncio.run(stage_listings(state, scope, tree_path))
        elif name == "products":
            asyncio.run(stage_products(state, scope, tree_path, sample, add_l1))
        elif name == "images":
            asyncio.run(stage_images(state, scope, tree_path, sample))
        elif name == "vision":
            stage_vision(state, scope, retry_invalid)
        elif name == "catalog":
            stage_catalog(state, tree_path)
        elif name == "report":
            stage_report(state, scope, tree_path)
        logger.info("=== stage {} finished in {:.1f} min ===", name, (time.monotonic() - t0) / 60)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m concierge.crawler.run", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=(*STAGES, "all"), default="all")
    ap.add_argument("--sample", type=int, default=None, help="only the first N selected products")
    ap.add_argument("--fresh", action="store_true", help="delete data/crawl_state/ first (asks yes/no)")
    ap.add_argument("--add-l1", nargs="+", default=None, metavar="L1",
                    help="products stage: add the products of these L1s to the saved selection")
    ap.add_argument("--retry-invalid", action="store_true",
                    help="vision stage: read the photos whose read was invalid again (vision.retry settings)")
    args = ap.parse_args(argv)

    state = State()
    if args.fresh:
        answer = input(f"Delete {state.root} and start again? [y/N] ").strip().lower()
        if answer != "y":
            print("Nothing deleted.")
            return 1
        shutil.rmtree(state.root, ignore_errors=True)
    state.root.mkdir(parents=True, exist_ok=True)
    logger.add(state.log, level="INFO", encoding="utf-8", enqueue=False)
    _keep_awake(True)
    try:
        run(args.stage, sample=args.sample, state=state, add_l1=args.add_l1, retry_invalid=args.retry_invalid)
    except KeyboardInterrupt:
        logger.warning("stopped by the user; run the same command again to resume")
        return 130
    finally:
        _keep_awake(False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
