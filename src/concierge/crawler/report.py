"""data/crawl_report.json: how big the crawl was, how well it worked, and how complete the data is.

Built only from the saved crawl state (checkpoints, catalog, image-read cache), so it can be
re-built at any time, also while or after a crawl that ran in several sessions.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
from typing import Any, Iterable

from concierge.crawler.discover import CategoryNode
from concierge.crawler.listing_crawler import latest_records
from concierge.crawler.parsers import canonical_product_url
from concierge.crawler.product_crawler import latest_products
from concierge.crawler.scope import CrawlScope
from concierge.crawler.store import DATA_DIR

REPORT_PATH = DATA_DIR / "crawl_report.json"
COMPLETENESS_FIELDS = ("category_path", "specs", "brand", "price_lkr", "description", "qa", "rating",
                       "image_paths", "image_read")


def _rate(attempted: int, succeeded: int) -> dict[str, Any]:
    return {"attempted": attempted, "succeeded": succeeded, "failed": attempted - succeeded,
            "success_rate": round(100 * succeeded / attempted, 1) if attempted else None}


def _filled(value: Any) -> bool:
    return value not in (None, "", [], {})


def _completeness(products: list[dict[str, Any]]) -> dict[str, float | None]:
    n = len(products)
    return {f: (round(100 * sum(_filled(p.get(f)) for p in products) / n, 1) if n else None)
            for f in COMPLETENESS_FIELDS}


def _error_type(error: str) -> str:
    head = error.split(" ", 1)[0]
    return head if head.isdigit() else error.split(":", 1)[0][:40]


def product_l1(tree: dict[str, CategoryNode], listing_records: Iterable[dict[str, Any]],
               scope: CrawlScope) -> dict[str, str]:
    """Canonical product URL → the in-scope L1 it was selected from (leaf listings, then feed patterns)."""
    out: dict[str, str] = {}
    for lid, r in sorted(latest_records(listing_records).items()):
        node = tree.get(lid)
        if node is None or node.children or r.get("error"):
            continue
        for card in r.get("cards") or []:
            url = canonical_product_url(card["url"])
            if url:
                out.setdefault(url, lid.split("/", 1)[0])
    return out


def build_report(
    tree: dict[str, CategoryNode],
    listing_records: Iterable[dict[str, Any]],
    product_records: Iterable[dict[str, Any]],
    image_records: Iterable[dict[str, Any]],
    image_reads: dict[str, dict[str, Any]],
    *,
    faq_pages: list[dict[str, Any]],
    catalog: list[dict[str, Any]],
    scope: CrawlScope,
    total_seconds: float | None = None,
) -> dict[str, Any]:
    listings = latest_records(list(listing_records))
    products = latest_products(list(product_records))
    images = {r["id"]: r for r in image_records}

    by_level = Counter(str(n.level) for n in tree.values())
    in_scope = sum(1 for n in tree.values() if n.id.split("/", 1)[0] in scope.include_l1)

    # which L1 each catalog product belongs to
    l1_of = product_l1(tree, listings.values(), scope)
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in catalog:
        l1 = l1_of.get(p["url"])
        if l1 is None:
            patterns = {**scope.feed_l1_patterns, **scope.link_l1_patterns}
            l1 = next((k for k, pat in patterns.items() if pat in p["id"].lower()), "other")
        groups[l1].append(p)
    order = [l1 for l1 in scope.include_l1 if l1 in groups] + sorted(set(groups) - set(scope.include_l1))

    # image reads (main image of each product with pictures)
    main_hashes = [r["image_hashes"][0] for r in images.values() if r.get("image_hashes")]
    entries = [image_reads[h] for h in dict.fromkeys(main_hashes) if h in image_reads]
    secs = [e["seconds"] for e in entries if e.get("seconds") is not None]
    models = Counter(e.get("model") for e in entries if e.get("model"))

    errors = [(kind, r.get("url") or r.get("listing_id"), r["error"])
              for kind, recs in (("listing", listings.values()), ("product", products.values()))
              for r in recs if r.get("error")]

    return {
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "scope": {"include_l1": scope.include_l1, "leaf_cap": scope.leaf_cap,
                  "max_products_per_l1": scope.max_products_per_l1, "max_products_total": scope.max_products_total},
        "category_tree": {"nodes": len(tree), "by_level": dict(sorted(by_level.items())), "in_scope_nodes": in_scope},
        "pages": {
            "listings": _rate(len(listings), sum(1 for r in listings.values() if not r.get("error"))),
            "products": _rate(len(products), sum(1 for r in products.values() if not r.get("error"))),
            "images": _rate(len(images), sum(1 for r in images.values() if r.get("image_status") != "failed")),
            "faq": {"succeeded": len(faq_pages)},
        },
        "catalog_products": len(catalog),
        "products_per_l1": {l1: len(groups[l1]) for l1 in order},
        "image_status": dict(Counter(r.get("image_status") for r in images.values())),
        "field_completeness": {
            "overall": _completeness(catalog),
            "per_l1": {l1: _completeness(groups[l1]) for l1 in order},
        },
        "image_read": {
            "model": models.most_common(1)[0][0] if models else None,
            "read": sum(1 for e in entries if e.get("status") == "ok"),
            "invalid": sum(1 for e in entries if e.get("status") == "invalid"),
            "pending": len(dict.fromkeys(main_hashes)) - len(entries),
            "avg_seconds": round(sum(secs) / len(secs), 2) if secs else None,
        },
        "errors": {
            "count_by_type": dict(Counter(_error_type(e) for _, _, e in errors)),
            "first": [{"kind": k, "where": w, "error": e} for k, w, e in errors[:20]],
        },
        "total_seconds": total_seconds,
    }
