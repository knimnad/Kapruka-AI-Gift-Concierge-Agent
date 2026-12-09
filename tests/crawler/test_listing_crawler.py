from __future__ import annotations

import asyncio

import pytest

from concierge.crawler.discover import build_tree
from concierge.crawler.listing_crawler import (
    apply_menu_names,
    crawl_listings,
    listing_name,
    memberships,
    select_products,
)
from concierge.crawler.store import JsonlCheckpoint

from .conftest import BASE
from .fakes import FakeTransport, fake_fetcher

CAKES = f"{BASE}/lk/online/cakes"
KC = f"{CAKES}/price/kapruka_cakes"
BDAY = f"{KC}/lanka/birthday"
LOVE = f"{KC}/lanka/love_and_romance"
FLOWERS = f"{BASE}/lk/online/flowers"


def pid(n: int | str) -> str:
    return f"{BASE}/lk/buyonline/p-{n}/kid/id{n}"


def card(n: int | str) -> str:
    return (
        f'<div class="catalogueV2Repeater"><a href="/lk/buyonline/p-{n}/kid/ID{n}">'
        f'<div class="catalogueV2heading">Product {n}</div></a>'
        f'<span class="catalogueV2converted">Rs. 1,000</span></div>'
    )


def page(ids, menu: dict[str, str] | None = None) -> str:
    links = "".join(f'<a href="{u}">{t}</a>' for u, t in (menu or {}).items())
    return f"<html><body><nav>{links}</nav>{''.join(card(i) for i in ids)}</body></html>"


@pytest.fixture
def tree():
    return build_tree([CAKES, KC, BDAY, LOVE, FLOWERS])


@pytest.fixture
def small_scope(scope):
    return scope.model_copy(update={"include_l1": ["cakes", "flowers"], "feed_l1_patterns": {}})


def rec(listing_id: str, ids, name: str | None = None, error: str | None = None) -> dict:
    return {
        "listing_id": listing_id,
        "url": "",
        "listing_name": name or listing_id,
        "cards": [{"url": pid(i), "product_id": f"id{i}", "name": None, "price_lkr": None, "image_url": None}
                  for i in ids],
        "menu_names": {},
        "error": error,
    }


# ---------- crawling ----------

def test_crawl_listings_records_every_in_scope_page(tmp_path, tree, small_scope):
    pages = {CAKES: page([1]), KC: page([1, 2]), BDAY: page([2, 3]), LOVE: page([3]), FLOWERS: page([9])}
    f = fake_fetcher(pages, small_scope)
    ck = JsonlCheckpoint(tmp_path / "listings.jsonl")
    asyncio.run(crawl_listings(f, tree, small_scope, ck))
    recs = {r["listing_id"]: r for r in ck.records()}
    assert set(recs) == {"cakes", "cakes/kapruka_cakes", "cakes/kapruka_cakes/birthday",
                         "cakes/kapruka_cakes/love_and_romance", "flowers"}
    b = recs["cakes/kapruka_cakes/birthday"]
    assert b["listing_name"] == "Cakes > Kapruka Cakes > Birthday" and b["error"] is None
    assert [c["url"] for c in b["cards"]] == [pid(2), pid(3)]


def test_listings_resume_skips_done(tmp_path, tree, small_scope):
    pages = {CAKES: page([1]), KC: page([1]), BDAY: page([2]), LOVE: page([3]), FLOWERS: page([9])}
    ck = JsonlCheckpoint(tmp_path / "listings.jsonl")
    first = FakeTransport(pages)
    f1 = fake_fetcher({}, small_scope)
    f1.transport = first
    # first run stops after two pages (simulated by pre-writing them as done)
    ck.append(rec("cakes", [1]), key="cakes")
    ck.append(rec("flowers", [9]), key="flowers")
    asyncio.run(crawl_listings(f1, tree, small_scope, ck))
    assert sorted(first.calls) == sorted([KC, BDAY, LOVE])

    second = FakeTransport(pages)
    f2 = fake_fetcher({}, small_scope)
    f2.transport = second
    asyncio.run(crawl_listings(f2, tree, small_scope, ck))
    assert second.calls == []


def test_listing_error_recorded_not_raised(tmp_path, tree, small_scope):
    pages = {CAKES: page([1]), KC: 500, BDAY: page([2]), LOVE: page([3]), FLOWERS: page([9])}
    ck = JsonlCheckpoint(tmp_path / "listings.jsonl")
    asyncio.run(crawl_listings(fake_fetcher(pages, small_scope), tree, small_scope, ck))
    recs = {r["listing_id"]: r for r in ck.records()}
    assert len(recs) == 5
    assert recs["cakes/kapruka_cakes"]["error"] and recs["cakes/kapruka_cakes"]["cards"] == []
    assert recs["cakes/kapruka_cakes/birthday"]["error"] is None

    # a later run retries only the failed page
    retry = FakeTransport({KC: page([1])})
    f = fake_fetcher({}, small_scope)
    f.transport = retry
    asyncio.run(crawl_listings(f, tree, small_scope, ck))
    assert retry.calls == [KC]


def test_feed_l1_listing_pages_not_crawled(tmp_path, tree, small_scope):
    s = small_scope.model_copy(update={"feed_l1_patterns": {"flowers": "liqu"}})
    pages = {CAKES: page([1]), KC: page([1]), BDAY: page([2]), LOVE: page([3])}
    f = fake_fetcher(pages, s)
    asyncio.run(crawl_listings(f, tree, s, JsonlCheckpoint(tmp_path / "l.jsonl")))
    assert FLOWERS not in f.transport.calls


# ---------- names ----------

def test_apply_menu_names_exact_url_and_skips_generic(tree):
    records = [{**rec("cakes/kapruka_cakes", []), "menu_names": {
        f"{BDAY}/": "Birthday Cakes!",                        # trailing slash still matches
        LOVE: "Love And Romance (78)",                       # product count removed
        CAKES: "All Items",                                   # generic label: ignored
        f"{KC}/lanka/mini_%2f_bento_cakes": "Mini / Bento",   # no such node: ignored
    }}]
    tree = apply_menu_names(tree, records)
    assert tree["cakes/kapruka_cakes/birthday"].name == "Birthday Cakes!"
    assert tree["cakes/kapruka_cakes/birthday"].name_source == "menu"
    assert tree["cakes/kapruka_cakes/love_and_romance"].name == "Love And Romance"
    assert tree["cakes"].name == "Cakes" and tree["cakes"].name_source == "slug"
    assert listing_name(tree, "cakes/kapruka_cakes/birthday") == "Cakes > Kapruka Cakes > Birthday Cakes!"


def test_memberships_merge_across_listings(tree):
    records = [
        rec("cakes/kapruka_cakes/birthday", [1, 2]),
        rec("cakes/kapruka_cakes/love_and_romance", [2]),
        rec("cakes", [2]),
        rec("flowers", [], error="HTTP 500"),
    ]
    m = memberships(records, tree)
    assert m[pid(2)] == ["Cakes", "Cakes > Kapruka Cakes > Birthday", "Cakes > Kapruka Cakes > Love And Romance"]
    assert m[pid(1)] == ["Cakes > Kapruka Cakes > Birthday"]
    # a parent page only tags products also found in a leaf under it: a landing page that shows a
    # promotion (product 7, found in no Cakes leaf) must not tag it "Cakes"
    m = memberships(records + [rec("cakes/kapruka_cakes", [2, 7]), rec("cakes", [1, 7])], tree)
    assert m[pid(1)] == ["Cakes", "Cakes > Kapruka Cakes > Birthday"]
    assert "Cakes > Kapruka Cakes" in m[pid(2)]
    assert pid(7) not in m
    # without a tree the names stored in the records are used
    assert memberships(records)[pid(1)] == ["cakes/kapruka_cakes/birthday"]


# ---------- selection ----------

def two_leaf_tree():
    return build_tree([f"{CAKES}/price/a", f"{CAKES}/price/b"])


def test_select_caps_and_round_robin(scope):
    s = scope.model_copy(update={"include_l1": ["cakes"], "leaf_cap": 40, "max_products_per_l1": 20,
                                 "max_products_total": 2000, "feed_l1_patterns": {}})
    records = [rec("cakes/a", [f"a{i}" for i in range(50)]), rec("cakes/b", [f"b{i}" for i in range(5)])]
    urls = select_products(records, two_leaf_tree(), s)
    assert len(urls) == 20 and len(set(urls)) == 20
    assert all(pid(f"b{i}") in urls for i in range(5))
    assert sum("/p-a" in u for u in urls) == 15
    assert urls[:4] == [pid("a0"), pid("b0"), pid("a1"), pid("b1")]


def test_select_leaf_cap(scope):
    s = scope.model_copy(update={"include_l1": ["cakes"], "leaf_cap": 3, "max_products_per_l1": 100,
                                 "feed_l1_patterns": {}})
    records = [rec("cakes/a", [f"a{i}" for i in range(50)]), rec("cakes/b", [])]
    assert select_products(records, two_leaf_tree(), s) == [pid("a0"), pid("a1"), pid("a2")]


def test_select_respects_total_cap(scope):
    tree = build_tree([f"{CAKES}/price/a", f"{FLOWERS}/price/f"])
    s = scope.model_copy(update={"include_l1": ["cakes", "flowers"], "leaf_cap": 40, "max_products_per_l1": 30,
                                 "max_products_total": 10, "feed_l1_patterns": {}})
    records = [rec("cakes/a", [f"a{i}" for i in range(30)]), rec("flowers/f", [f"f{i}" for i in range(30)])]
    urls = select_products(records, tree, s)
    assert len(urls) == 10
    # the total cap is shared fairly: a late L1 is not starved
    assert sum("/p-f" in u for u in urls) == 5


def test_select_dedupes_product_in_two_leaves(scope):
    s = scope.model_copy(update={"include_l1": ["cakes"], "leaf_cap": 40, "max_products_per_l1": 100,
                                 "feed_l1_patterns": {}})
    records = [rec("cakes/a", [1, 2, 3]), rec("cakes/b", [2, 3, 4])]
    urls = select_products(records, two_leaf_tree(), s)
    assert sorted(urls) == sorted(pid(i) for i in [1, 2, 3, 4])


def test_select_ignores_parent_pages_and_errors(scope):
    tree = build_tree([CAKES, f"{CAKES}/price/a"])
    s = scope.model_copy(update={"include_l1": ["cakes"], "feed_l1_patterns": {}})
    records = [rec("cakes", [99]), rec("cakes/a", [1], error="timeout"), rec("cakes/a", [2])]
    assert select_products(records, tree, s) == [pid(2)]  # the latest record for a page wins


def test_select_feed_l1_uses_feed_urls(scope):
    tree = build_tree([CAKES, f"{BASE}/lk/online/liquor/price/whisky"])
    s = scope.model_copy(update={"include_l1": ["cakes", "liquor"], "leaf_cap": 40, "max_products_per_l1": 2,
                                 "feed_l1_patterns": {"liquor": "liqu"}})
    feed = [
        f"{BASE}/lk/buyonline/old-keg/kid/ef_pc_liqu0v713pod00053",
        f"{BASE}/buyonline/arrack/KID/ef_pc_LIQU0v713pod00060?x=1",
        f"{BASE}/lk/buyonline/cake/kid/cake00ka1",
        f"{BASE}/lk/buyonline/gin/kid/ef_pc_liqu0v713pod00070",
    ]
    urls = select_products([rec("cakes", [1])], tree, s, feed_urls=feed)
    # canonical URLs, only ids matching the pattern, capped at max_products_per_l1
    assert urls == [pid(1), f"{BASE}/lk/buyonline/old-keg/kid/ef_pc_liqu0v713pod00053",
                    f"{BASE}/lk/buyonline/arrack/kid/ef_pc_liqu0v713pod00060"]


def test_scope_feed_patterns_loaded(scope):
    assert scope.feed_l1_patterns == {}  # the product feeds hold no liquor ids
    assert scope.link_l1_patterns == {"liquor": "liqu"}  # user decision 2026-12-09: liquor without the age click


def test_select_link_l1_uses_matching_page_links(scope):
    liquor = f"{BASE}/lk/online/liquor"
    tree = build_tree([CAKES, f"{liquor}/price/wine", f"{liquor}/price/beer"])
    s = scope.model_copy(update={"include_l1": ["cakes", "liquor"], "leaf_cap": 40, "max_products_per_l1": 150,
                                 "feed_l1_patterns": {}, "link_l1_patterns": {"liquor": "liqu"}})
    whisky = f"{BASE}/lk/buyonline/old-keg/kid/ef_pc_liqu0v713pod00053"
    merlot = f"{BASE}/lk/buyonline/merlot/kid/ef_pc_liqu0v713pod00173"
    records = [rec("cakes", [1]),
               {**rec("liquor", []), "product_links": [whisky, pid(9)]},         # parent page counts too
               {**rec("liquor/wine", []), "product_links": [merlot, whisky]},
               {**rec("liquor/beer", []), "product_links": [f"{BASE}/lk/buyonline/x/kid/cake55"]}]
    # only ids with the pattern: a cake link shown on a liquor page is not liquor
    assert select_products(records, tree, s) == [pid(1), whisky, merlot]


def test_crawl_listings_stores_product_links(tmp_path, tree, small_scope):
    extra = '<a href="/lk/buyonline/gin/kid/ef_pc_liqu0v713pod00070">Gin</a>'
    pages = {CAKES: page([1]), KC: page([1]).replace("</body>", extra + "</body>"), BDAY: page([2]),
             LOVE: page([3]), FLOWERS: page([4])}
    ck = JsonlCheckpoint(tmp_path / "l.jsonl")
    asyncio.run(crawl_listings(fake_fetcher(pages, small_scope), tree, small_scope, ck))
    by_id = {r["listing_id"]: r for r in ck.records()}
    assert by_id["cakes/kapruka_cakes"]["product_links"] == [f"{BASE}/lk/buyonline/gin/kid/ef_pc_liqu0v713pod00070"]
    assert by_id["cakes"]["product_links"] == []
