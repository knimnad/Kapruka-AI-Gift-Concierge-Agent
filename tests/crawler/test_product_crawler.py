from __future__ import annotations

import asyncio
import json

from concierge.crawler.product_crawler import build_catalog, crawl_products, latest_products, write_catalog
from concierge.crawler.store import JsonlCheckpoint

from .conftest import BASE, fx
from .fakes import FakeTransport, fake_fetcher
from .test_parsers import CAKE_URL, LIQUOR_URL, CATALOG_KEYS

CAKE = fx("product_amari_cake.html")
LIQUOR = fx("product_liquor.html")


def run(fetcher, urls, scope, ckpt, raw_dir):
    asyncio.run(crawl_products(fetcher, urls, scope, ckpt, raw_dir=raw_dir))


def test_products_resume_and_no_duplicates(tmp_path, scope):
    variants = [
        CAKE_URL,
        CAKE_URL.replace("/lk/buyonline/", "/buyonline/").replace("/kid/cakeahc00104", "/KID/CAKEAHC00104"),
        CAKE_URL + "?utm_source=x",
    ]
    ck = JsonlCheckpoint(tmp_path / "products.jsonl")
    f = fake_fetcher({CAKE_URL: CAKE, LIQUOR_URL: LIQUOR}, scope)
    run(f, variants + [LIQUOR_URL], scope, ck, tmp_path / "raw")
    assert sorted(f.transport.calls) == sorted([CAKE_URL, LIQUOR_URL])  # once per canonical URL
    recs = list(ck.records())
    assert [r["id"] for r in recs] == ["cakeahc00104", "ef_pc_liqu0v713pod00053"]

    again = FakeTransport({CAKE_URL: CAKE, LIQUOR_URL: LIQUOR})
    f2 = fake_fetcher({}, scope)
    f2.transport = again
    run(f2, variants + [LIQUOR_URL], scope, ck, tmp_path / "raw")
    assert again.calls == []
    assert len(list(ck.records())) == 2


def test_failed_product_recorded(tmp_path, scope):
    gone = f"{BASE}/lk/buyonline/gone/kid/gone001"
    empty = f"{BASE}/lk/buyonline/empty/kid/empty001"
    ck = JsonlCheckpoint(tmp_path / "products.jsonl")
    pages = {CAKE_URL: CAKE, gone: 404, empty: "<html><body><p>Sorry, this page is not available</p></body></html>"}
    run(fake_fetcher(pages, scope), [gone, empty, CAKE_URL], scope, ck, tmp_path / "raw")
    recs = {r["url"]: r for r in ck.records()}
    assert recs[gone]["error"] and "404" in recs[gone]["error"]
    assert recs[empty]["error"] == "no product data on page"
    assert recs[CAKE_URL].get("error") is None and recs[CAKE_URL]["name"]

    # failed pages are tried again on the next run, finished ones are not
    retry = FakeTransport({gone: 404, empty: 404})
    f = fake_fetcher({}, scope)
    f.transport = retry
    run(f, [gone, empty, CAKE_URL], scope, ck, tmp_path / "raw")
    assert sorted(retry.calls) == sorted([gone, empty])


def test_raw_snapshot_limit_per_group(tmp_path, scope):
    s = scope.model_copy(update={"raw_snapshots_per_group": 2})
    urls = [f"{BASE}/lk/buyonline/cake-{i}/kid/cakeahc0010{i}" for i in range(4)]
    raw = tmp_path / "raw"
    ck = JsonlCheckpoint(tmp_path / "products.jsonl")
    run(fake_fetcher({u: CAKE for u in urls[:3]}, s), urls[:3], s, ck, raw)
    run(fake_fetcher({urls[3]: CAKE, LIQUOR_URL: LIQUOR}, s), [urls[3], LIQUOR_URL], s, ck, raw)
    files = sorted(p.name for p in raw.iterdir())
    # same item group "cakes": only 2 kept, also across a resume; the liquor group gets its own
    assert files == ["cakeahc00100.html", "cakeahc00101.html", "ef_pc_liqu0v713pod00053.html"]
    assert (raw / "cakeahc00100.html").read_text(encoding="utf-8") == CAKE


def product(pid: str, sku: str | None, url: str, **extra) -> dict:
    return {"id": pid, "sku": sku, "url": url, "name": pid, "price_lkr": 1000.0, **extra}


def test_build_catalog_attaches_memberships_and_defaults():
    u1 = f"{BASE}/lk/buyonline/a/kid/a1"
    u2 = f"{BASE}/lk/buyonline/a-copy/kid/a2"   # same SKU as a1, other URL
    u3 = f"{BASE}/lk/buyonline/b/kid/b1"
    records = [
        product("b1", "B1", u3),
        product("a1", "SKU-A", u1, image_urls=["x"]),
        product("a2", "SKU-A", u2),
        {"url": f"{BASE}/lk/buyonline/c/kid/c1", "error": "HTTP 500"},
        product("b1", "B1", u3, name="newer"),             # a re-crawl: the latest record wins
    ]
    mem = {u1: ["Cakes > Birthday"], u2: ["Cakes > Chocolate", "Cakes > Birthday"]}
    images = [{"id": "a1", "image_paths": ["data/images/a1_0.jpg"], "image_hashes": ["h1"], "image_status": "ok"}]
    reads = {"h1": {"read": {"caption": "a cake"}, "model": "m", "seconds": 1.0, "status": "ok"}}

    cat = build_catalog(records, mem, images, reads)
    assert [p["id"] for p in cat] == ["a1", "b1"]
    a, b = cat
    assert a["listing_memberships"] == ["Cakes > Birthday", "Cakes > Chocolate"]
    assert a["image_paths"] == ["data/images/a1_0.jpg"] and a["image_status"] == "ok"
    assert a["image_read"] == {"caption": "a cake"}
    assert b["name"] == "newer"
    assert b["listing_memberships"] == [] and b["image_paths"] == []
    assert b["image_status"] == "missing" and b["image_read"] is None


def test_build_catalog_invalid_read_and_no_sku():
    u1, u2 = f"{BASE}/lk/buyonline/a/kid/a1", f"{BASE}/lk/buyonline/b/kid/b1"
    images = [{"id": "a1", "image_paths": ["p"], "image_hashes": ["h1"], "image_status": "ok"}]
    reads = {"h1": {"read": None, "model": "m", "seconds": 1.0, "status": "invalid"}}
    cat = build_catalog([product("a1", None, u1), product("b1", None, u2), product("a1", None, u1)], {}, images, reads)
    assert [p["id"] for p in cat] == ["a1", "b1"]  # no SKU: de-duplicated by URL
    assert cat[0]["image_read"] is None


def test_minimal_sold_out_page_is_kept(tmp_path, scope):
    # Review Focus 1 through the whole pipeline: no specs, rating, images or ld+json, sold out -> still a product
    html = ("<html><head><title>x</title><meta property='product:price:amount' content='2500'>"
            "<meta property='product:price:currency' content='LKR'>"
            "<meta property='product:availability' content='out of stock'></head>"
            "<body><h1> Plain Mug </h1></body></html>")
    ck = JsonlCheckpoint(tmp_path / "products.jsonl")
    run(fake_fetcher({CAKE_URL: html}, scope), [CAKE_URL], scope, ck, tmp_path / "raw")
    (rec,) = build_catalog(ck.records(), {})
    assert rec["name"] == "Plain Mug" and rec["price_lkr"] == 2500.0 and rec["availability"] == "out_of_stock"
    assert rec["specs"] == {} and rec["rating"] is None and rec["image_urls"] == []


def test_page_without_price_is_not_a_product():
    # live 2026-12-08: 13 removed products redirected to a category page (title as name,
    # breadcrumb, no price) and were saved as products
    u1, u2 = f"{BASE}/lk/buyonline/a/kid/a1", f"{BASE}/lk/buyonline/b/kid/b1"
    redirected = product("b1", "B1", u2, name="Toys Online In Sri Lanka: Cars, Trains, Dolls, Figures",
                         price={"amount": 14.26, "currency": "USD"}, price_lkr=None)
    latest = latest_products([product("a1", "A1", u1), redirected])
    assert latest[u2]["error"] == "no product data on page" and latest[u1].get("error") is None
    assert [p["id"] for p in build_catalog([product("a1", "A1", u1), redirected], {})] == ["a1"]


def test_write_catalog_has_all_spec_keys(tmp_path, scope):
    ck = JsonlCheckpoint(tmp_path / "products.jsonl")
    run(fake_fetcher({CAKE_URL: CAKE}, scope), [CAKE_URL], scope, ck, tmp_path / "raw")
    path = tmp_path / "catalog.json"
    write_catalog(build_catalog(ck.records(), {CAKE_URL: ["Cakes"]}, [], {}), path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert len(data) == 1
    extra = {"listing_memberships", "image_paths", "image_status", "image_read"}
    assert set(CATALOG_KEYS) | extra <= set(data[0])
    assert "raw_snapshot" not in data[0] and "error" not in data[0]


def test_build_catalog_adds_labelled_bullets_to_specs():
    u = f"{BASE}/lk/buyonline/c/kid/c1"
    rec = {**product("c1", "C1", u), "specs": {"Weight": "1 KG"},
           "bullets": ["Weight: 2 KG", "Ingredients: Flour, Sugar", "Tasty"]}
    (p,) = build_catalog([rec], {})
    assert p["specs"] == {"Weight": "1 KG", "Ingredients": "Flour, Sugar"}  # the specs table wins
    assert p["spec_keys_from_bullets"] == ["Ingredients"]
