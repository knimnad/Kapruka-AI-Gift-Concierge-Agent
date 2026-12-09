from __future__ import annotations

from concierge.crawler.discover import build_tree
from concierge.crawler.report import build_report

from .conftest import BASE
from .test_listing_crawler import pid, rec

CAKES = f"{BASE}/lk/online/cakes"
FLOWERS = f"{BASE}/lk/online/flowers"


def product(n: int, **kw) -> dict:
    base = {"id": f"id{n}", "sku": f"ID{n}", "url": pid(n), "name": f"P{n}", "category_path": ["Cakes"],
            "specs": {}, "brand": None, "price_lkr": 1000.0, "description": "d", "qa": [], "rating": None,
            "image_paths": [], "image_read": None}
    return {**base, **kw}


def toy():
    tree = build_tree([CAKES, f"{CAKES}/price/a", FLOWERS])
    # the flowers page failed once (429) and worked on the retry: the latest record wins
    listings = [rec("cakes", [1, 2]), rec("cakes/a", [1, 2]), rec("flowers", [], error="429 HTTP 429"),
                rec("flowers", [3])]
    products = [
        product(1, specs={"Weight": "1 kg"}, brand="Kapruka", image_paths=["a.jpg"], image_read={"caption": "c"}),
        product(2, specs={"Flavour": "Choc"}, rating=4.5, image_paths=["b.jpg"]),
        product(3, category_path=["Flowers"], description=None),
        {"url": pid(9), "error": "404 HTTP 404"},
    ]
    images = [{"id": "id1", "image_paths": ["a.jpg"], "image_hashes": ["h1"], "image_status": "ok"},
              {"id": "id2", "image_paths": ["b.jpg"], "image_hashes": ["h2"], "image_status": "ok"},
              {"id": "id3", "image_paths": [], "image_hashes": [], "image_status": "failed"}]
    reads = {"h1": {"read": {"caption": "c"}, "model": "qwen2.5vl:3b", "seconds": 9.0, "status": "ok"}}
    return tree, listings, products, images, reads


def test_report_overall_numbers(scope):
    tree, listings, products, images, reads = toy()
    catalog = [p for p in products if not p.get("error")]
    r = build_report(tree, listings, products, images, reads, faq_pages=[{"url": "u"}], catalog=catalog,
                     scope=scope.model_copy(update={"include_l1": ["cakes", "flowers"], "feed_l1_patterns": {}}),
                     total_seconds=3600.0)
    assert r["category_tree"]["nodes"] == 3 and r["category_tree"]["by_level"] == {"1": 2, "2": 1}
    assert r["pages"]["listings"] == {"attempted": 3, "succeeded": 3, "failed": 0, "success_rate": 100.0}
    assert r["pages"]["products"] == {"attempted": 4, "succeeded": 3, "failed": 1, "success_rate": 75.0}
    assert r["pages"]["images"]["failed"] == 1
    assert r["pages"]["faq"]["succeeded"] == 1
    fc = r["field_completeness"]["overall"]
    assert fc["specs"] == 66.7 and fc["brand"] == 33.3 and fc["price_lkr"] == 100.0 and fc["description"] == 66.7 and fc["image_read"] == 33.3
    assert r["catalog_products"] == 3
    assert r["image_read"]["model"] == "qwen2.5vl:3b" and r["image_read"]["read"] == 1
    assert r["image_read"]["pending"] == 1 and r["image_read"]["avg_seconds"] == 9.0
    assert r["errors"]["count_by_type"] == {"404": 1}
    assert r["total_seconds"] == 3600.0


def test_report_per_l1_split(scope):
    tree, listings, products, images, reads = toy()
    catalog = [p for p in products if not p.get("error")]
    r = build_report(tree, listings, products, images, reads, faq_pages=[], catalog=catalog,
                     scope=scope.model_copy(update={"include_l1": ["cakes", "flowers"], "feed_l1_patterns": {}}))
    assert r["products_per_l1"] == {"cakes": 2, "flowers": 1}
    per = r["field_completeness"]["per_l1"]
    assert per["cakes"]["specs"] == 100.0 and per["flowers"]["specs"] == 0.0
    assert per["flowers"]["description"] == 0.0


def test_report_groups_link_l1_products_by_pattern(scope):
    tree, listings, products, images, reads = toy()
    whisky = {**[p for p in products if not p.get("error")][0], "id": "ef_pc_liqu0v713pod00053",
              "url": "https://www.kapruka.com/lk/buyonline/old-keg/kid/ef_pc_liqu0v713pod00053"}
    catalog = [p for p in products if not p.get("error")] + [whisky]
    s = scope.model_copy(update={"include_l1": ["cakes", "flowers", "liquor"], "feed_l1_patterns": {},
                                 "link_l1_patterns": {"liquor": "liqu"}})
    r = build_report(tree, listings, products, images, reads, faq_pages=[], catalog=catalog, scope=s)
    assert r["products_per_l1"] == {"cakes": 2, "flowers": 1, "liquor": 1}
