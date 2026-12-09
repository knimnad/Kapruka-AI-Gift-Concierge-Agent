from __future__ import annotations

import json

from concierge.crawler.discover import build_tree, save_tree
from concierge.crawler.parsers import parse_product
from concierge.crawler.run import State, selected_urls, stage_catalog, stage_minutes, stage_report

from .conftest import fx
from .test_listing_crawler import BDAY, CAKES, KC, LOVE, rec
from .test_parsers import CAKE_URL, CATALOG_KEYS, LIQUOR_URL


def test_stage_catalog_writes_full_records(tmp_path):
    state = State(tmp_path / "data" / "crawl_state")
    tree_path = tmp_path / "data" / "taxonomy_raw.json"
    save_tree(build_tree([CAKES, KC, BDAY, LOVE]), tree_path)
    listing = rec("cakes/kapruka_cakes/birthday", [])
    listing["cards"] = [{"url": CAKE_URL, "product_id": "cakeahc00104", "name": None, "price_lkr": None,
                         "image_url": None}]
    listing["menu_names"] = {BDAY: "Birthday Cakes"}
    state.listings.append(listing, key=listing["listing_id"])
    state.products.append(parse_product(fx("product_amari_cake.html"), CAKE_URL), key=CAKE_URL)
    state.products.append(parse_product(fx("product_liquor.html"), LIQUOR_URL), key=LIQUOR_URL)
    state.products.append({"url": "x", "error": "404"}, key="x")

    n = stage_catalog(state, tree_path, tmp_path / "catalog.json")
    data = json.loads((tmp_path / "catalog.json").read_text(encoding="utf-8"))
    assert n == 2 and len(data) == 2
    extra = {"listing_memberships", "image_paths", "image_status", "image_read"}
    assert all(CATALOG_KEYS | extra <= set(p) for p in data)
    cake = next(p for p in data if p["id"] == "cakeahc00104")
    assert cake["listing_memberships"] == ["Cakes > Kapruka Cakes > Birthday Cakes"]
    assert json.loads(tree_path.read_text(encoding="utf-8"))["cakes/kapruka_cakes/birthday"]["name_source"] == "menu"


def test_selection_saved_once_and_sample(tmp_path, scope):
    state = State(tmp_path / "crawl_state")
    tree_path = tmp_path / "taxonomy_raw.json"
    save_tree(build_tree([f"{CAKES}/price/a"]), tree_path)
    state.listings.append(rec("cakes/a", [1, 2, 3]), key="cakes/a")
    s = scope.model_copy(update={"include_l1": ["cakes"], "feed_l1_patterns": {}})
    assert len(selected_urls(state, s, tree_path, sample=2)) == 2
    assert len(json.loads(state.selected.read_text(encoding="utf-8"))) == 3
    # later listing records do not change a saved selection (a resumed crawl keeps its products)
    state.listings.append(rec("cakes/a", [7, 8, 9, 10]), key="cakes/a")
    assert len(selected_urls(state, s, tree_path, sample=None)) == 3


def test_stage_report_and_minutes(tmp_path, scope):
    state = State(tmp_path / "data" / "crawl_state")
    tree_path = tmp_path / "data" / "taxonomy_raw.json"
    save_tree(build_tree([CAKES, KC, BDAY, LOVE]), tree_path)
    state.products.append(parse_product(fx("product_amari_cake.html"), CAKE_URL), key=CAKE_URL)
    stage_catalog(state, tree_path, tmp_path / "catalog.json")
    state.root.mkdir(parents=True, exist_ok=True)
    state.log.write_text(
        "x | INFO | === stage listings finished in 10.5 min ===\n"
        "x | INFO | === stage listings finished in 2.0 min ===\n"
        "x | INFO | === stage products finished in 30.0 min ===\n", encoding="utf-8")
    assert stage_minutes(state.log) == {"listings": 12.5, "products": 30.0}
    state.robots.write_text("User-agent: *\nContent-Signal: search=yes, ai-input=yes, ai-train=no\nAllow: /\n",
                            encoding="utf-8")
    r = stage_report(state, scope, tree_path, catalog_path=tmp_path / "catalog.json",
                     faq_path=tmp_path / "none.json", report_path=tmp_path / "crawl_report.json")
    assert r["catalog_products"] == 1 and r["total_seconds"] == 2550.0
    assert r["robots"]["content_signal"]["ai-train"] == "no"
    assert json.loads((tmp_path / "crawl_report.json").read_text(encoding="utf-8"))["stage_minutes"]["products"] == 30.0


def test_add_l1_extends_a_saved_selection_without_changing_it(tmp_path, scope):
    # user decision 2026-12-09: add the liquor products that are visible without the age pop-up
    state = State(tmp_path / "crawl_state")
    tree_path = tmp_path / "taxonomy_raw.json"
    liquor = CAKES.replace("/cakes", "/liquor")
    save_tree(build_tree([f"{CAKES}/price/a", f"{liquor}/price/wine"]), tree_path)
    state.listings.append(rec("cakes/a", [1, 2, 3]), key="cakes/a")
    s = scope.model_copy(update={"include_l1": ["cakes"], "feed_l1_patterns": {}})
    before = selected_urls(state, s, tree_path, sample=None)
    state.listings.append(rec("liquor/wine", [71, 72]), key="liquor/wine")
    s2 = s.model_copy(update={"include_l1": ["cakes", "liquor"]})
    after = selected_urls(state, s2, tree_path, sample=None, add_l1=["liquor"])
    assert after[:3] == before and len(after) == 5 and all("/id7" in u for u in after[3:])
    assert json.loads(state.selected.read_text(encoding="utf-8")) == after
    assert selected_urls(state, s2, tree_path, sample=None, add_l1=["liquor"]) == after  # no duplicates
