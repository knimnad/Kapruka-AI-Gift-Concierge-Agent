"""Catalog enrichment (CLAUDE.md §7 2a, design §5.7)."""
from __future__ import annotations

import json

import pytest

from concierge.config import PROJECT_ROOT
from concierge.ingest.enrich import (
    EnrichLLMOutput,
    coverage_report,
    enrich_catalog,
    enrich_product,
    enrich_product_llm,
    llm_fallback_candidates,
)

CATALOG = PROJECT_ROOT / "data" / "catalog.json"


def prod(path, name="Item", listings=(), specs=None, description="", bullets=(), price=5000.0, image_read=None,
         pid="t001", **extra):
    p = {"id": pid, "name": name, "url": f"https://www.kapruka.com/x/{pid}", "category_path": list(path),
         "listing_memberships": list(listings), "specs": specs or {}, "description": description,
         "bullets": list(bullets), "qa": [], "price_lkr": price, "brand": "Kapruka", "availability": "in_stock",
         "image_read": image_read, "age_restricted": False}
    p.update(extra)
    return p


@pytest.mark.skipif(not CATALOG.exists(), reason="needs data/catalog.json")
def test_every_product_has_allergens_field():
    products = json.loads(CATALOG.read_text(encoding="utf-8"))
    for e in enrich_catalog(products):
        assert isinstance(e["allergens"], list), e["id"]
        assert isinstance(e["may_contain_allergens"], list), e["id"]
        assert "allergens" in e["tag_source"], e["id"]
        assert isinstance(e["ingredients_verified"], bool), e["id"]


def test_food_without_evidence_is_unknown_never_empty():
    e = enrich_product(prod(["Cakes", "Kapruka Cakes"], name="Celebration Ribbon Cake"))
    assert e["family"] == "cakes_bakery"
    assert e["allergens"] == ["unknown"]
    assert e["ingredients_verified"] is False
    assert e["tag_source"]["allergens"] == "default"


def test_flower_cake_combo_gets_allergens():
    e = enrich_product(prod(["Combogifts", "Cake And Flower"], name="Sweet Love Combo"))
    assert e["allergens"] != []
    assert "unknown" in e["allergens"]


def test_beauty_unknown_and_named_oil():
    plain = enrich_product(prod(["Perfumes", "Women`s Perfumes"], name="Bloom Eau De Parfum 100ml"))
    assert plain["allergens"] == ["unknown"]
    oil = enrich_product(prod(["Cosmetics"], name="Body Lotion", description="Enriched with sweet almond oil."))
    assert "nuts" in oil["allergens"]


def test_price_band_edges():
    bands = {2999: "budget", 3000: "mid", 9999.99: "mid", 10000: "premium", 25000: "luxury"}
    for price, band in bands.items():
        assert enrich_product(prod(["Flowers"], name="Bouquet", price=price))["price_band"] == band, price
    assert enrich_product(prod(["Flowers"], name="Bouquet", price=None))["price_band"] is None


def test_wine_family_always_age_restricted():
    e = enrich_product(prod(["Wine And Spirits"], name="Red Table Wine 750ml"))
    assert e["family"] == "wine_spirits"
    assert e["age_restricted"] is True


def test_same_day_only_with_evidence():
    yes = enrich_product(prod(["Flowers"], name="Bouquet", listings=["Flowers > Same Day Delivery"]))
    assert yes["same_day_available"] is True and yes["tag_source"]["same_day_available"] == "listing"
    no = enrich_product(prod(["Flowers"], name="Bouquet"))
    assert no["same_day_available"] is False and no["tag_source"]["same_day_available"] == "default"


def test_perishable_from_family():
    assert enrich_product(prod(["Cakes"], name="Cake"))["is_perishable"] is True
    assert enrich_product(prod(["Cakes"], name="Cake"))["needs_fast_delivery"] is True
    assert enrich_product(prod(["Electronics"], name="Speaker"))["is_perishable"] is False


def test_source_order_specs_before_description():
    e = enrich_product(prod(["Flowers"], name="Bouquet", specs={"Colour": "Pink"},
                            description="A lovely white wrapping."))
    assert e["colours"][0] == "pink"
    assert e["tag_source"]["colours"] == "specs"


def test_conflicting_ingredients_keep_both():
    e = enrich_product(prod(["Cakes"], name="Chocolate Cake", specs={"Key Ingredients": "Flour, Sugar, Buttercream"},
                            description="Finished with fresh whipping cream."))
    assert "buttercream" in e["ingredients"]
    assert "whipping cream" in e["ingredients"]
    assert "dairy" in e["allergens"]


def test_llm_fallback_off_makes_no_llm_call(monkeypatch):
    import concierge.ingest.enrich as enrich

    def boom(*a, **k):
        raise AssertionError("LLM must not be called")

    monkeypatch.setattr(enrich, "chat_json", boom)
    products = [prod(["Cakes"], name="Cake", pid="a"), prod(["Clothing"], name="Plain Shirt", pid="b")]
    enriched = enrich.enrich_catalog(products)
    assert enrich.apply_llm_fallback(enriched, enabled=False, sample=20) == 0


def test_coverage_report_counts():
    enriched = enrich_catalog([
        prod(["Flowers"], name="Red Roses Bouquet", pid="f1"),
        prod(["Flowers"], name="Bouquet", pid="f2"),
        prod(["Cakes"], name="Cake", pid="c1"),
    ])
    rep = coverage_report(enriched)
    colours = rep["per_attribute"]["colours"]["flowers_plants"]
    assert colours["filled"] == 1 and colours["total"] == 2
    assert colours["sources"] == {"name": 1}
    assert rep["llm_fallback_candidates"] == 1  # the cake has unknown allergens
    assert rep["unmapped_paths"] == {}


def test_dietary_negation_is_not_tagged():
    e = enrich_product(prod(["Cakes"], name="Black Forest Gateau", description="Not suitable for vegetarians."))
    assert "vegetarian" not in e["dietary"]
    s = enrich_product(prod(["Cakes"], name="Sugar Free Chocolate Cake"))
    assert "sugar_free" in s["dietary"]


def test_llm_merge_never_clears_unknown_and_only_adds():
    p = enrich_product(prod(["Cakes"], name="Cake"))

    def fake(messages, schema, **kw):
        assert kw.get("name") == "enrich_product_llm"
        return EnrichLLMOutput(allergens=["peanuts"], gender=None)

    out = enrich_product_llm(p, chat_json_fn=fake)
    assert out["allergens"] == ["unknown", "nuts"]
    assert out["tag_source"]["allergens"] == "llm"
    assert out["ingredients_verified"] is False


def test_llm_fallback_candidates_food_unknown_and_clothing_without_gender():
    enriched = enrich_catalog([prod(["Cakes"], name="Cake", pid="a"),
                               prod(["Clothing"], name="Plain Shirt", pid="b"),
                               prod(["Clothing"], name="Men's Shirt", pid="c"),
                               prod(["Electronics"], name="Speaker", pid="d")])
    assert llm_fallback_candidates(enriched) == ["a", "b"]


def test_toxic_to_pets_only_for_products_with_plants():
    toy = enrich_product(prod(["Toys", "Soft Toys"], name="Lily Unicorn Soft Toy"))
    assert toy["toxic_to_pets"] == []
    lotion = enrich_product(prod(["Cosmetics"], name="Aloe Hydration Body Lotion"))
    assert lotion["toxic_to_pets"] == []
    combo = enrich_product(prod(["Combogifts", "Cake And Flower"], name="Cake And Flower Bouquet Combo",
                                description="White lilies with a chocolate cake."))
    assert combo["toxic_to_pets"] == ["cat"]
    bouquet = enrich_product(prod(["Flowers"], name="Stargazer Lilies"))
    assert bouquet["toxic_to_pets"] == ["cat"]


def test_personal_care_product_gets_allergens():
    e = enrich_product(prod(["Baby", "Bath And Hygiene"], name="Khomba Baby Venivel Soap 5 In 1",
                            description="Blends neem, venivel and almond oil."))
    assert "nuts" in e["allergens"] and "unknown" in e["allergens"]


def test_beauty_cream_and_shea_butter_are_not_dairy():
    e = enrich_product(prod(["Cosmetics", "Body Care"], name="Shea Butter Hand Cream 50ml"))
    assert "dairy" not in e["allergens"] and e["allergens"] == ["unknown"]


def test_listings_spread_over_the_store_do_not_make_food():
    listings = [f"Personalized Gifts > Group {i}" for i in range(14)] + ["Personalized Gifts > Personalized Hampers"]
    e = enrich_product(prod(["Personalized Gifts", "Personalized Stationery", "Notebooks"],
                            name="Personalized Executive Leather Note Book", listings=listings))
    assert e["allergens"] == [] and e["tag_source"]["allergens"] == "not_applicable"
    combo = enrich_product(prod(["Flowers"], name="Rose Bouquet With Bear",
                                listings=["Combogifts > clothing and chocolates"]))
    assert "unknown" in combo["allergens"]


def test_site_boilerplate_does_not_tag_lilies():
    e = enrich_product(prod(["Flowers"], name="Rose Charm Bouquet",
                            description="From roses to lilies, Kapruka Flowers arranges fresh bouquets with same-day "
                                        "delivery in Colombo for orders placed by noon. Twelve pink roses."))
    assert e["toxic_to_pets"] == []


def test_books_and_dolls_get_a_type():
    assert enrich_product(prod(["Books", "Non Fiction"], name="Get A Life"))["product_type"] == "book"
    assert enrich_product(prod(["Toys", "Dolls And Dollhouses"], name="Sasha Magic Horse Princess"))[
        "product_type"] == "doll"


def test_allergen_coverage_counts_only_products_that_need_tags():
    enriched = enrich_catalog([
        prod(["Books"], name="Madol Doova", pid="b1"),
        prod(["Cakes"], name="Chocolate Cake", pid="c1"),
        prod(["Cakes"], name="Ribbon Cake", specs={"Ingredients": "Flour, Eggs"}, pid="c2"),
    ])
    per = coverage_report(enriched)["per_attribute"]["allergens"]
    assert "books_stationery" not in per          # a book needs no allergen tags: not "100 % known"
    assert per["cakes_bakery"]["filled"] == 1 and per["cakes_bakery"]["total"] == 2


def test_infant_formula_needs_allergen_tags():
    # final review C2: formula sat in "Baby > Food And Nutrition" with allergens [] and verified
    e = enrich_product(prod(["Baby", "Food And Nutrition"], name="COW GATE INFANT FORMULA 200G BIRTH TO 6 MONTHS",
                            image_read={"possible_allergens": ["Milk"], "visible_items": ["Infant Formula text"]}))
    assert "dairy" in e["allergens"] and e["ingredients_verified"] is False
    assert e["contains_food"] is True


def test_care_items_seen_in_the_photo_get_allergen_tags():
    e = enrich_product(prod(["Gift Products", "Baby", "Baby Gift Packs"], name="Khomba Baby Gift Pack - Pink",
                            image_read={"possible_allergens": ["nuts"],
                                        "visible_items": ["bottle of baby lotion", "bottle of baby soap"]}))
    assert "nuts" in e["allergens"] and e["ingredients_verified"] is False
    e = enrich_product(prod(["Books", "Offers"], name="Muddaraspalam: A Taste Tales Gift Set",
                            image_read={"possible_allergens": ["nuts"], "visible_items": ["book", "jar of dried fruits"]}))
    assert "nuts" in e["allergens"] and e["contains_food"] is True


def test_photo_allergen_alone_does_not_tag_jewellery():
    e = enrich_product(prod(["Jewellery"], name="Silver Heart Necklace",
                            image_read={"possible_allergens": ["nuts"], "visible_items": ["necklace", "gift box"]}))
    assert e["allergens"] == [] and e["tag_source"]["allergens"] == "not_applicable"
    assert e["contains_food"] is False


def test_contains_food_flag_marks_shared_food_in_any_family():
    roses_ferrero = enrich_product(prod(["Flowers"], name="Rose Royale 24 Red Roses Ferrero Rocher Gift Box"))
    roses = enrich_product(prod(["Flowers"], name="Scarvelle 12 Red Rose Bouquet"))
    cake = enrich_product(prod(["Cakes"], name="Ribbon Cake"))
    lotion = enrich_product(prod(["Cosmetics"], name="Shea Butter Hand Cream 50ml"))
    assert roses_ferrero["contains_food"] is True and cake["contains_food"] is True
    assert roses["contains_food"] is False and lotion["contains_food"] is False


def test_supplements_are_food():
    e = enrich_product(prod(["Pharmacy", "Vitamins And Supplements", "Weight Loss And Fitness Supplements"],
                            name="Vivamom Vanilla 400g"))
    assert e["contains_food"] is True and "unknown" in e["allergens"]


def test_ingredient_line_from_bullets_adds_allergens_but_does_not_verify():
    # Bullets are shop copy and often partial ("... and more"); only the page's specs table verifies.
    bullet = {"Ingredients": "Sugar, cocoa butter, milk powder, and more"}
    p = {**prod(["Chocolates"], name="Choco Bar", specs=bullet), "spec_keys_from_bullets": ["Ingredients"]}
    e = enrich_product(p)
    assert e["ingredients_verified"] is False and "unknown" in e["allergens"] and "dairy" in e["allergens"]
    table = enrich_product(prod(["Chocolates"], name="Choco Bar", specs={"Ingredients": "Sugar, cocoa butter"}))
    assert table["ingredients_verified"] is True and "unknown" not in table["allergens"]


@pytest.mark.parametrize("raw, sizes", [
    ("S - 80cm (32), M - 85cm (34), L - 90cm (36)", ["S", "M", "L"]),
    ("Small and Medium", ["S", "M"]),
    ("38, 39, 40", ["38", "39", "40"]),
    ("Free size", ["FREE SIZE"]),
    ("42 x 62 inches, with tassels finishing both ends", []),
    ("Height 45 inches x Length 39 inches x 2 layers", []),
])
def test_sizes_from_free_text_spec_keep_only_size_tokens(raw, sizes):
    e = enrich_product(prod(["Clothing"], name="Kurta", specs={"Size": raw}))
    assert e["sizes"] == sizes
