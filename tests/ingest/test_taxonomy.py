"""Taxonomy mapping (CLAUDE.md 2a Step 1): Kapruka category + listings → family, type, occasions, vendor…"""
from __future__ import annotations

import json

from concierge.config import PROJECT_ROOT
from concierge.ingest.taxonomy import category_prefixes, map_product, unmapped_paths

DATA = PROJECT_ROOT / "data"


def p(path, listings=(), name="x"):
    return {"category_path": list(path), "listing_memberships": list(listings), "name": name}


def test_hilton_cakes_vendor():
    assert map_product(p(["Cakes", "Hilton Cakes"])).vendor == "Hilton"
    t = map_product(p(["Cakes", "Colombo Hilton", "Gateaux"]))
    assert (t.family, t.vendor) == ("cakes_bakery", "Colombo Hilton")
    assert t.source["family"] == "breadcrumb"


def test_birthday_flowers_listing_gives_occasion():
    t = map_product(p(["Flowers"], ["Flowers > Birthday Flowers"]))
    assert t.family == "flowers_plants" and "birthday" in t.occasions
    assert t.source["occasions"] == "listing"


def test_container_l1_takes_family_from_level_two():
    t = map_product(p(["Anniversary Products", "Jewellery"]))
    assert t.family == "jewellery_watches" and "anniversary" in t.occasions
    assert map_product(p(["Giftset", "Gift Sets For Her"])).gender == "female"
    m = map_product(p(["To+mother Products", "Cosmetics"]))
    assert (m.family, m.gender, m.relations) == ("beauty_fragrance", "female", ["mother"])


def test_container_without_level_two_uses_listings_then_name():
    assert map_product(p(["Bouquet Products"], ["Flowers > Flower Bouquets"])).family == "flowers_plants"
    t = map_product(p(["Bouquet Products"], [], name="Red Rose Bouquet"))
    assert t.family == "flowers_plants" and t.source["family"] == "name"


def test_unknown_path_is_other_and_reported():
    prods = [p(["Mystery", "Thing"])]
    assert map_product(prods[0]).family == "other"
    assert unmapped_paths(prods)["Mystery > Thing"] == 1


def test_category_prefixes_every_level():
    assert category_prefixes(["Cakes", "Kapruka Cakes", "Loaf Cakes"]) == [
        "Cakes", "Cakes > Kapruka Cakes", "Cakes > Kapruka Cakes > Loaf Cakes"]
    assert category_prefixes([]) == []


def test_product_type_longest_keyword_wins():
    assert map_product(p(["Electronics", "Wearable Technology"], name="Amazfit Smart Watch")).product_type == "smart_watch"
    assert map_product(p(["Cakes", "Kapruka Cakes"], name="Chocolate Gateau 1kg")).product_type == "gateau"
    assert map_product(p(["Perfumes", "Men`s Perfumes"], name="Denver Caliber")).product_type == "perfume"


def test_gender_conflict_gives_none():
    t = map_product(p(["Perfumes"], ["Perfumes > Men`s Perfumes", "Perfumes > Women`s Perfumes"]))
    assert t.gender is None


def test_listing_words_are_whole_words():
    t = map_product(p(["Flowers"], ["Flowers > Wholesale"]))
    assert "on_sale" not in t.collections and "wholesale" in t.collections


def test_every_real_l1_is_mapped():
    prods = json.loads((DATA / "catalog.json").read_text("utf-8"))
    missing = unmapped_paths(prods)
    assert sum(missing.values()) / len(prods) < 0.02, missing.most_common(10)


def test_catch_all_listing_group_gives_no_occasions():
    # a card listed in every card sub-type gets its occasion from its own name, not from all 14 siblings
    kinds = ["Birthday Cards", "Wedding Cards", "Sympathy And Condolence Cards", "Get Well Soon Cards",
             "Thank You Cards", "New Year Cards", "Valentine`s Day Cards", "Miss You Cards",
             "Father`s Day Cards", "Women`s Day Cards", "Friendship Day Cards", "I Am Sorry Cards"]
    listings = [f"Personalized Gifts > Personalized Greeting Cards > {k}" for k in kinds]
    t = map_product(p(["Personalized Gifts", "Personalized Greeting Cards"], listings,
                      name="Customized Happy Birthday Greeting Card"))
    assert t.occasions == ["birthday"]


def test_small_listing_group_still_gives_occasions():
    listings = ["Flowers > Birthday Flowers", "Flowers > Anniversary Flowers", "Flowers > Red Roses"]
    t = map_product(p(["Flowers", "Bouquets"], listings, name="Rose Bouquet"))
    assert {"birthday", "anniversary"} <= set(t.occasions)


def test_product_type_must_belong_to_family():
    cake = map_product(p(["Cakes", "Kapruka Cakes"], name="Double Devilled Chocolate Cake"))
    assert cake.family == "cakes_bakery" and cake.product_type == "cake"
    bar = map_product(p(["Chocolates"], name="Galaxy Smooth Milk Chocolate 110g"))
    assert bar.product_type != "mobile_phone"


def test_liquor_paths_are_wine_spirits_with_drink_type():
    whisky = map_product(p(["Liquor", "Local Liquor"], name="OLD KEG Whisky 750ML"))
    wine = map_product(p(["Liquor", "Wine", "International"], name="Jacobs Creek Merlot 750ml"))
    assert (whisky.family, whisky.product_type) == ("wine_spirits", "spirits")
    assert (wine.family, wine.product_type) == ("wine_spirits", "wine")
    assert wine.source["family"] == "breadcrumb"
