"""Rules config: the three YAML files load into strict models and hold the spec's values."""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from concierge.ingest.rules_config import load_tag_rules, load_taxonomy, normalise

SPEC_FAMILIES = {
    "cakes_bakery", "chocolates_sweets", "flowers_plants", "fruit_veg", "food_restaurant", "grocery",
    "hampers_combos", "wine_spirits", "clothing", "fashion_accessories", "jewellery_watches", "beauty_fragrance",
    "health_wellness", "electronics", "home_lifestyle", "toys_kids", "baby_mother", "books_stationery",
    "sports_fitness", "personalized_gifts", "vouchers", "religious", "pet_care", "automobile", "other",
}


def test_families_are_exactly_the_spec_list():
    assert set(load_taxonomy().families) == SPEC_FAMILIES


def test_food_and_beauty_flags():
    fam = load_taxonomy().families
    assert {f for f, d in fam.items() if d.food} == {
        "cakes_bakery", "chocolates_sweets", "food_restaurant", "grocery", "hampers_combos", "fruit_veg"}
    assert {f for f, d in fam.items() if d.beauty} == {"beauty_fragrance", "health_wellness"}
    assert "allergens" in fam["fruit_veg"].attributes  # design §5.7: fruit baskets mention nuts


def test_every_category_rule_points_to_a_known_family():
    t = load_taxonomy()
    assert all(r.family in t.families for r in t.category_rules)


def test_price_bands_are_the_design_values():
    assert load_taxonomy().price_bands == {"budget": 0, "mid": 3000, "premium": 10000, "luxury": 25000}


def test_nut_words_cover_the_spec_list():
    nuts = set(load_tag_rules().allergens["nuts"])
    assert {"nut", "nuts", "almond", "cashew", "walnut", "peanut", "pistachio", "hazelnut", "pecan",
            "macadamia", "praline", "marzipan", "nougat"} <= nuts


def test_normalise_maps_synonyms():
    r = load_tag_rules()
    assert normalise(" Peanuts ", r) == "nuts"
    assert normalise("NUT", r) == "nuts"
    assert normalise("Dark Chocolate", r) == "dark chocolate"  # no synonym: just cleaned


def test_unknown_key_fails_loudly(tmp_path):
    p = tmp_path / "t.yaml"
    p.write_text("families: {}\nbogus: 1\n")
    with pytest.raises(ValidationError):
        load_taxonomy(p)
