"""Keyword tag rules (CLAUDE.md §7 2a Steps 3-4, design §5.7)."""
from __future__ import annotations

from concierge.ingest.tag_rules import (
    age_range,
    colours,
    contains_food,
    flower_types,
    gender,
    ingredient_flags,
    tag_allergens,
    toxic_to_pets,
    volume_ml,
    weight_kg,
)


def food(text: str, specs: dict[str, str] | None = None, image: list[str] | None = None):
    return tag_allergens([("name", text)], specs or {}, image or [], needs_allergens=True)


def test_eggless_cake_not_tagged_eggs():
    t = food("Eggless chocolate cake made without eggs", {"Key Ingredients": "Flour, Sugar, Cocoa, Egg replacer"})
    assert "eggs" not in t.allergens


def test_no_allergen_words_and_no_ingredient_list_is_unknown():
    t = food("Ribbon celebration cake")
    assert t.allergens == ["unknown"]
    assert t.ingredients_verified is False
    assert t.source == "default"


def test_found_words_without_ingredient_list_keep_unknown():
    t = food("Rich butter cream cake")
    assert t.allergens == ["dairy", "unknown"]
    assert t.ingredients_verified is False
    assert t.source == "rules"


def test_ingredient_list_without_nuts_is_verified():
    t = tag_allergens([("specs", "Cake Flour, Sugar")], {"Ingredients": "Cake Flour, Sugar"}, [], True)
    assert "unknown" not in t.allergens and "nuts" not in t.allergens
    assert t.allergens == ["gluten"]
    assert t.ingredients_verified is True


def test_ingredient_list_with_nothing_found_is_empty_and_verified():
    t = tag_allergens([("specs", "Sugar, Cocoa Mass")], {"Ingredients": "Sugar, Cocoa Mass"}, [], True)
    assert t.allergens == [] and t.ingredients_verified is True


def test_cashew_in_ingredients_is_nuts():
    assert "nuts" in tag_allergens([("specs", "Sugar, Cashew, Raisins")], {"Key Ingredients": "Sugar, Cashew"}, [],
                                   True).allergens


def test_praline_marzipan_nougat_are_nuts():
    for word in ("praline", "marzipan", "nougat"):
        assert "nuts" in food(f"Chocolate {word} delight").allergens, word


def test_coconut_is_not_nuts():
    t = food("Coconut toffee and doughnut box", {"Key Ingredients": "Coconut, Sugar"})
    assert "nuts" not in t.allergens


def test_may_contain_is_separate():
    t = food("Milk chocolate bar. May contain traces of nuts.", {"Ingredients": "Sugar, Milk Powder, Cocoa"})
    assert t.may_contain == ["nuts"]
    assert "nuts" not in t.allergens
    assert "dairy" in t.allergens


def test_image_allergen_adds_with_image_source():
    t = tag_allergens([("name", "Celebration Cake")], {"Key Ingredients": "Sugar, Cocoa"}, ["nuts"], True)
    assert "nuts" in t.allergens
    assert t.source == "image"
    # image evidence never removes a text allergen
    t2 = tag_allergens([("name", "Butter Cake")], {"Key Ingredients": "Butter, Sugar"}, [], True)
    assert "dairy" in t2.allergens


def test_not_applicable_family_gets_empty_list():
    t = tag_allergens([("name", "Peanut shaped soft toy")], {}, ["nuts"], needs_allergens=False)
    assert t.allergens == [] and t.may_contain == []
    assert t.source == "not_applicable"


def test_ingredient_flags_alcohol_gelatin():
    flags = ingredient_flags([("name", "Rich fruit cake soaked in brandy"), ("specs", "Sugar, Gelatine")])
    assert flags == ["alcohol", "gelatin"]


def test_lilies_toxic_to_cat():
    assert toxic_to_pets([("name", "White Lilies Bouquet")]) == ["cat"]
    assert set(toxic_to_pets([("description", "Tulips in a vase")])) == {"cat", "dog"}
    assert toxic_to_pets([("name", "Red Roses Bouquet")]) == []


def test_age_weight_volume_patterns():
    assert age_range("Suitable for 3+ years") == {"min": 3, "max": None}
    assert age_range("Baby rattle for 0-12 months") == {"min": 0, "max": 1}
    assert age_range("Lovely gift") is None
    assert weight_kg("Weight: 1.0 KG") == 1.0
    assert weight_kg("Mars 50g") == 0.05
    assert volume_ml("Perfume 90ml") == 90
    assert volume_ml("Wine 0.75 L bottle") == 750


def test_contains_food_for_cake_and_flower_combo():
    assert contains_food("Love Combo", ["Combogifts", "Cake And Flower"], []) is True
    assert contains_food("Blue Teddy Bear 30cm", ["Soft Toys", "Teddy Bears"], ["Soft Toys > Teddy Bears"]) is False


def test_gender_words():
    assert gender([("name", "Perfect watch for her")]) == "female"
    assert gender([("name", "Gents leather wallet")]) == "male"
    assert gender([("name", "Watch for him and for her")]) is None
    assert gender([("name", "Ceramic mug")]) is None


def test_colours_and_flower_types_use_canonical_names():
    assert colours([("name", "Golden and gray vase"), ("image", "red")]) == ["gold", "grey", "red"]
    assert flower_types([("name", "Lily and rose bouquet")]) == ["lilies", "roses"]


def test_image_allergen_phrase_maps_to_its_group():
    t = tag_allergens([("name", "Baby Soap")], {"Ingredients": "Neem"}, ["almond oil", "egg", "honey"], True)
    assert "nuts" in t.allergens and "eggs" in t.allergens and t.source == "image"


def test_hazelnut_brands_are_nuts():
    for name in ("Ferrero Rocher 16 pieces", "Kinder Bueno bar", "Toblerone 100g"):
        assert "nuts" in food(name).allergens, name


def test_ignore_words_are_not_allergens():
    t = tag_allergens([("name", "Shea butter hand cream")], {}, [], True, ignore_words=["cream", "shea butter"])
    assert "dairy" not in t.allergens


def test_cream_desserts_are_dairy():
    # Manual check #9: the Key Ingredients line left these out, the bullets name them.
    for text in ("Mocha-kissed white chocolate crémeux", "Rich chocolate mousse", "dark chocolate ganache",
                 "white chocolate shavings"):
        assert "dairy" in food(text).allergens, text


def test_key_ingredients_line_makes_the_product_checked():
    # user decision 2026-12-09: a listed ingredient line with no allergen word is "checked and safe" for it
    t = tag_allergens([("specs", "Key Ingredients: Cake Flour, Sugar")], {"Key Ingredients": "Cake Flour, Sugar"},
                      [], True)
    assert t.allergens == ["gluten"]
    assert t.ingredients_verified is True


def test_summary_keys_setting_can_still_turn_a_line_into_a_summary():
    from concierge.ingest.rules_config import get_tag_rules
    rules = get_tag_rules().model_copy(update={"summary_ingredient_keys": ["Key Ingredients"]})
    t = tag_allergens([("specs", "Cake Flour, Sugar")], {"Key Ingredients": "Cake Flour, Sugar"}, [], True, rules)
    assert t.allergens == ["gluten", "unknown"] and t.ingredients_verified is False


def test_negation_only_cancels_its_own_phrase():
    # final review: "nut-free" must not hide the almonds named in the same text
    assert "nuts" in food("Nut-free sponge finished with almond flakes").allergens
    assert "nuts" not in food("Nut-free vanilla sponge").allergens
    assert "eggs" not in food("Eggless chocolate cake made without eggs").allergens
