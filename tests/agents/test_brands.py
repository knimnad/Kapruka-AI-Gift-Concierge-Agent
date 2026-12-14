"""find_brand: the product's real brand from its brand field, its specs, or a known brand in its name, image or text."""
from __future__ import annotations

from concierge.agents.brands import find_brand


def p(**kw) -> dict:
    return {"name": "Gift box", "brand": "Kapruka", "seller": "Kapruka", "description": "", "specs": {}, **kw}


def test_a_real_brand_field_wins():
    assert find_brand(p(brand="JBL", seller="Browns")) == ("JBL", "brand field")


def test_the_shop_or_seller_name_is_not_a_brand():
    assert find_brand(p(brand="Browns", seller="Browns")) == (None, None)
    assert find_brand(p()) == (None, None)


def test_specs_brand_is_cleaned_and_capitalised():
    assert find_brand(p(specs={"Brand": "CALVIN KLEIN"})) == ("Calvin Klein", "specs")
    got = find_brand(p(specs={"Brand": "Mallika Hemachandra Jewellers, established in 1968, known for quality"}))
    assert got == ("Mallika Hemachandra", "specs")  # the known brand inside the value


def test_specs_values_that_are_not_brands_are_ignored():
    assert find_brand(p(specs={"Brand": "No Brand"})) == (None, None)
    assert find_brand(p(specs={"Brand": "rectangular woven label with the word SPORT"})) == (None, None)


def test_a_known_brand_in_the_name():
    assert find_brand(p(name="HiFuture Altus Wireless Bluetooth Speaker - ALTUS")) == ("HiFuture", "product name")


def test_a_known_brand_written_on_the_product_image():
    p1 = p(name="Chocolate gift box", image_read={"text_on_product": "Ferrero Rocher"})
    assert find_brand(p1) == ("Ferrero Rocher", "image")


def test_a_known_brand_in_the_description():
    assert find_brand(p(description="Smooth Lindt Excellence dark chocolate bar.")) == ("Lindt", "description")


def test_compatible_devices_in_the_description_are_not_the_brand():
    assert find_brand(p(name="Fast charger", description="Compatible with Samsung and Xiaomi phones.")) == (None, None)


def test_ambiguous_words_are_not_brands():
    assert find_brand(p(name="Apple and orange fruit basket", description="fresh cinnamon rolls")) == (None, None)


def test_a_known_brand_inside_a_specs_value_is_used_as_it_is():
    assert find_brand(p(specs={"Brand": "M&M's chocolate, a popular choice"})) == ("M&M's", "specs")
