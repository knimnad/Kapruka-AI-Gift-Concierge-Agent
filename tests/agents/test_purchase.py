"""How to buy (2026-12-14): "how can I purchase?" gets Kapruka's real ordering steps, not "I couldn't confirm".

The steps come from Kapruka's own crawled pages (data/faq_pages.json): the step-by-step order flow, the recipient
address and greeting message at checkout, and order by phone. The agent cannot place orders itself.
"""
from __future__ import annotations

import json

from concierge.agents.purchase import HOW_TO_BUY_SOURCES, purchase_answer, purchase_steps
from concierge.config import PROJECT_ROOT
from concierge.memory.short_term import ShownProduct

DOLL = ShownProduct(id="d1", name="Pink Bunny Doll", price_lkr=2300, url="https://www.kapruka.com/lk/buyonline/doll/kid/d1")
BEAR = ShownProduct(id="d2", name="Teddy Bear", price_lkr=1770, url="https://www.kapruka.com/lk/buyonline/bear/kid/d2")


def test_one_product_gets_its_link_and_the_steps():
    text = purchase_answer([DOLL], "Anuradhapura")
    assert text.startswith("Here's how to buy the Pink Bunny Doll (LKR 2,300) on Kapruka:")
    assert DOLL.url in text and "Add it to your cart" in text
    assert "delivery address in Anuradhapura" in text and "greeting message" in text
    assert "1337" in text and "+94 11 755 1111" in text
    assert "can't place the order" in text


def test_several_products_each_get_a_link():
    text = purchase_answer([DOLL, BEAR], None)
    assert "the one you like" in text and DOLL.url in text and BEAR.url in text and "LKR 1,770" in text


def test_no_product_yet_still_gets_the_steps():
    text = purchase_answer([], None)
    assert "Add it to your cart" in text and "find one" in text


def test_the_short_steps_point_to_the_card_button():
    text = purchase_steps("Kandy")
    assert 'Tap "View on kapruka.com" on the product card' in text and "delivery address in Kandy" in text


def test_every_step_is_on_kaprukas_crawled_pages():
    pages = {p["url"]: p["markdown"] for p in json.loads((PROJECT_ROOT / "data" / "faq_pages.json").read_text(
        encoding="utf-8"))}
    for url in HOW_TO_BUY_SOURCES:
        assert url in pages, url
    text = " ".join(pages[u] for u in HOW_TO_BUY_SOURCES)
    for fact in ("add them to your cart", "Enter the delivery address to see available delivery times and fees",
                 "greeting message", "Complete payment", "Order by phone 1337", "+94117551111"):
        assert fact in text, fact
