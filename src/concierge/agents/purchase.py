"""How to buy on Kapruka (2026-12-14): the ordering steps, written by code from Kapruka's own pages.

User test: "how can I purchase?" went to the FAQ search, found no page about it and answered "I'm sorry, I couldn't
confirm the answer". The steps are on Kapruka's crawled pages (`HOW_TO_BUY_SOURCES`, checked by a test):
- foods FAQ: add to cart, enter the delivery address to see delivery times and fees, review the order, pay;
- watches and jewellery FAQ: enter the recipient address at checkout and add a greeting message;
- office locations: order by phone 1337, 24/7 hotline +94117551111.
The agent cannot place orders: it says so and links the product page.
"""
from __future__ import annotations

from concierge.memory.short_term import ShownProduct

HOW_TO_BUY_SOURCES = [
    "https://www.kapruka.com/shop/foods-faq/",
    "https://www.kapruka.com/shop/watches_jewelry-faq/",
    "https://www.kapruka.com/contactUs/officeLocations.jsp",
]
PHONE = "You can also order by phone on 1337, or call Kapruka's 24/7 hotline +94 11 755 1111."
CANNOT_ORDER = "I can't place the order for you, but these steps take only a few minutes."


def _price(p: ShownProduct) -> str:
    return f" (LKR {p.price_lkr:,.0f})" if p.price_lkr else ""


def _later_steps(district: str | None, first: int) -> list[str]:
    where = f" in {district}" if district else ""
    return [f"{first}. Add it to your cart.",
            f"{first + 1}. At checkout, enter the recipient's delivery address{where} to see the delivery dates and "
            "fees. You can add a greeting message there too.",
            f"{first + 2}. Check the order summary and complete the payment."]


def purchase_steps(district: str | None) -> str:
    """The short steps added under an answer whose product cards are shown."""
    lines = ['How to buy it on Kapruka:', '1. Tap "View on kapruka.com" on the product card.',
             *_later_steps(district, 2), PHONE]
    return "\n".join(lines)


def purchase_answer(products: list[ShownProduct], district: str | None) -> str:
    """The whole reply to "how can I buy it?": the product link(s), the steps and the phone numbers."""
    linked = [p for p in products if p.url]
    if len(linked) == 1:
        p = linked[0]
        head = f"Here's how to buy the {p.name}{_price(p)} on Kapruka:"
        first = [f"1. Open its page: {p.url}"]
    elif linked:
        head = "Here's how to buy one of them on Kapruka:"
        first = ["1. Open the page of the one you like:", *(f"   - the {p.name}{_price(p)}: {p.url}" for p in linked)]
    else:
        head = "Here's how to buy a gift on Kapruka:"
        first = ["1. Open the product's page on kapruka.com (tell me who it is for and I'll help you find one)."]
    return "\n".join([head, *first, *_later_steps(district, 2), "", PHONE, CANNOT_ORDER])
