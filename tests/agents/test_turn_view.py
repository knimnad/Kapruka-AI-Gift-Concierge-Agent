"""turn_view: the read-only UI view of one turn (product cards, FAQ badges)."""
from __future__ import annotations

from datetime import date, datetime
from zoneinfo import ZoneInfo

from concierge.agents.turn_view import faq_view, product_cards
from concierge.agents.types import AgentState, CatalogResult, DeliveryResult, Draft, FaqResult, LogisticsResult
from concierge.memory.long_term import CatalogHit

NOW = datetime(2026, 12, 9, 9, tzinfo=ZoneInfo("Asia/Colombo"))


def _state(**kw) -> AgentState:
    return AgentState(user_id="u1", session_id="s1", message="m", now=NOW, **kw)


def test_product_cards_follow_the_draft_and_carry_photo_stock_and_delivery():
    hits = [
        CatalogHit(id="a", score=0.9, ingredients_verified=True,
                   payload={"name": "Choco Cake", "price_lkr": 4280, "image_url": "https://img/a.jpg",
                            "availability": "in_stock", "url": "https://www.kapruka.com/a"}),
        CatalogHit(id="b", score=0.8, ingredients_verified=False, payload={"name": "Roses"}),
    ]
    per = {"a": DeliveryResult(district="Kandy", feasible=True, earliest_date=date(2026, 12, 12), reason="ok")}
    state = _state(catalog=CatalogResult(hits=hits), logistics=LogisticsResult(per_product=per))
    cards = product_cards(Draft(answer="x", product_ids=["b", "a", "missing"]), state)
    assert [c.id for c in cards] == ["b", "a"]
    a = cards[1]
    assert a.image_url == "https://img/a.jpg" and a.availability == "in_stock" and a.price_lkr == 4280
    assert a.delivery is not None and a.delivery.feasible is True and a.delivery.earliest_date == date(2026, 12, 12)
    assert cards[0].delivery is None and cards[0].image_url is None


def test_faq_view_marks_cache_and_live_web():
    url = "https://www.kapruka.com/shop/faq"
    view = faq_view(_state(faq=FaqResult(sources=[url], cag_hit=True)))
    assert view is not None and view.sources == [url] and view.from_cache is True and view.live_web is False
    assert faq_view(_state()) is None
