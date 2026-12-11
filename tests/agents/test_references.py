"""Code resolves "the first / second / last one" against the products shown in this chat (chat flow 2026-12-11)."""
from __future__ import annotations

from datetime import datetime

import pytest

from concierge.agents.references import resolve_refs
from concierge.memory.short_term import ShownProduct, Turn

AT = datetime(2026, 12, 11, 9)


def turn(*ids):
    return Turn(user="u", assistant="a", shown_products=[ShownProduct(id=i, name=i.upper()) for i in ids], at=AT)


THREE_THEN_ONE = [turn("phone", "speaker", "keyboard"), turn("phone")]


@pytest.mark.parametrize("message,expected", [
    ("Tell me more about the first one", ["phone"]),
    ("Can the second one reach Kandy by Friday?", ["speaker"]),  # the last answer showed one: use the one before
    ("is the 3rd option nut free?", ["keyboard"]),
    ("I'll take the last one", ["phone"]),
    ("what about number 2?", ["speaker"]),
])
def test_ordinals_pick_one_product_from_the_latest_turn_that_has_it(message, expected):
    assert resolve_refs(message, ["phone", "speaker", "keyboard"], THREE_THEN_ONE) == expected


def test_last_year_is_not_an_ordinal():
    assert resolve_refs("same as last year", [], THREE_THEN_ONE) == []


def test_without_an_ordinal_the_router_ids_are_kept_only_if_shown_in_this_chat():
    assert resolve_refs("can it reach Galle?", ["phone", "ghost", "phone"], THREE_THEN_ONE) == ["phone"]


def test_an_ordinal_past_every_list_falls_back_to_the_router_ids():
    assert resolve_refs("the fifth one", ["speaker"], THREE_THEN_ONE) == ["speaker"]


def test_no_products_shown_means_no_references():
    assert resolve_refs("the first one", ["x"], [turn()]) == []
