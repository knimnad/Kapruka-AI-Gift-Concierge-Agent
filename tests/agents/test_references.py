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


def named(*pairs):
    return Turn(user="u", assistant="a", shown_products=[ShownProduct(id=i, name=n) for i, n in pairs], at=AT)


DOLL = named(("softtoy001319", "Pink Bunny Ear Dress Girl Plush Doll - 16 Inch"))


@pytest.mark.parametrize("message", [
    "this is fine I need to purchase it and deliver before 20th december can I",  # live 2026-12-14
    "I mean this doll is good I need to purchase it and deliver it to anuradhapura before 20th december",
    "can it reach Kandy by Friday?",
    "I'll take that one",
])
def test_a_message_that_points_back_means_the_product_just_shown(message):
    from concierge.agents.references import points_back
    assert points_back(message, [DOLL]) == ["softtoy001319"]


@pytest.mark.parametrize("message", [
    "make it cheaper",                     # a new search with the same kind
    "show me other dolls",
    "is there something similar?",
    "I want to gift her a doll",           # no word pointing back
    "can it be a watch instead?",
    "this time I need a perfume",          # names a new kind of gift
])
def test_a_message_asking_for_something_new_does_not_point_back(message):
    from concierge.agents.references import points_back
    assert points_back(message, [DOLL]) == []


def test_pointing_back_after_several_products_picks_the_named_one_or_all():
    from concierge.agents.references import points_back
    two = named(("d1", "Pink Bunny Plush Doll"), ("w1", "Casio Watch for Men"))
    assert points_back("I like this watch, can it reach Galle?", [two]) == ["w1"]
    assert points_back("can it reach Galle?", [two]) == ["d1", "w1"]  # the writer asks which one
    assert points_back("can it reach Galle?", [two, named()]) == []  # only the turn right before counts
