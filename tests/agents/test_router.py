"""Router: LLM JSON + code post-processing. Fake chat_json only."""
from __future__ import annotations

import json

from datetime import datetime
from zoneinfo import ZoneInfo

from concierge.agents.router import Router, clean_search_text, memory_brief
from concierge.llm.client import LLMError
from concierge.memory.recall import RecallResult
from concierge.memory.semantic import UserProfile
from concierge.memory.short_term import ShownProduct, Turn
from concierge.state import RouteDecision

NOW = datetime(2026, 12, 9, 10, tzinfo=ZoneInfo("Asia/Colombo"))


class Fake:
    def __init__(self, out):
        self.out, self.messages, self.kwargs = out, None, None

    def __call__(self, messages, schema, **kw):
        self.messages, self.kwargs = messages, kw
        if isinstance(self.out, Exception):
            raise self.out
        assert schema is RouteDecision
        return RouteDecision.model_validate(self.out)


def run(out, turns=None, profile=None, message="msg"):
    fake = Fake(out)
    r = Router(chat_json_fn=fake).run(message, RecallResult(), profile, turns or [], NOW)
    return r, fake


SISTER = UserProfile.model_validate({"recipients": {"sister": {
    "relation": "sister", "occasions": {"important_dates": [{"occasion": "birthday", "date": "02-03"}]}}}})


def test_a_date_the_message_never_gave_is_dropped():
    # eval S06 / S09: "Flowers for my sister's birthday" came back with today's date, so nothing could arrive
    r, _ = run({"intents": ["catalog_search"], "confidence": 0.9, "params": {"delivery_date": "2026-12-09"}},
               message="Flowers for my colleague")
    assert r.params.delivery_date is None
    r, _ = run({"intents": ["catalog_search"], "confidence": 0.9, "params": {"delivery_date": "2026-12-09"}},
               message="Flowers for my colleague today please")
    assert str(r.params.delivery_date) == "2026-12-09"
    r, _ = run({"intents": ["catalog_search"], "confidence": 0.9, "params": {"delivery_date": "2026-12-13"}},
               message="A cake for my wife this Sunday")
    assert str(r.params.delivery_date) == "2026-12-13"


def test_the_occasion_date_in_memory_is_the_default_delivery_date():
    out = {"intents": ["catalog_search"], "confidence": 0.9,
           "params": {"recipient": "sister", "occasion": "birthday", "delivery_date": "2026-12-09"}}
    r, _ = run(out, profile=SISTER, message="Flowers for my sister's birthday")
    assert str(r.params.delivery_date) == "2027-02-03"  # the next birthday, not today
    r, _ = run({**out, "params": {**out["params"], "delivery_date": "2026-12-11"}}, profile=SISTER,
               message="Flowers for my sister's birthday on Friday")
    assert str(r.params.delivery_date) == "2026-12-11"  # a day the customer said wins


def test_clean_search_text():
    assert clean_search_text("nut-free chocolate cake no eggs") == ("chocolate cake", ["nuts", "eggs"])
    assert clean_search_text("cake without peanuts or dairy") == ("cake", ["nuts", "dairy"])
    assert clean_search_text("cake for someone allergic to sesame") == ("cake for someone", ["sesame"])
    assert clean_search_text("red roses bouquet") == ("red roses bouquet", [])


def test_negative_words_cleaned_and_allergen_added():
    r, fake = run({"intents": ["catalog_search"], "confidence": 0.9,
                   "params": {"search_text": "chocolate cake no nuts", "constraints": {"exclude_allergens": []}}})
    assert r.params.search_text == "chocolate cake" and r.params.constraints.exclude_allergens == ["nuts"]
    assert fake.kwargs["name"] == "router"


def test_past_date_dropped_future_kept():
    r, _ = run({"intents": ["logistics_check"], "confidence": 0.9, "params": {"delivery_date": "2026-12-01"}})
    assert r.params.delivery_date is None
    r, _ = run({"intents": ["logistics_check"], "confidence": 0.9, "params": {"delivery_date": "2026-12-13"}},
               message="can it reach Kandy by Sunday?")
    assert str(r.params.delivery_date) == "2026-12-13"


def test_llm_error_is_direct_with_clarify():
    r, _ = run(LLMError("bad json"))
    assert r.intents == ["direct"] and r.confidence == 0.0 and r.clarify


def test_low_confidence_goes_direct():
    r, _ = run({"intents": ["logistics_check"], "confidence": 0.3, "clarify": "Which district is it for?"})
    assert r.intents == ["direct"] and r.clarify == "Which district is it for?"
    r, _ = run({"intents": ["catalog_search"], "confidence": 0.2})
    assert r.intents == ["direct"] and r.clarify


def test_low_confidence_faq_and_catalog_kept():
    r, _ = run({"intents": ["catalog_search", "faq"], "confidence": 0.4})
    assert set(r.intents) == {"faq", "catalog_search"}


def test_prompt_has_today_and_earlier_allergy():
    turns = [Turn(user="she's allergic to sesame", assistant="Noted, no sesame for your wife.", recipients=["wife"],
                  shown_products=[ShownProduct(id="c1", name="Choco Cake", price_lkr=4500)], at=NOW)]
    _, fake = run({"intents": ["catalog_search"], "confidence": 0.9}, turns=turns)
    text = "\n".join(m["content"] for m in fake.messages)
    assert "2026-12-09" in text and "Wednesday" in text
    assert '"Sunday": "2026-12-13"' in text  # the next 7 days, so "this Sunday" is a lookup, not arithmetic
    assert "allergic to sesame" in text and "Choco Cake" in text


def test_memory_brief_has_profile_facts():
    profile = UserProfile.model_validate({"user": {"district": "Colombo"}, "recipients": {"mother": {
        "relation": "mother", "aliases": ["amma"],
        "safety": {"allergies": [{"value": "nuts", "source": "seed", "added_at": "2026-01-01", "last_confirmed": "2026-01-01"}]},
        "past_gifts": [{"product_id": "f1", "name": "Rose Basket", "occasion": "birthday", "date": "2025-12-01"}]}}})
    brief = memory_brief(RecallResult(recipients=["mother"]), profile, [])
    assert "amma" in brief and "nuts" in brief and "Rose Basket" in brief


def test_clean_search_text_two_word_allergens_and_fillers():
    """Final review I3: never turn a negation into a positive search word."""
    for text, allergen in [("cake that has no tree nuts", "nuts"), ("cake allergic to tree nuts", "nuts"),
                           ("cake with no more nuts", "nuts"), ("cake not containing nuts", "nuts"),
                           ("avoid sea food hamper", "seafood"), ("chocolates without any peanuts", "nuts")]:
        cleaned, removed = clean_search_text(text)
        assert removed == [allergen], (text, removed)
        assert not set(cleaned.split()) & {"nuts", "nut", "peanuts", "tree", "sea", "food"}, (text, cleaned)


def test_router_prompt_maps_a_death_to_sympathy_and_never_invents_a_date():
    from concierge.llm.prompts import ROUTER_SYSTEM
    text = ROUTER_SYSTEM.text
    assert "passed away" in text and "sympathy" in text  # eval S10: the occasion was missed, romantic roses came back
    assert "null when the message gives no day or date" in text  # eval S06 / S09


def test_router_prompt_asks_for_a_short_reply():
    # 2026-12-10 latency: the router's output tokens are most of its time; empty keys get their defaults
    from concierge.llm.prompts import ROUTER_SYSTEM
    text = ROUTER_SYSTEM.text
    assert ROUTER_SYSTEM.version >= 4
    assert "Leave out every key that is null, false, empty or its default" in text
    assert "reasoning: at most 10 words" in text


def test_short_router_reply_still_names_the_allowed_intents_and_param_keys():
    # the v4 prompt's first try put "repeat_past_gift" in intents: the reply rule now lists both sets
    from concierge.llm.prompts import ROUTER_SYSTEM
    text = ROUTER_SYSTEM.text
    assert "intents: only catalog_search, faq, logistics_check, preference_update, direct" in text
    assert "params keys: recipient, district, occasion, delivery_date, search_text, constraints" in text


def test_a_flag_param_written_as_an_intent_is_moved_to_params():
    # gpt-4o-mini with the short v4 reply wrote intents ["catalog_search", "repeat_past_gift"]: a retry cost ~2 s
    from concierge.state import RouteDecision
    d = RouteDecision.model_validate({"intents": ["catalog_search", "repeat_past_gift"], "confidence": 0.9,
                                      "params": {"recipient": "wife"}})
    assert d.intents == ["catalog_search"] and d.params.repeat_past_gift is True and d.params.recipient == "wife"
    d = RouteDecision.model_validate({"intents": ["faq", "time_sensitive"], "confidence": 0.9})
    assert d.intents == ["faq"] and d.params.time_sensitive is True


def test_an_unknown_intent_still_fails_validation():
    import pytest
    from pydantic import ValidationError
    from concierge.state import RouteDecision
    with pytest.raises(ValidationError):
        RouteDecision.model_validate({"intents": ["shopping"], "confidence": 0.9})


def test_memory_brief_gives_the_family_of_each_shown_product():
    turns = [Turn(user="flowers for my sister", assistant="Here.", recipients=["sister"], at=NOW,
                  shown_products=[ShownProduct(id="f1", name="Pink Roses", family="flowers_plants", price_lkr=6000)])]
    brief = json.loads(memory_brief(RecallResult(), None, turns))
    assert brief["recent_turns"][0]["shown_products"][0]["family"] == "flowers_plants"


def test_router_prompt_resolves_shown_products_and_answers_to_a_question():
    from concierge.llm.prompts import ROUTER_SYSTEM
    text = ROUTER_SYSTEM.text
    assert "refers_to" in text and "the second one" in text
    assert "clarifying question" in text  # an answer to the last question is combined with the first message
    assert "families" in text and "cheaper" in text


def test_refers_to_nested_in_constraints_is_lifted():
    d = RouteDecision.model_validate({"intents": ["logistics_check"], "confidence": 0.9,
                                      "params": {"constraints": {"refers_to": ["p2"]}}})
    assert d.params.refers_to == ["p2"]


def test_router_prompt_flags_general_conversation_as_chit_chat():
    # 2026-12-14: "how are you?" / "are you real?" get one quick chat reply instead of Writer + Checker
    from concierge.llm.prompts import ROUTER_SYSTEM
    text = ROUTER_SYSTEM.text
    assert ROUTER_SYSTEM.version >= 6
    assert "chit_chat" in text and "how are you" in text and "are you a real person" in text
    assert "params keys: recipient, district, occasion, delivery_date, search_text, constraints" in text
    assert "refers_to, chit_chat" in text


def test_chit_chat_is_a_param_even_when_written_as_an_intent_or_nested():
    d = RouteDecision.model_validate({"intents": ["direct"], "confidence": 0.9, "params": {"chit_chat": True}})
    assert d.params.chit_chat is True
    d = RouteDecision.model_validate({"intents": ["direct", "chit_chat"], "confidence": 0.9})
    assert d.intents == ["direct"] and d.params.chit_chat is True
    d = RouteDecision.model_validate({"intents": ["direct"], "confidence": 0.9,
                                      "params": {"constraints": {"chit_chat": True}}})
    assert d.params.chit_chat is True
    assert RouteDecision.model_validate({"intents": ["direct"], "confidence": 0.9}).params.chit_chat is False


def test_router_prompt_v7_new_words_win_and_shown_products_are_skipped():
    # live chat 2026-12-14: "speakers, power banks" was dropped and the same 3 products came back 4 times
    from concierge.llm.prompts import ROUTER_SYSTEM
    text = ROUTER_SYSTEM.text
    assert ROUTER_SYSTEM.version >= 7
    assert "new kind" in text and "exclude_shown" in text and "budget_min_lkr" in text and "count" in text
    assert "refers_to, chit_chat, count, exclude_shown" in text


def test_asking_for_other_products_sets_exclude_shown_even_when_the_router_forgets():
    # live replay 2026-12-14: router v7 left exclude_shown out for "you showed this before ... some other"
    out = {"intents": ["catalog_search"], "confidence": 0.9, "params": {"search_text": "speakers"}}
    for msg in ["you showed this before gan you give some other in budget range",
                "show me different ones", "anything else?", "not these, something new please"]:
        assert run(out, message=msg)[0].params.exclude_shown, msg
    assert not run(out, message="speakers for my son")[0].params.exclude_shown
    faq = {"intents": ["faq"], "confidence": 0.9}
    assert not run(faq, message="any other payment methods?")[0].params.exclude_shown  # not a product search


def test_asking_for_a_brand_sets_prefer_brands():
    out = {"intents": ["catalog_search"], "confidence": 0.9, "params": {"search_text": "tech gadgets"}}
    for msg in ["any good brand products with world wide recognition", "branded headphones please",
                "famous brands only"]:
        assert run(out, message=msg)[0].params.prefer_brands, msg
    assert not run(out, message="speakers for my son")[0].params.prefer_brands
    from concierge.llm.prompts import ROUTER_SYSTEM
    assert ROUTER_SYSTEM.version >= 8 and "prefer_brands" in ROUTER_SYSTEM.text


def test_router_prompt_reads_before_a_date_as_the_day_before():
    from concierge.llm.prompts import ROUTER_SYSTEM
    assert ROUTER_SYSTEM.version >= 9 and "before 20 December" in ROUTER_SYSTEM.text


def test_router_prompt_never_turns_her_into_a_saved_recipient():
    from concierge.llm.prompts import ROUTER_SYSTEM
    assert ROUTER_SYSTEM.version >= 10 and "not a saved recipient" in ROUTER_SYSTEM.text


_DOLLS = [Turn(user="I want to gift her a doll", assistant="Here are dolls.", at=NOW, shown_products=[
    ShownProduct(id="d1", name="Pink Bunny Plush Doll", family="toys_kids", price_lkr=2300),
    ShownProduct(id="d2", name="Sophie Rag Doll", family="toys_kids", price_lkr=5800)])]


def test_a_budget_only_follow_up_keeps_the_last_kind_of_gift():
    # live 2026-12-14: "budget should be lower than LKR 5000" after dolls came back with no family: vouchers
    out = {"intents": ["catalog_search"], "confidence": 0.9, "params": {"search_text": "gift",
                                                                       "constraints": {"budget_max_lkr": 5000}}}
    for msg in ["budjet shoul be lower than LKr5000", "make it cheaper", "under 3000 please"]:
        r = run(out, turns=_DOLLS, message=msg)[0]
        assert r.params.constraints.families == ["toys_kids"], msg


def test_a_follow_up_naming_a_new_kind_or_with_families_is_left_alone():
    out = {"intents": ["catalog_search"], "confidence": 0.9, "params": {"search_text": "perfume"}}
    assert run(out, turns=_DOLLS, message="a perfume under 5000")[0].params.constraints.families == []
    fam = {"intents": ["catalog_search"], "confidence": 0.9, "params": {"constraints": {"families": ["electronics"]}}}
    assert run(fam, turns=_DOLLS, message="cheaper please")[0].params.constraints.families == ["electronics"]
    assert run(out, turns=[], message="under 5000")[0].params.constraints.families == []


def test_lower_than_a_budget_is_below_it():
    out = {"intents": ["catalog_search"], "confidence": 0.9, "params": {"constraints": {"budget_max_lkr": 5000}}}
    for msg in ["budjet shoul be lower than LKr5000", "less than 5,000", "below Rs. 5000", "under 5000"]:
        assert run(out, message=msg)[0].params.constraints.budget_max_lkr == 4999, msg
    for msg in ["up to 5000", "around 5000", "max 5000"]:
        assert run(out, message=msg)[0].params.constraints.budget_max_lkr == 5000, msg
