"""Router: LLM JSON + code post-processing (design §5.2). Fake chat_json only."""
from __future__ import annotations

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
