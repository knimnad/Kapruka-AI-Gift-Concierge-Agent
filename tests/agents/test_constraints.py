"""build_constraints: router constraints + recalled profile → one TurnConstraints."""
from __future__ import annotations

from concierge.agents.constraints import build_constraints, resolve_recipients
from concierge.memory.recall import RecallResult
from concierge.memory.semantic import UserProfile
from concierge.state import RouteDecision


def F(value: str, **kw) -> dict:
    return {"value": value, "source": "user_stated", "added_at": "2026-01-01", "last_confirmed": "2026-01-01", **kw}


def profile(**recipients: dict) -> UserProfile:
    return UserProfile.model_validate({"recipients": {k: {"relation": k, **v} for k, v in recipients.items()}})


def route(recipient: str | None = None, constraints: dict | None = None, occasion: str | None = None) -> RouteDecision:
    return RouteDecision.model_validate({"intents": ["catalog_search"], "confidence": 0.9,
                                         "params": {"recipient": recipient, "occasion": occasion,
                                                    "constraints": constraints or {}}})


def build(p: UserProfile, recipient: str | None = "wife", recalled: list[str] | None = None, **kw):
    return build_constraints(route(recipient, **kw), RecallResult(recipients=recalled or []), p)


def test_allergy_severity():
    p = profile(wife={"safety": {"allergies": [F("nuts", severity="severe"), F("sesame"), F("eggs", severity="mild")]}})
    c = build(p)
    assert set(c.exclude_allergens) == {"nuts", "sesame", "eggs"}
    assert set(c.exclude_allergens_strict) == {"nuts", "sesame"}


def test_household_allergy_is_separate():
    c = build(profile(wife={"safety": {"household_allergies": [F("nuts", member="son", severity="severe")]}}))
    assert c.household_exclude_allergens == ["nuts"] and "nuts" not in c.exclude_allergens


def test_avoid_alcohol_excludes_wine_spirits():
    c = build(profile(wife={"safety": {"avoid_ingredients": [F("alcohol")]}}))
    assert "alcohol" in c.exclude_ingredients and "wine_spirits" in c.exclude_families


def test_health_flags():
    assert "sugar_free" in build(profile(wife={"safety": {"health_flags": [F("diabetic")]}})).dietary
    c = build(profile(wife={"safety": {"health_flags": [F("pregnant")]}}))
    assert "alcohol" in c.exclude_ingredients and "wine_spirits" in c.exclude_families


def test_pollen_sensitive():
    c = build(profile(wife={"safety": {"pollen_or_fragrance_sensitive": True}}))
    assert c.exclude_fragrant and "flowers_plants" in c.exclude_families


def test_pets_colours_dietary_avoid_families():
    c = build(profile(wife={"safety": {"pets": [F("cat")], "dietary": [F("vegetarian")]},
                            "fit": {"disliked_colours": [F("black")], "avoid_families": [F("electronics")]}}))
    assert c.exclude_toxic_to_pets == ["cat"] and c.exclude_colours == ["black"]
    assert c.dietary == ["vegetarian"] and c.exclude_families == ["electronics"]


def test_age_restricted_only_for_adults():
    kid = profile(son={"age_group": "kids"})
    assert build(kid, "son", constraints={"allow_age_restricted": True}).allow_age_restricted is False
    adult = profile(wife={"age_group": "adult"})
    assert build(adult, constraints={"allow_age_restricted": True}).allow_age_restricted is True
    assert build(kid, "son").age_group == "kids"


def test_gender_from_profile():
    assert build(profile(wife={"gender": "female"})).gender == "female"
    assert build(profile(wife={"gender": "other"})).gender is None


def test_occasion_budget():
    p = profile(wife={"fit": {"budget_lkr": {"default": {"max": 8000}, "birthday": {"max": 10000}}}})
    assert build(p, occasion="birthday").budget_max_lkr == 10000
    assert build(p, occasion="anniversary").budget_max_lkr == 8000
    assert build(p, occasion="birthday", constraints={"budget_max_lkr": 6000}).budget_max_lkr == 6000


def test_language_mapped_to_catalog_value():
    assert build(profile(wife={"fit": {"language": "si"}})).language == "sinhala"


def test_sizes_not_a_filter():
    c = build(profile(wife={"fit": {"sizes": {"clothing": F("M")}}}))
    assert c.sizes == {}


def test_two_recipients_union():
    p = profile(wife={"gender": "female", "age_group": "adult", "safety": {"allergies": [F("nuts", severity="severe")]},
                      "fit": {"budget_lkr": {"default": {"max": 9000}}}},
                son={"gender": "male", "age_group": "kids", "safety": {"allergies": [F("sesame", severity="mild"), F("nuts", severity="mild")]},
                     "fit": {"budget_lkr": {"default": {"max": 2000}}}})
    c = build(p, "wife", recalled=["wife", "son"])
    assert set(c.exclude_allergens) == {"nuts", "sesame"}
    assert c.exclude_allergens_strict == ["nuts"]
    assert c.age_group == "kids" and c.gender == "female" and c.budget_max_lkr == 9000


def test_unknown_recipient_gives_router_constraints_only():
    p = profile(wife={"safety": {"allergies": [F("nuts", severity="severe")]}})
    c = build(p, "sister", recalled=[], constraints={"families": ["cakes_bakery"]})
    assert c.families == ["cakes_bakery"] and c.exclude_allergens == []


def test_allergen_stated_this_turn_survives():
    p = profile(wife={"safety": {"allergies": [F("eggs", severity="mild")]}})
    c = build(p, constraints={"exclude_allergens": ["nuts"]})
    assert {"nuts", "eggs"} <= set(c.exclude_allergens)


def test_resolve_recipients_by_alias_then_recall():
    p = profile(mother={"aliases": ["amma"], "name": "Kamala"}, wife={})
    rec = RecallResult(recipients=["wife", "mother"])
    assert resolve_recipients(route("Amma"), rec, p) == ["mother", "wife"]
    assert resolve_recipients(route("kamala"), RecallResult(), p) == ["mother"]
    assert resolve_recipients(route("sister"), RecallResult(), p) == []
    assert resolve_recipients(route(None), rec, None) == []


def test_router_allergy_is_strict_unless_profile_says_mild():
    """Final review I1: an allergy stated in the message has no severity, so may-contain is excluded too."""
    from concierge.memory.long_term import build_filter
    p = profile(wife={"safety": {"allergies": [F("eggs", severity="mild")]}})
    c = build(p, "sister", recalled=[], constraints={"exclude_allergens": ["nuts"]})
    assert c.exclude_allergens_strict == ["nuts"]
    f = build_filter(c)
    assert any(getattr(x, "key", None) == "may_contain_allergens" for x in f.must_not)
    c2 = build(p, constraints={"exclude_allergens": ["eggs"]})
    assert "eggs" not in c2.exclude_allergens_strict  # the profile says mild


def test_unknown_router_recipient_ignores_previous_turn_recipient():
    """Final review I4: "now a gift for my brother" after a turn about the wife."""
    p = profile(wife={"gender": "female", "safety": {"allergies": [F("nuts", severity="severe")]},
                      "fit": {"disliked_colours": [F("black")], "budget_lkr": {"default": {"max": 9000}}}})
    c = build_constraints(route("brother"), RecallResult(recipients=["wife"]), p, message="now a gift for my brother")
    assert c.gender is None and c.budget_max_lkr is None and c.exclude_colours == [] and c.exclude_allergens == []
    assert resolve_recipients(route("brother"), RecallResult(recipients=["wife"]), p, message="now a gift for my brother") == []
    # a recipient named in the message itself still counts
    both = build_constraints(route("brother"), RecallResult(recipients=["wife"]), p, message="for my brother and my wife")
    assert both.exclude_allergens == ["nuts"]


def _shown_turns():
    from datetime import datetime

    from concierge.memory.short_term import ShownProduct, Turn
    at = datetime(2026, 12, 14, 10)
    return [Turn(user="gadgets", assistant="a", at=at, shown_products=[ShownProduct(id="p1", name="Headphone"),
                                                                       ShownProduct(id="p2", name="Speaker")]),
            Turn(user="more", assistant="b", at=at, shown_products=[ShownProduct(id="p3", name="Mouse"),
                                                                    ShownProduct(id="p1", name="Headphone")])]


def test_exclude_shown_leaves_out_every_product_shown_in_this_chat():
    r = RouteDecision.model_validate({"intents": ["catalog_search"], "confidence": 0.9,
                                      "params": {"exclude_shown": True}})
    c = build_constraints(r, RecallResult(recalled_st=_shown_turns()), None)
    assert c.exclude_ids == ["p1", "p2", "p3"]


def test_shown_products_stay_searchable_without_exclude_shown():
    r = RouteDecision.model_validate({"intents": ["catalog_search"], "confidence": 0.9})
    assert build_constraints(r, RecallResult(recalled_st=_shown_turns()), None).exclude_ids == []


# ---------- a saved recipient the router only guessed ----------

from datetime import datetime as _dt  # noqa: E402

from concierge.agents.constraints import drop_guessed_recipient  # noqa: E402
from concierge.memory.short_term import Turn  # noqa: E402

_AT = _dt(2026, 12, 14, 18)
_RULES = {"Colombo": {}, "Anuradhapura": {}, "Kandy": {}}
_WIFE = UserProfile.model_validate({"recipients": {"wife": {
    "relation": "wife", "name": "Nimali", "logistics": {"district": {
    "value": "Colombo", "source": "seed", "added_at": "2026-12-01", "last_confirmed": "2026-12-01"}}}}})
_COUSIN_TURN = Turn(user="a gift to my cousin, she is in anuradhapura", assistant="ok", recipients=[], at=_AT)


def _route(**params):
    return RouteDecision.model_validate({"intents": ["catalog_search"], "confidence": 0.9, "params": params})


def test_her_after_talking_about_an_unsaved_cousin_is_not_the_wife():
    # live 2026-12-14: "I want to gift her a doll" became the wife in Colombo
    r = _route(recipient="wife", district="Colombo", search_text="doll")
    assert drop_guessed_recipient(r, "I want to gift her a doll", [_COUSIN_TURN], _WIFE, _RULES)
    assert r.params.recipient is None and r.params.district == "Anuradhapura"


def test_a_recipient_named_now_or_in_the_last_turn_is_kept():
    r = _route(recipient="wife", district="Colombo")
    assert not drop_guessed_recipient(r, "a cake for Nimali", [_COUSIN_TURN], _WIFE, _RULES)
    assert r.params.recipient == "wife" and r.params.district == "Colombo"
    last = Turn(user="a cake for my wife", assistant="ok", recipients=["wife"], at=_AT)
    r = _route(recipient="wife", district="Colombo")
    assert not drop_guessed_recipient(r, "make it cheaper", [last], _WIFE, _RULES)
    assert r.params.recipient == "wife"


def test_a_district_the_customer_typed_stays_when_the_guess_is_dropped():
    r = _route(recipient="wife", district="Kandy")
    assert drop_guessed_recipient(r, "send her a doll in Kandy", [_COUSIN_TURN], _WIFE, _RULES)
    assert r.params.recipient is None and r.params.district == "Kandy"


def test_an_unsaved_recipient_is_left_alone():
    r = _route(recipient="cousin", district="Anuradhapura")
    assert not drop_guessed_recipient(r, "a doll for her", [_COUSIN_TURN], _WIFE, _RULES)
    assert r.params.recipient == "cousin"


def test_with_no_recipient_and_no_district_the_chat_district_is_used():
    # live 2026-12-14: "I want to gift her a doll" (cousin in Anuradhapura) came back with no district
    from concierge.agents.constraints import fill_chat_district
    r = _route(search_text="doll")
    fill_chat_district(r, [_COUSIN_TURN], _RULES)
    assert r.params.district == "Anuradhapura"
    r = _route(recipient="wife", search_text="cake")  # a saved recipient: their own district applies later
    fill_chat_district(r, [_COUSIN_TURN], _RULES)
    assert r.params.district is None
    r = _route(district="Kandy")
    fill_chat_district(r, [_COUSIN_TURN], _RULES)
    assert r.params.district == "Kandy"
