"""Code safety check inside Reflect (CLAUDE.md Phase 4, design 2026-12-09-phase4 §4.3). No LLM."""
from __future__ import annotations

from datetime import date, datetime
from zoneinfo import ZoneInfo

import pytest

from concierge.agents import safety_check as sc
from concierge.agents.safety_check import check_draft, recommended_ids
from concierge.agents.types import AgentState, CatalogResult, DeliveryResult, Draft, LogisticsResult
from concierge.llm.prompts import UNVERIFIED_INGREDIENTS_WARNING
from concierge.memory.long_term import CatalogHit
from concierge.memory.recall import RecallResult
from concierge.memory.semantic import UserProfile
from concierge.state import RouteDecision, TurnConstraints

NOW = datetime(2026, 12, 9, 9, tzinfo=ZoneInfo("Asia/Colombo"))


def F(value: str, **kw) -> dict:
    return {"value": value, "source": "user_stated", "added_at": "2026-01-01", "last_confirmed": "2026-01-01", **kw}


def hit(pid: str, **payload) -> CatalogHit:
    base = {"id": pid, "name": f"Product {pid}", "price_lkr": 4000.0, "family": "cakes_bakery",
            "url": f"https://www.kapruka.com/p/{pid}", "availability": "in_stock", "contains_food": True,
            "allergens": ["gluten"], "may_contain_allergens": [], "ingredients_verified": True}
    base.update(payload)
    return CatalogHit(id=pid, score=0.9, ingredients_verified=bool(base["ingredients_verified"]), payload=base)


def state(hits, c: TurnConstraints | None = None, recipients: dict | None = None, logistics=None,
          message: str = "a gift for my wife") -> AgentState:
    profile = UserProfile.model_validate(
        {"recipients": {k: {"relation": k, **v} for k, v in (recipients or {"wife": {}}).items()}})
    who = list((recipients or {"wife": {}}).keys())
    return AgentState(user_id="u", session_id="s", message=message, now=NOW, profile=profile,
                      route=RouteDecision.model_validate({"intents": ["catalog_search"], "confidence": 0.9,
                                                          "params": {"recipient": who[0]}}),
                      recall=RecallResult(recipients=who), constraints=c or TurnConstraints(),
                      catalog=CatalogResult(hits=hits), logistics=logistics)


def draft(*ids: str, text: str = "Here you go.") -> Draft:
    return Draft(answer=text, product_ids=list(ids))


def types(vs) -> list[str]:
    return [v.type for v in vs if v.blocking]


def test_named_allergen_fails():
    st = state([hit("a", allergens=["nuts", "dairy"])], TurnConstraints(exclude_allergens=["nuts"]))
    vs = check_draft(st, draft("a"))
    assert types(vs) == ["allergy"] and vs[0].product_id == "a" and "nuts" in vs[0].detail
    assert all(v.source == "safety_check" for v in vs)


def test_severe_allergy_fails_on_may_contain():
    st = state([hit("a", may_contain_allergens=["nuts"])],
               TurnConstraints(exclude_allergens=["nuts"], exclude_allergens_strict=["nuts"]))
    assert types(check_draft(st, draft("a"))) == ["allergy"]


def test_mild_allergy_passes_may_contain():
    st = state([hit("a", may_contain_allergens=["nuts"])], TurnConstraints(exclude_allergens=["nuts"]))
    assert check_draft(st, draft("a")) == []


def test_household_allergy_fails_shared_cake_not_teddy():
    c = TurnConstraints(household_exclude_allergens=["nuts"])
    cake = hit("cake", allergens=["nuts"])
    teddy = hit("teddy", family="toys_kids", contains_food=False, allergens=["nuts"])
    assert types(check_draft(state([cake], c), draft("cake"))) == ["allergy"]
    assert check_draft(state([teddy], c), draft("teddy")) == []


def test_untagged_allergy_word_in_text_fails():
    p = hit("a", name="Strawberry Delight Cake", allergens=["dairy"])
    st = state([p], TurnConstraints(exclude_allergens=["strawberry"]))
    vs = check_draft(st, draft("a"))
    assert types(vs) == ["allergy"] and "strawberry" in vs[0].detail


def test_unknown_allergen_needs_warning_line():
    p = hit("a", allergens=["unknown"], ingredients_verified=False)
    st = state([p], TurnConstraints(exclude_allergens=["nuts"]))
    assert types(check_draft(st, draft("a"))) == ["warning"]
    line = UNVERIFIED_INGREDIENTS_WARNING.format(url=p.payload["url"])
    assert check_draft(st, draft("a", text=f"Try it.\n\n{line}")) == []
    no_allergy = state([p])
    assert check_draft(no_allergy, draft("a")) == []


def test_diabetic_needs_sugar_free():
    c = TurnConstraints(dietary=["sugar_free"])
    assert types(check_draft(state([hit("a", dietary=[])], c), draft("a"))) == ["dietary"]
    assert check_draft(state([hit("b", dietary=["sugar_free"])], c), draft("b")) == []


def test_ingredient_flag_fails():
    st = state([hit("a", ingredient_flags=["alcohol"])], TurnConstraints(exclude_ingredients=["alcohol"]))
    assert types(check_draft(st, draft("a"))) == ["dietary"]


def test_lilies_fail_for_cat_owner():
    p = hit("lily", family="flowers_plants", contains_food=False, allergens=[], toxic_to_pets=["cat", "dog"],
            flower_types=["lily"])
    st = state([p], TurnConstraints(exclude_toxic_to_pets=["cat"]))
    vs = check_draft(st, draft("lily"))
    assert types(vs) == ["pet"] and "cat" in vs[0].detail


def test_fragrant_fails_for_pollen():
    p = hit("f", family="beauty_fragrance", contains_food=False, allergens=[], fragrant=True)
    assert types(check_draft(state([p], TurnConstraints(exclude_fragrant=True)), draft("f"))) == ["pollen"]


def test_age_restricted_fails_unless_allowed():
    p = hit("w", family="wine_spirits", contains_food=True, allergens=[], age_restricted=True)
    assert types(check_draft(state([p]), draft("w"))) == ["age"]
    assert check_draft(state([p], TurnConstraints(allow_age_restricted=True)), draft("w")) == []


def test_toy_age_range_above_child_age_fails():
    toy = hit("t", family="toys_kids", contains_food=False, allergens=[], age_range={"min": 5.0, "max": 10.0})
    kid = {"son": {"birth_year": 2023}}  # 3 years old in 2026
    vs = check_draft(state([toy], recipients=kid, message="a toy for my son"), draft("t"))
    assert types(vs) == ["age"] and "5" in vs[0].detail
    ok = hit("u", family="toys_kids", contains_food=False, allergens=[], age_range={"min": 3.0, "max": 6.0})
    assert check_draft(state([ok], recipients=kid, message="a toy for my son"), draft("u")) == []


def test_excluded_family_fails():
    p = hit("w", family="wine_spirits", allergens=[])
    st = state([p], TurnConstraints(exclude_families=["wine_spirits"], allow_age_restricted=True))
    assert types(check_draft(st, draft("w"))) == ["family"]


def test_over_budget_fails():
    st = state([hit("a", price_lkr=9000.0)], TurnConstraints(budget_max_lkr=8000))
    vs = check_draft(st, draft("a"))
    assert types(vs) == ["budget"] and "9,000" in vs[0].detail


def test_out_of_stock_fails():
    assert types(check_draft(state([hit("a", availability="out_of_stock")]), draft("a"))) == ["stock"]


def test_infeasible_delivery_fails():
    late = DeliveryResult(district="Jaffna", feasible=False, earliest_date=date(2026, 12, 12),
                          reason="cannot reach Jaffna before 2026-12-12")
    st = state([hit("a")], logistics=LogisticsResult(per_product={"a": late}))
    vs = check_draft(st, draft("a"))
    assert types(vs) == ["delivery"] and "Jaffna" in vs[0].detail


def test_late_delivery_of_a_product_the_user_asked_about_is_the_answer_not_a_violation():
    # eval S36: "can the first one reach Galle by Saturday?" -> "no, the earliest is Monday" is the right reply
    late = DeliveryResult(district="Galle", feasible=False, earliest_date=date(2026, 12, 14),
                          reason="the earliest delivery to Galle is 2026-12-14, after 2026-12-12")
    st = state([hit("a")], logistics=LogisticsResult(per_product={"a": late}))
    st.catalog.from_chat = True
    vs = check_draft(st, draft("a"))
    assert types(vs) == [] and [(v.type, v.blocking) for v in vs] == [("delivery", False)]


def test_intolerance_is_non_blocking():
    mum = {"mother": {"safety": {"intolerances": [F("lactose")]}}}
    st = state([hit("a", allergens=["dairy"])], recipients=mum, message="a cake for amma")
    vs = check_draft(st, draft("a"))
    assert [v.type for v in vs] == ["intolerance"] and not vs[0].blocking and "lactose" in vs[0].detail


def test_product_named_only_in_text_is_checked():
    nut = hit("n", name="Crunchy Almond Gateau", allergens=["nuts"])
    safe = hit("s", name="Simple Joy Chocolate Cake")
    st = state([nut, safe], TurnConstraints(exclude_allergens=["nuts"]))
    d = draft("s", text="Try the Simple Joy Chocolate Cake, or the crunchy almond gateau.")
    assert recommended_ids(st, d) == ["s", "n"]
    vs = check_draft(st, d)
    assert [v.product_id for v in vs if v.blocking] == ["n"]


def test_switched_off_returns_nothing(monkeypatch):
    from concierge.config import get_settings
    s = get_settings()
    off = s.model_copy(update={"reflection": s.reflection.model_copy(update={"safety_check_enabled": False})})
    monkeypatch.setattr(sc, "get_settings", lambda: off)
    st = state([hit("a", allergens=["nuts"])], TurnConstraints(exclude_allergens=["nuts"]))
    assert check_draft(st, draft("a")) == []


@pytest.mark.parametrize("catalog", [None, CatalogResult()])
def test_no_products_no_violations(catalog):
    st = state([], TurnConstraints(exclude_allergens=["nuts"]))
    st.catalog = catalog
    assert check_draft(st, Draft(answer="Cash on delivery is not available for cakes.")) == []


def test_price_not_in_the_inputs_fails():
    st = state([hit("a", price_lkr=4280.0)])
    vs = check_draft(st, draft("a", text="Product a - LKR 3,490."))
    assert [(v.type, v.product_id) for v in vs] == [("grounding", None)] and "3,490" in vs[0].detail
    assert check_draft(st, draft("a", text="Product a - LKR 4,280.")) == []
    assert check_draft(st, draft("a", text="Product a - Rs. 4280")) == []


def test_price_allowed_from_budget_message_memory_and_faq():
    from concierge.agents.types import FaqResult
    from concierge.memory.long_term import FaqHit
    st = state([hit("a", price_lkr=4280.0)], TurnConstraints(budget_max_lkr=5000), message="a cake under LKR 4,500")
    text = "Within your budget of LKR 5,000 (I also looked up to LKR 6,000), and under LKR 4,500: Product a - LKR 4,280."
    assert check_draft(st, draft("a", text=text)) == []
    st.recall = RecallResult(recipients=["wife"], recalled_structured={"wife": {"fit": {"budget_lkr": {"default": {"max": 8000}}}}})
    assert check_draft(st, draft("a", text="Her usual budget is LKR 8,000.")) == []
    st.faq = FaqResult(chunks=[FaqHit(score=0.8, url="https://www.kapruka.com/shop/faq", title="FAQ", section="Delivery",
                                      text="Delivery in Colombo costs Rs. 350.")])
    assert check_draft(st, draft(text="Delivery in Colombo costs LKR 350.")) == []


def test_price_check_runs_without_products():
    st = state([])
    vs = check_draft(st, Draft(answer="It costs LKR 3,490."))
    assert [v.type for v in vs] == ["grounding"]


# ---------- final review fixes ----------

NUTS = TurnConstraints(exclude_allergens=["nuts"])


def test_product_named_by_its_core_name_is_checked():
    long = hit("a", name="Chocolate Heaven Cheesecake Recommended only for colombo / suburbs Delivery",
               allergens=["nuts"])
    st = state([long, hit("b")], NUTS)
    assert recommended_ids(st, draft("b", text="Try the chocolate heaven cheesecake or Product b.")) == ["b", "a"]
    sized = hit("c", name="Hilton Heather Sand 4 Pieces (100g)", allergens=["nuts"])
    assert recommended_ids(state([sized], NUTS), draft(text="The Hilton Heather Sand is lovely.")) == ["c"]


def test_shared_name_start_is_not_matched_by_prefix():
    one = hit("r1", name="Red Rose Bouquet With Teddy Bear")
    two = hit("r2", name="Red Rose Bouquet And Ferrero Chocolates")
    assert recommended_ids(state([one, two]), draft(text="A red rose bouquet is classic.")) == []
    alone = hit("r3", name="Elegant Orchid Arrangement In Vase")
    assert recommended_ids(state([one, alone]), draft(text="The Elegant Orchid Arrangement is calm.")) == ["r3"]


def test_a_short_name_inside_another_products_name_is_not_a_mention():
    # eval S02: "Cadbury Dairy Milk 10 Mini Bars Pack" shortens to "cadbury dairy milk", which is also the start of
    # the bar the answer really named: the pack was flagged every round and the turn ended in the fallback
    bar = hit("bar", name="Cadbury Dairy Milk Chocolate Bar 130g")
    pack = hit("pack", name="Cadbury Dairy Milk 10 Mini Bars Pack")
    st = state([bar, pack])
    assert recommended_ids(st, draft("bar", text="The Cadbury Dairy Milk Chocolate Bar 130g is a classic.")) == ["bar"]
    assert recommended_ids(st, draft(text="Try the Cadbury Dairy Milk Chocolate Bar.")) == ["bar"]
    assert recommended_ids(st, draft(text="The Cadbury Dairy Milk 10 Mini Bars Pack is fun.")) == ["pack"]


def test_relaxed_budget_allows_the_crag_price():
    st = state([hit("a", price_lkr=5500.0), hit("b", price_lkr=6500.0)], TurnConstraints(budget_max_lkr=5000))
    st.catalog.relaxations = ["budget"]
    vs = check_draft(st, draft("a", "b"))
    assert [(v.product_id, v.type) for v in vs if v.blocking] == [("b", "budget")]


def test_numbers_in_a_product_name_are_known_amounts():
    voucher = hit("v", name="Yamamay Gift Voucher - Rs. 5000", price_lkr=10000.0, family="vouchers",
                  contains_food=False, allergens=[])
    st = state([voucher])
    text = "The Yamamay Gift Voucher - Rs. 5000 costs LKR 10,000."
    assert check_draft(st, draft("v", text=text)) == []
