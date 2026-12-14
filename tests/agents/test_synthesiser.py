"""Synthesiser + Direct agent. Fake chat_json only."""
from __future__ import annotations

import json
from datetime import date, datetime
from zoneinfo import ZoneInfo

from concierge.agents.direct_agent import DirectAgent
from concierge.agents.synthesiser import Synthesiser, shown_products
from concierge.agents.types import AgentState, CatalogResult, Draft, PastGiftOutcome
from concierge.llm.client import LLMError
from concierge.llm.prompts import UNVERIFIED_INGREDIENTS_WARNING
from concierge.memory.long_term import CatalogHit
from concierge.memory.recall import RecallResult, UsedFact
from concierge.memory.semantic import UserProfile
from concierge.state import RouteDecision, TurnConstraints

NOW = datetime(2026, 12, 9, 9, tzinfo=ZoneInfo("Asia/Colombo"))
WARN = UNVERIFIED_INGREDIENTS_WARNING.split("{url}")[0].strip()


def hit(pid, verified=True, name=None, price=4500.0, food=True):
    return CatalogHit(id=pid, score=0.9, ingredients_verified=verified,
                      payload={"id": pid, "name": name or f"Cake {pid}", "price_lkr": price, "family": "cakes_bakery",
                               "url": f"https://www.kapruka.com/p/{pid}", "availability": "in_stock",
                               "contains_food": food, "allergens": ["unknown"] if not verified else ["gluten"]})


def state(hits, constraints=None, past=None, stale=None) -> AgentState:
    return AgentState(user_id="u", session_id="s", message="a cake for my wife", now=NOW,
                      route=RouteDecision.model_validate({"intents": ["catalog_search"], "confidence": 0.9}),
                      constraints=constraints or TurnConstraints(),
                      catalog=CatalogResult(hits=hits, past_gift=past),
                      recall=RecallResult(recipients=["wife"], stale_facts=stale or []))


class Fake:
    def __init__(self, out):
        self.out, self.messages = out, None

    def __call__(self, messages, schema, **kw):
        self.messages, self.kw = messages, kw
        if isinstance(self.out, Exception):
            raise self.out
        return self.out


def test_unknown_id_dropped_and_max_products():
    s = Synthesiser(chat_json_fn=Fake(None))
    d = s.enforce_rules(Draft(answer="x", product_ids=["a", "ghost", "b", "c", "d"]), state([hit(x) for x in "abcd"]))
    assert d.product_ids == ["a", "b", "c"]


def test_unverified_warning_once_with_url():
    st = state([hit("u1", verified=False)], TurnConstraints(exclude_allergens=["nuts"]))
    s = Synthesiser(chat_json_fn=Fake(None))
    d = s.enforce_rules(Draft(answer="Try Cake u1.", product_ids=["u1"]), st)
    assert d.answer.count(WARN) == 1 and "https://www.kapruka.com/p/u1" in d.answer
    again = s.enforce_rules(d, st)
    assert again.answer.count(WARN) == 1


def test_no_warning_without_allergen_constraints():
    d = Synthesiser(chat_json_fn=Fake(None)).enforce_rules(Draft(answer="Try it.", product_ids=["u1"]),
                                                          state([hit("u1", verified=False)]))
    assert WARN not in d.answer


def test_household_allergy_warns_only_for_food():
    c = TurnConstraints(household_exclude_allergens=["nuts"])
    s = Synthesiser(chat_json_fn=Fake(None))
    assert WARN in s.enforce_rules(Draft(answer="a", product_ids=["f"]), state([hit("f", verified=False)], c)).answer
    assert WARN not in s.enforce_rules(Draft(answer="a", product_ids=["t"]), state([hit("t", verified=False, food=False)], c)).answer


def test_fallback_uses_real_products_only():
    st = state([hit("a", name="Simple Joy Chocolate Cake", price=5640), hit("b", name="Ribbon Cake", price=3200)])
    d = Synthesiser(chat_json_fn=Fake(LLMError("down"))).run(st)
    assert "Simple Joy Chocolate Cake" in d.answer and "LKR 5,640" in d.answer and "Ribbon Cake" in d.answer
    assert d.product_ids == ["a", "b"]


def test_prompt_has_past_gift_reason_and_stale_hint():
    fake = Fake(Draft(answer="ok", product_ids=["a"]))
    past = PastGiftOutcome(product_id="n1", name="Opera Cake", status="unsafe", detail="contains nuts")
    stale = [UsedFact(recipient="wife", field="sizes", value="M", how="exact")]
    Synthesiser(chat_json_fn=fake).run(state([hit("a")], past=past, stale=stale))
    text = "\n".join(m["content"] for m in fake.messages)
    assert "contains nuts" in text and "Opera Cake" in text and "sizes" in text and "confirm" in text.lower()
    assert fake.kw["name"] == "synthesiser"


def test_shown_products():
    st = state([hit("a", name="Choco", price=1000)])
    sp = shown_products(Draft(answer="x", product_ids=["a"]), st)
    assert sp[0].id == "a" and sp[0].name == "Choco" and sp[0].price_lkr == 1000 and sp[0].url.endswith("/a")


def test_direct_agent_lists_past_gifts():
    profile = UserProfile.model_validate({"recipients": {"mother": {"relation": "mother", "past_gifts": [
        {"product_id": "f1", "name": "Rose Basket", "occasion": "birthday", "date": "2025-12-01", "outcome": "loved"}]}}})
    st = AgentState(user_id="u", session_id="s", message="what did I send my mother last time?", now=NOW, profile=profile,
                    recall=RecallResult(recipients=["mother"]))
    note = DirectAgent().run(st).note
    assert "Rose Basket" in note and "2025-12-01" in note


def test_no_prices_when_no_products_were_searched():
    """Live check: with no catalog results this turn, the LLM listed earlier products with a
    made-up price. Code replaces such an answer (never invent a price)."""
    st = AgentState(user_id="u", session_id="s", message="now a gift for my brother", now=NOW,
                    route=RouteDecision.model_validate({"intents": ["preference_update"], "confidence": 0.9}))
    s = Synthesiser(chat_json_fn=Fake(None))
    d = s.enforce_rules(Draft(answer="1. Simple Joy Chocolate Cake 1KG - LKR 3,490.", product_ids=[]), st)
    assert "LKR" not in d.answer and "3,490" not in d.answer and d.asked_question
    ok = s.enforce_rules(Draft(answer="Last time you sent her the Rose Basket."), st)
    assert ok.answer == "Last time you sent her the Rose Basket."


def _brother_state() -> AgentState:
    """'now a gift for my brother' after a turn about the wife: Recall still points at the wife."""
    profile = UserProfile.model_validate({"recipients": {"wife": {"relation": "wife"}}})
    return AgentState(
        user_id="u", session_id="s", message="now a gift for my brother", now=NOW, profile=profile,
        route=RouteDecision.model_validate({"intents": ["catalog_search"], "confidence": 0.9,
                                            "params": {"recipient": "brother"}}),
        recall=RecallResult(recipients=["wife"], recalled_structured={"wife": {"allergies": ["nuts (severe)"]}},
                            recalled_soft=[UsedFact(recipient="wife", field="likes", value="dark chocolate", how="topic")]),
        catalog=CatalogResult(hits=[hit("a")]))


def test_memory_for_a_new_recipient_leaves_out_the_previous_one():
    fake = Fake(Draft(answer="ok", product_ids=["a"]))
    Synthesiser(chat_json_fn=fake).run(_brother_state())
    mem = json.loads(fake.messages[-1]["content"])["memory"]
    assert mem["recipients"] == [] and mem["structured"] == {} and mem["taste"] == []


def test_memory_keeps_the_resolved_recipient():
    st = _brother_state()
    st.message, st.route = "a cake for my wife", RouteDecision.model_validate(
        {"intents": ["catalog_search"], "confidence": 0.9, "params": {"recipient": "wife"}})
    fake = Fake(Draft(answer="ok", product_ids=["a"]))
    Synthesiser(chat_json_fn=fake).run(st)
    mem = json.loads(fake.messages[-1]["content"])["memory"]
    assert mem["recipients"] == ["wife"] and "wife" in mem["structured"] and mem["taste"] == ["wife: likes = dark chocolate"]


def test_the_writer_sees_each_products_occasions_and_description():
    # eval S06 / S10: the critic saw occasions and descriptions, the writer did not, so a New Year cake for a
    # birthday and romantic roses for a funeral came back round after round
    h = hit("ny", name="New Year 2027 Celebration Ribbon Cake")
    h.payload |= {"occasions": ["christmas", "avurudu"], "description": "Welcome 2027 with a Happy New Year topper. " * 20}
    fake = Fake(Draft(answer="x"))
    Synthesiser(chat_json_fn=fake).run(state([h]))
    product = json.loads(fake.messages[-1]["content"])["products"][0]
    assert product["occasions"] == ["christmas", "avurudu"]
    assert product["description"].startswith("Welcome 2027") and len(product["description"]) <= 200


def test_writer_prompt_asks_for_occasion_fit_and_no_blanket_safety_claims():
    from concierge.llm.prompts import SYNTHESISER_SYSTEM
    text = SYNTHESISER_SYSTEM.text
    assert "fit the occasion" in text and "fewer" in text
    assert "never say a product is safe" in text.lower()


def test_writer_prompts_leave_product_links_to_the_product_cards():
    # speed: every "[View here](https://...)" is ~25 output tokens; the app shows each product's link on its card
    from concierge.llm.prompts import REFLECTION_REVISE, SYNTHESISER_SYSTEM
    for p in (SYNTHESISER_SYSTEM, REFLECTION_REVISE):
        assert "do not write product links" in p.text.lower()


def test_writer_prompt_says_plainly_when_the_faq_sources_do_not_answer():
    # eval S29: "are you delivering on Poya day?" got "Yes" from pages that never mention Poya
    from concierge.llm.prompts import SYNTHESISER_SYSTEM
    text = SYNTHESISER_SYSTEM.text
    assert "do not answer the exact question" in text and "never answer yes or no without a source" in text


def test_the_writer_sees_the_products_shown_earlier_in_this_chat():
    from concierge.memory.short_term import ShownProduct, Turn
    long_answer = "Here is a gift idea for your son. " * 20
    turns = [Turn(user="a gift for my son", assistant=long_answer, recipients=["son"], at=NOW,
                  shown_products=[ShownProduct(id="g1", name="Graduate Gentleman Gift Box", price_lkr=11200)])]
    st = state([])
    st.recall = RecallResult(recipients=["son"], recalled_st=turns)
    data = Synthesiser(chat_json_fn=Fake(None))._inputs(st)
    recent = data["memory"]["recent_turns"][0]
    assert recent["products"] == [{"name": "Graduate Gentleman Gift Box", "price": "LKR 11,200"}]
    assert len(recent["assistant"]) > 300  # enough of the answer to follow the chat


def test_synthesiser_prompt_keeps_earlier_products_as_context_only():
    from concierge.llm.prompts import SYNTHESISER_SYSTEM
    assert "recent_turns" in SYNTHESISER_SYSTEM.text and SYNTHESISER_SYSTEM.version >= 4


def test_synthesiser_prompt_keeps_saved_gifts_out_of_chit_chat():
    from concierge.llm.prompts import SYNTHESISER_SYSTEM
    assert "direct_note" in SYNTHESISER_SYSTEM.text and SYNTHESISER_SYSTEM.version >= 5


def test_more_products_when_the_user_asks_for_them():
    st = state([hit(x) for x in "abcdefgh"])
    st.route.params.count = 5
    d = Synthesiser(chat_json_fn=Fake(None)).enforce_rules(Draft(answer="x", product_ids=list("abcdefgh")), st)
    assert d.product_ids == list("abcde")


def test_asking_for_more_than_the_cap_shows_the_cap_and_says_so():
    st = state([hit(x) for x in "abcdefgh"])
    st.route.params.count = 10
    d = Synthesiser(chat_json_fn=Fake(None)).enforce_rules(Draft(answer="Here you go.", product_ids=list("abcdefgh")), st)
    assert d.product_ids == list("abcdef")
    assert "up to 6 products" in d.answer


def test_the_writer_is_told_how_many_products_to_show():
    st = state([hit("a")])
    st.route.params.count = 5
    fake = Fake(Draft(answer="x", product_ids=["a"]))
    Synthesiser(chat_json_fn=fake).run(st)
    assert json.loads(fake.messages[1]["content"])["max_products"] == 5


def test_the_writer_sees_a_brand_only_when_it_is_a_real_brand():
    shop = hit("a")
    shop.payload.update(brand="Kapruka", seller="Kapruka")
    seller = hit("b")
    seller.payload.update(brand="Browns", seller="Browns")
    real = hit("c")
    real.payload.update(brand="JBL", seller="Browns")
    fake = Fake(Draft(answer="x", product_ids=["a"]))
    Synthesiser(chat_json_fn=fake).run(state([shop, seller, real]))
    brands = {p["id"]: p["brand"] for p in json.loads(fake.messages[1]["content"])["products"]}
    assert brands == {"a": None, "b": None, "c": "JBL"}


def test_writer_prompt_is_honest_about_missing_brands_and_uses_max_products():
    from concierge.llm.prompts import SYNTHESISER_SYSTEM
    assert SYNTHESISER_SYSTEM.version >= 6
    assert "max_products" in SYNTHESISER_SYSTEM.text and "brand" in SYNTHESISER_SYSTEM.text


def test_the_writer_sees_a_brand_found_in_the_name_and_where_it_came_from():
    named = hit("a", name="HiFuture Altus Wireless Bluetooth Speaker")
    named.payload.update(brand="Browns", seller="Browns")
    fake = Fake(Draft(answer="x", product_ids=["a"]))
    Synthesiser(chat_json_fn=fake).run(state([named]))
    prod = json.loads(fake.messages[1]["content"])["products"][0]
    assert prod["brand"] == "HiFuture" and prod["brand_from"] == "product name"


def test_the_writer_is_told_when_the_usual_budget_was_assumed():
    st = state([hit("a")])
    st.assumed_budget_lkr = 10000
    fake = Fake(Draft(answer="x", product_ids=["a"]))
    Synthesiser(chat_json_fn=fake).run(st)
    assert json.loads(fake.messages[1]["content"])["assumed_budget_lkr"] == 10000


def test_writer_prompt_gives_the_general_answer_first_and_says_an_assumed_budget():
    from concierge.llm.prompts import SYNTHESISER_SYSTEM
    text = SYNTHESISER_SYSTEM.text
    assert SYNTHESISER_SYSTEM.version >= 8
    assert "general answer first" in text and "assumed_budget_lkr" in text


def test_writer_prompt_handles_a_product_the_customer_already_picked():
    from concierge.llm.prompts import SYNTHESISER_SYSTEM
    text = SYNTHESISER_SYSTEM.text
    assert SYNTHESISER_SYSTEM.version >= 9
    assert "refers_to" in text and "cannot place orders" in text and "code adds how to order" in text


def _picked(message, wants="buy"):
    from concierge.state import GiftBrief
    st = state([hit("d1", name="Daisy Darling Bunny Doll", food=False)])
    st.message = message
    st.route = RouteDecision.model_validate({"intents": ["logistics_check"], "confidence": 0.9,
                                             "params": {"refers_to": ["d1"]}})
    st.brief = GiftBrief(recipient="cousin", chosen_ids=["d1"], wants=wants)
    return st


def test_wanting_to_buy_a_picked_product_says_how_to_order_it():
    # live 2026-12-14: "I need to purchase it" got no word on how to buy. The brief says the customer wants to buy
    # (the router reads it from the meaning), so any wording works, with no word list.
    from concierge.agents.synthesiser import ORDER_NOTE
    s = Synthesiser(chat_json_fn=Fake(None))
    d = s.enforce_rules(Draft(answer="Yes, it can reach Anuradhapura by 18 December.", product_ids=["d1"]),
                        _picked("this one is perfect, let's go with it"))
    assert d.answer.endswith(ORDER_NOTE) and "View on kapruka.com" in ORDER_NOTE
    assert s.enforce_rules(d, _picked("I want to buy it")).answer.count(ORDER_NOTE) == 1


def test_no_order_note_without_wanting_to_buy_or_without_a_picked_product():
    from concierge.agents.synthesiser import ORDER_NOTE
    s = Synthesiser(chat_json_fn=Fake(None))
    d = s.enforce_rules(Draft(answer="Yes, by 18 December.", product_ids=["d1"]),
                        _picked("can I buy it in Kandy?", wants="info"))
    assert ORDER_NOTE not in d.answer
    st = state([hit("a")])
    st.message = "I want to buy a cake"  # a new search, nothing picked yet
    assert ORDER_NOTE not in s.enforce_rules(Draft(answer="Here is one.", product_ids=["a"]), st).answer


def test_the_writer_sees_the_gift_brief():
    st = _picked("I want to buy it")
    data = Synthesiser(chat_json_fn=Fake(None))._inputs(st)
    assert data["gift_brief"] == {"recipient": "cousin", "chosen_ids": ["d1"], "wants": "buy"}


# ---------- a price with no products this turn ----------

def _no_products(message="hi", clarify=None, brief=None, constraints=None):
    from concierge.state import GiftBrief
    st = state([], constraints)
    st.catalog = None
    st.message = message
    st.route = RouteDecision.model_validate({"intents": ["logistics_check"], "confidence": 0.9, "clarify": clarify})
    st.brief = brief
    return st


def test_an_invented_price_with_no_products_is_replaced():
    from concierge.agents.synthesiser import NO_SEARCH_ANSWER
    s = Synthesiser(chat_json_fn=Fake(None))
    d = s.enforce_rules(Draft(answer="A lovely doll for LKR 2,300 would be perfect."), _no_products())
    assert d.answer == NO_SEARCH_ANSWER


def test_a_budget_already_said_is_not_an_invented_price():
    # live 2026-12-14: the writer repeated the question's "your usual LKR 10,000" and the whole answer was replaced
    from concierge.state import GiftBrief
    s = Synthesiser(chat_json_fn=Fake(None))
    q = "What's your budget? If you don't say, I'll keep it around your usual LKR 10,000."
    d = s.enforce_rules(Draft(answer="Yes, we deliver to Anuradhapura. " + q), _no_products(clarify=q))
    assert "LKR 10,000" in d.answer
    d = s.enforce_rules(Draft(answer="Noted: dolls under LKR 4,999."),
                        _no_products(brief=GiftBrief(budget_max_lkr=4999)))
    assert "LKR 4,999" in d.answer
    d = s.enforce_rules(Draft(answer="Noted, below Rs. 5000."), _no_products(message="lower than LKr5000"))
    assert "Rs. 5000" in d.answer
    d = s.enforce_rules(Draft(answer="Noted: up to LKR 3,000."),
                        _no_products(constraints=TurnConstraints(budget_max_lkr=3000)))
    assert "LKR 3,000" in d.answer
