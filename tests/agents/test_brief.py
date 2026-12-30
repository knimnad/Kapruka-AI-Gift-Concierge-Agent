"""The gift brief (2026-12-14): one running note per chat, written by the router from the meaning of the chat.

Code only checks facts in it (a date said, a product shown, a saved person named in this chat) and copies it into
the turn's params, so a follow-up keeps the person, place, date, kind of gift and budget already agreed.
"""
from __future__ import annotations

from datetime import date, datetime
from zoneinfo import ZoneInfo

from concierge.agents.brief import apply_brief, last_brief, settle_brief
from concierge.config import get_settings
from concierge.memory.semantic import UserProfile
from concierge.memory.short_term import ShownProduct, Turn
from concierge.state import GiftBrief, RouteDecision

NOW = datetime(2026, 12, 14, 18, tzinfo=ZoneInfo("Asia/Colombo"))
TODAY = NOW.date()
WIFE = UserProfile.model_validate({"recipients": {"wife": {"relation": "wife", "name": "Nimali"}}})
DOLLS = [ShownProduct(id="d1", name="Pink Bunny Doll", family="toys_kids", price_lkr=2300),
         ShownProduct(id="d2", name="Bunny Plush Doll", family="toys_kids", price_lkr=1770)]
COUSIN = GiftBrief(recipient="cousin", recipient_gender="female", district="Anuradhapura", gift_kind="doll",
                   families=["toys_kids"], budget_max_lkr=4999, wants="ideas")


def turn(user="hi", brief=None, shown=()):
    return Turn(user=user, assistant="ok", shown_products=list(shown), brief=brief, at=NOW)


def settle(new, prev=None, message="ok", turns=(), profile=WIFE):
    return settle_brief(prev, new, message, list(turns), profile, TODAY, get_settings())


def route(intents=("catalog_search",), **params):
    return RouteDecision.model_validate({"intents": list(intents), "confidence": 0.9, "params": params})


# ---------- the model ----------

def test_a_brief_the_llm_writes_loosely_still_parses():
    b = GiftBrief.model_validate({"recipient_gender": "unknown", "wants": "something", "likes": None,
                                  "families": None, "chosen_ids": None})
    assert b.recipient_gender is None and b.wants == "ideas" and b.likes == [] and b.chosen_ids == []


def test_a_turn_saves_the_brief():
    t = Turn.model_validate(turn(brief=COUSIN).model_dump(mode="json"))
    assert t.brief == COUSIN
    assert Turn.model_validate({"user": "a", "assistant": "b", "at": NOW.isoformat()}).brief is None  # old sessions


def test_the_latest_brief_of_the_chat_is_used():
    assert last_brief([]) is None
    assert last_brief([turn(brief=COUSIN), turn(brief=None)]) == COUSIN  # a chit-chat turn keeps the brief


# ---------- settle: code checks facts, not meaning ----------

def test_no_brief_from_the_router_keeps_the_last_one():
    assert settle(None, prev=COUSIN) == COUSIN
    assert settle(None) is None


def test_a_date_changes_only_when_the_message_gives_one():
    prev = COUSIN.model_copy(update={"delivery_date": date(2026, 12, 19)})
    new = prev.model_copy(update={"delivery_date": date(2026, 12, 15)})
    assert settle(new, prev, message="this is fine, I'll buy it").delivery_date == date(2026, 12, 19)
    assert settle(new, prev, message="actually by tomorrow").delivery_date == date(2026, 12, 15)


def test_a_past_date_is_dropped():
    new = COUSIN.model_copy(update={"delivery_date": date(2026, 12, 1)})
    assert settle(new, message="on the 1st").delivery_date is None


def test_chosen_products_must_be_shown_in_this_chat():
    new = COUSIN.model_copy(update={"chosen_ids": ["d1", "made-up", "d1"], "wants": "buy"})
    assert settle(new, turns=[turn(shown=DOLLS)]).chosen_ids == ["d1"]


def test_a_saved_person_nobody_named_in_this_chat_is_not_the_recipient():
    # live 2026-12-14: "I want to gift her a doll" after "my cousin" became the saved wife
    new = COUSIN.model_copy(update={"recipient": "wife"})
    t = turn(user="a gift to my cousin, she is in anuradhapura", brief=COUSIN)
    assert settle(new, COUSIN, message="I want to gift her a doll", turns=[t]).recipient == "cousin"
    assert settle(new, COUSIN, message="now a cake for Nimali", turns=[t]).recipient == "wife"
    t2 = turn(user="a cake for my wife")
    assert settle(new, None, message="make it cheaper", turns=[t2]).recipient == "wife"


def test_lower_than_a_budget_is_below_it_in_the_brief_too():
    new = COUSIN.model_copy(update={"budget_max_lkr": 5000})
    assert settle(new, message="budjet shoul be lower than LKr5000").budget_max_lkr == 4999
    assert settle(new, message="up to 5000").budget_max_lkr == 5000


# ---------- apply: the brief fills this turn ----------

def test_the_brief_fills_what_this_message_leaves_out():
    r = route(search_text="")
    b = COUSIN.model_copy(update={"delivery_date": date(2026, 12, 19), "occasion": "birthday", "likes": ["pink"]})
    apply_brief(r, b)
    p = r.params
    assert p.recipient == "cousin" and p.district == "Anuradhapura" and p.delivery_date == date(2026, 12, 19)
    assert p.occasion == "birthday" and p.constraints.occasion == "birthday"
    assert p.constraints.budget_max_lkr == 4999 and p.constraints.families == ["toys_kids"]
    assert p.search_text == "doll pink"


def test_the_agreed_budget_wins_over_a_default_the_router_copied():
    r = route(search_text="doll", constraints={"budget_max_lkr": 10000})
    apply_brief(r, COUSIN)
    assert r.params.constraints.budget_max_lkr == 4999


def test_the_routers_own_search_is_kept():
    r = route(search_text="teddy bear", constraints={"families": ["toys_kids", "baby_mother"]})
    apply_brief(r, COUSIN)
    assert r.params.search_text == "teddy bear" and r.params.constraints.families == ["toys_kids", "baby_mother"]


def test_no_search_means_no_families_or_search_text_from_the_brief():
    r = route(intents=("faq",), search_text="")
    apply_brief(r, COUSIN)
    assert r.params.search_text == "" and r.params.constraints.families == []


def test_buying_a_chosen_product_loads_it_with_no_new_search():
    # live 2026-12-14: "this is fine, I need to purchase it" searched again and lost the doll
    r = route(intents=("catalog_search", "logistics_check"), search_text="doll")
    apply_brief(r, COUSIN.model_copy(update={"chosen_ids": ["d1"], "wants": "buy"}))
    assert r.params.refers_to == ["d1"] and r.intents == ["logistics_check"]
    r = route(search_text="doll")
    apply_brief(r, COUSIN.model_copy(update={"chosen_ids": ["d1"], "wants": "buy"}))
    assert r.intents == ["direct"]


# ---------- the router sends only what changed (live 2026-12-14: gpt-4o-mini wrote 3 keys of the brief) ----------

def test_keys_the_router_leaves_out_keep_their_value():
    # turn 3 of the doll chat: "budget lower than 5000" came back as only {"budget_max_lkr": 4999}
    b = settle(GiftBrief.model_validate({"budget_max_lkr": 4999}), prev=COUSIN.model_copy(update={"budget_max_lkr": None}))
    assert b.gift_kind == "doll" and b.district == "Anuradhapura" and b.budget_max_lkr == 4999
    assert b.recipient == "cousin" and b.recipient_gender == "female"


def test_a_bad_gender_does_not_wipe_the_saved_one():
    b = settle(GiftBrief.model_validate({"recipient_gender": "unknown", "gift_kind": "teddy"}), prev=COUSIN)
    assert b.recipient_gender == "female" and b.gift_kind == "teddy"


def test_a_new_gift_starts_a_fresh_brief():
    new = GiftBrief.model_validate({"new_gift": True, "recipient": "son", "gift_kind": "watch"})
    b = settle(new, prev=COUSIN, message="now a watch for my son")
    assert b.recipient == "son" and b.gift_kind == "watch" and b.district is None and b.budget_max_lkr is None
    assert not b.new_gift


def test_buying_needs_a_shown_product():
    # live 2026-12-14: "i need to buy a gift to my cousin" came back as wants=buy with nothing shown yet
    b = settle(GiftBrief.model_validate({"recipient": "cousin", "wants": "buy"}))
    assert b.wants == "ideas"
    b = settle(GiftBrief.model_validate({"wants": "buy", "chosen_ids": ["d1"]}), prev=COUSIN, turns=[turn(shown=DOLLS)])
    assert b.wants == "buy" and b.chosen_ids == ["d1"]


def test_a_new_budget_or_kind_in_the_brief_searches_again():
    # live 2026-12-14: "budget should be lower than 5000" came back as preference_update with no search
    old = COUSIN.model_copy(update={"budget_max_lkr": 10000})
    r = route(intents=("preference_update",), search_text="")
    apply_brief(r, COUSIN, prev=old)
    assert r.intents == ["catalog_search"] and r.params.search_text == "doll"
    assert r.params.constraints.budget_max_lkr == 4999 and r.params.constraints.families == ["toys_kids"]


def test_an_unchanged_brief_or_a_question_does_not_search():
    r = route(intents=("faq",), search_text="")
    apply_brief(r, COUSIN, prev=COUSIN)
    assert r.intents == ["faq"]
    r = route(intents=("preference_update",))
    apply_brief(r, COUSIN.model_copy(update={"budget_max_lkr": 3000, "wants": "info"}), prev=COUSIN)
    assert r.intents == ["preference_update"]
    r = route(intents=("direct",))
    apply_brief(r, GiftBrief(recipient="son", budget_max_lkr=3000), prev=GiftBrief(recipient="son"))
    assert r.intents == ["direct"]  # nothing says what to look for yet: the question step asks


def test_a_date_said_in_this_message_goes_into_the_brief():
    # live 2026-12-14: "deliver before 20th december" was in the router's params but not in its brief
    from concierge.agents.brief import take_said_date
    r = route(intents=("logistics_check",), delivery_date="2026-12-19")
    b = COUSIN.model_copy()
    take_said_date(b, r, "deliver before 20th december", get_settings())
    assert b.delivery_date == date(2026, 12, 19)
    b = COUSIN.model_copy()
    take_said_date(b, r, "can I buy it?", get_settings())  # no date said: an occasion date is not a promise
    assert b.delivery_date is None


WED = date(2026, 12, 30)  # a Wednesday, the day before a new year


def test_a_wrong_weekday_from_the_llm_is_fixed_by_code():
    # notebook 04, 2026-12-30: "this Sunday" came back as 2027-01-01, a Friday
    from concierge.agents.brief import fix_said_weekday
    msg = "I need a cake for my wife's birthday this Sunday. Same as last year."
    assert fix_said_weekday(date(2027, 1, 1), msg, WED) == date(2027, 1, 3)
    assert fix_said_weekday(date(2027, 1, 7), "flowers for amma by Saturday", WED) == date(2027, 1, 2)


def test_a_weekday_date_that_already_fits_is_kept():
    from concierge.agents.brief import fix_said_weekday
    assert fix_said_weekday(date(2027, 1, 10), "next Sunday please", WED) == date(2027, 1, 10)  # a Sunday


def test_the_weekday_fix_stays_out_when_the_message_is_not_clear():
    from concierge.agents.brief import fix_said_weekday
    wrong = date(2027, 1, 1)  # a Friday
    assert fix_said_weekday(wrong, "deliver before Sunday", WED) == wrong  # the day before is meant
    assert fix_said_weekday(wrong, "any day after Sunday", WED) == wrong
    assert fix_said_weekday(wrong, "Saturday or Sunday is fine", WED) == wrong  # two weekdays
    assert fix_said_weekday(wrong, "can it come tomorrow?", WED) == wrong  # no weekday
    assert fix_said_weekday(None, "a cake for Sunday", WED) is None  # no date to fix
    assert fix_said_weekday(wrong, "sundays are busy", WED) == wrong  # not the weekday word itself


# ---------- the brief writer: its own small LLM call, next to the router (live 2026-12-14) ----------

class FakeLLM:
    def __init__(self, out):
        self.out, self.messages, self.kwargs = out, None, None

    def __call__(self, messages, schema, **kw):
        self.messages, self.kwargs = messages, kw
        if isinstance(self.out, Exception):
            raise self.out
        return schema.model_validate(self.out)


def test_the_brief_writer_reads_the_chat_the_saved_brief_and_the_saved_people():
    import json
    from concierge.agents.brief import BriefWriter
    fake = FakeLLM({"meaning": "she picks the dolls just shown and wants to buy one", "wants": "buy",
                    "chosen_ids": ["d1", "d2"]})
    t = Turn(user="budget lower than 5000", assistant="Here are two dolls. " * 60, shown_products=DOLLS, at=NOW)
    out = BriefWriter(chat_json_fn=fake).run("this is fine, I need to purchase it", [t], COUSIN, WIFE, NOW)
    assert out.wants == "buy" and out.chosen_ids == ["d1", "d2"] and fake.kwargs["name"] == "brief"
    data = json.loads(fake.messages[1]["content"])
    assert data["message"] == "this is fine, I need to purchase it" and data["today"] == "2026-12-14"
    assert data["gift_brief"]["gift_kind"] == "doll"
    turn0 = data["recent_turns"][0]
    assert turn0["shown_products"][0] == {"id": "d1", "name": "Pink Bunny Doll", "price_lkr": 2300}
    assert len(turn0["assistant"]) == 1000
    assert data["saved_recipients"] == [{"key": "wife", "relation": "wife", "name": "Nimali", "aliases": []}]


def test_the_brief_writer_failing_keeps_the_saved_brief():
    from concierge.agents.brief import BriefWriter
    from concierge.llm.client import LLMError
    assert BriefWriter(chat_json_fn=FakeLLM(LLMError("down"))).run("hi", [], COUSIN, None, NOW) is None


def test_the_meaning_note_is_not_saved_in_the_brief():
    from concierge.state import BriefUpdate
    b = settle(BriefUpdate.model_validate({"meaning": "asks for a cheaper doll", "budget_max_lkr": 3000,
                                           "wants": "ideas"}), prev=COUSIN)
    assert b.budget_max_lkr == 3000 and "meaning" not in b.model_dump()


def test_brief_prompt_covers_buying_picks_and_the_date_rules():
    from concierge.llm.prompts import BRIEF_SYSTEM
    for key in ("wants", "chosen_ids", "new_gift", "meaning", "before 20 December", "never guess"):
        assert key in BRIEF_SYSTEM.text, key


def test_asking_how_to_buy_is_a_flag_for_this_message_only():
    from concierge.state import BriefUpdate
    u = BriefUpdate.model_validate({"wants": "buy", "asks_how_to_buy": True})
    assert u.asks_how_to_buy
    b = settle(u, prev=COUSIN.model_copy(update={"chosen_ids": ["d1"]}), turns=[turn(shown=DOLLS)])
    assert "asks_how_to_buy" not in b.model_dump() and b.wants == "buy"


def test_brief_prompt_marks_how_to_buy_questions():
    from concierge.llm.prompts import BRIEF_SYSTEM
    assert BRIEF_SYSTEM.version >= 3 and "asks_how_to_buy" in BRIEF_SYSTEM.text
    assert "how can I purchase?" in BRIEF_SYSTEM.text


def test_brief_prompt_keeps_payment_questions_out_of_how_to_buy():
    # live test 2026-12-14: "can I pay cash on delivery?" got the ordering steps instead of the FAQ answer
    from concierge.llm.prompts import BRIEF_SYSTEM
    assert BRIEF_SYSTEM.version >= 4
    assert "can I pay cash on delivery?" in BRIEF_SYSTEM.text


# ---------- a district must be said ----------

def test_a_district_nobody_said_is_dropped():
    from concierge.agents.brief import keep_said_district
    r = route(district="Colombo")
    keep_said_district(r, GiftBrief(recipient="father"), "around 15000", [turn("I need a watch for my father")])
    assert r.params.district is None


def test_a_district_said_in_this_chat_is_kept():
    from concierge.agents.brief import keep_said_district
    r = route(district="Kandy")
    keep_said_district(r, None, "by Friday please", [turn("a watch for my father in kandy")])
    assert r.params.district == "Kandy"


def test_the_brief_district_replaces_a_guess():
    from concierge.agents.brief import keep_said_district
    r = route(district="Colombo")
    keep_said_district(r, COUSIN, "cheaper please", [])
    assert r.params.district == "Anuradhapura"
