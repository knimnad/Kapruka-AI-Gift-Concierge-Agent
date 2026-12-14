"""Ask before showing products (2026-12-14): the gift brief misses who it is for, what to look for or the budget.

The brief comes from the router, which reads the meaning of the chat; code only looks at which parts of the brief
are empty, and asks one friendly question about them. Also: "which one?" when the customer wants to buy one of
several products.
"""
from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

from concierge.agents.clarify import brief_question
from concierge.agents.types import AgentState
from concierge.config import get_settings
from concierge.memory.recall import RecallResult, UsedFact
from concierge.memory.semantic import UserProfile
from concierge.memory.short_term import ShownProduct, Turn
from concierge.state import GiftBrief, RouteDecision, TurnConstraints

NOW = datetime(2026, 12, 11, 9, tzinfo=ZoneInfo("Asia/Colombo"))
PROFILE = UserProfile.model_validate({"recipients": {"wife": {"relation": "wife", "gender": "female"}}})
SON = GiftBrief(recipient="son")
DOLLS = [ShownProduct(id="d1", name="Pink Bunny Doll", price_lkr=2300),
         ShownProduct(id="d2", name="Bunny Plush Doll", price_lkr=1770)]


def make_state(brief=SON, intents=("catalog_search",), params=None, soft=None, recipients=None,
               profile=PROFILE) -> AgentState:
    route = RouteDecision.model_validate({"intents": list(intents), "confidence": 0.9,
                                          "params": {"search_text": "gift", **(params or {})}})
    return AgentState(user_id="u", session_id="s", message="msg", now=NOW, profile=profile, route=route,
                      recall=RecallResult(recipients=recipients or [], recalled_soft=soft or []),
                      constraints=TurnConstraints(), brief=brief)


def ask(state, turns=(), settings=None):
    q = brief_question(state, list(turns), settings or get_settings())
    return q.text if q else None


def test_a_vague_gift_request_gets_one_question_about_budget_and_interests():
    q = ask(make_state())
    assert q is not None
    assert "your son" in q and "budget" in q.lower() and "what is he into" in q.lower()
    assert "anything" in q.lower()  # the customer can skip the question


def test_the_budget_is_asked_first():
    q = ask(make_state()).lower()
    assert q.index("budget") < q.index("into")


def test_a_kind_of_gift_is_known_so_only_the_budget_is_asked():
    # the doll chat: "I want to gift her a doll" after "my cousin in Anuradhapura"
    q = ask(make_state(GiftBrief(recipient="cousin", recipient_gender="female", gift_kind="doll")))
    assert q is not None and q.startswith("A doll for your cousin") and "budget" in q.lower()
    assert "into" not in q.lower()


def test_nothing_missing_means_search_now():
    assert ask(make_state(GiftBrief(recipient="cousin", gift_kind="doll", budget_max_lkr=4999))) is None


def test_likes_said_in_the_chat_say_what_to_look_for():
    q = ask(make_state(GiftBrief(recipient="son", likes=["cricket"])))
    assert q is not None and "into" not in q.lower() and "budget" in q.lower()


def test_families_alone_do_not_say_what_to_look_for():
    # live 2026-12-11: "he is an undergraduate" -> the router guessed five families; the customer named none
    q = ask(make_state(GiftBrief(recipient="son", families=["electronics", "books_stationery"])))
    assert q is not None and "into" in q.lower()


def test_saved_likes_say_what_to_look_for():
    soft = [UsedFact(recipient="son", field="likes", value="cricket", how="all")]
    assert "into" not in ask(make_state(soft=soft, recipients=["son"])).lower()


def test_a_dislike_alone_does_not_say_what_to_buy():
    soft = [UsedFact(recipient="son", field="dislikes", value="black colour", how="all")]
    assert "into" in ask(make_state(soft=soft, recipients=["son"])).lower()


def test_likes_of_another_recipient_do_not_count():
    soft = [UsedFact(recipient="wife", field="likes", value="orchids", how="all")]
    assert "into" in ask(make_state(soft=soft, recipients=["wife"])).lower()


def test_a_budget_saved_for_the_recipient_counts():
    profile = UserProfile.model_validate({"recipients": {"son": {"relation": "son", "fit": {
        "budget_lkr": {"default": {"max": 7000}}}}}})
    q = ask(make_state(GiftBrief(recipient="son", gift_kind="watch"), profile=profile))
    assert q is None


def test_no_recipient_asks_who():
    q = ask(make_state(GiftBrief(gift_kind="cake")))
    assert q is not None and "who is the gift for" in q.lower()


def test_open_to_anything_skips_the_question():
    assert ask(make_state(GiftBrief(recipient="son", open_to_anything=True))) is None


def test_a_delivery_question_in_the_same_message_still_gets_the_question():
    # "a gift to my cousin, can you deliver to Anuradhapura?": ask, and the writer also answers the delivery part
    assert ask(make_state(intents=("catalog_search", "logistics_check"))) is not None


def test_not_asked_without_a_search_or_for_a_past_gift_or_a_kapruka_category():
    assert ask(make_state(intents=("faq",))) is None
    assert ask(make_state(params={"repeat_past_gift": True})) is None
    assert ask(make_state(params={"constraints": {"kapruka_category": "Cakes > Hilton Cakes"}})) is None


def test_asked_once_per_recipient_in_a_session():
    asked = Turn(user="a gift for my son", assistant="What's your budget?", clarify_for="son", at=NOW)
    assert ask(make_state(), [asked, Turn(user="x", assistant="y", at=NOW)]) is None


def test_the_answer_to_a_question_is_never_asked_again():
    asked = Turn(user="a gift please", assistant="Who is it for?", clarify_for="", at=NOW)
    assert ask(make_state(), [asked]) is None


def test_pronoun_from_the_brief_then_the_profile_then_the_relation():
    assert "what is she into" in ask(make_state(GiftBrief(recipient="cousin", recipient_gender="female"))).lower()
    assert "what is she into" in ask(make_state(GiftBrief(recipient="wife"))).lower()
    assert "what are they into" in ask(make_state(GiftBrief(recipient="boss"))).lower()


def test_a_name_is_not_called_your_name():
    q = ask(make_state(GiftBrief(recipient="Kamal")))
    assert "for Kamal" in q and "your Kamal" not in q and "your kamal" not in q


def test_the_usual_budget_is_offered_as_the_default():
    # user decision 2026-12-14: ask for the budget first; only if it is not answered, use the usual one
    profile = UserProfile.model_validate({"user": {"default_budget_lkr": 10000}, "recipients": {}})
    q = ask(make_state(profile=profile))
    assert "LKR 10,000" in q and "if you don't say" in q.lower()


def test_switched_off_in_settings():
    s = get_settings().model_copy(update={"clarify": get_settings().clarify.model_copy(update={"enabled": False})})
    assert ask(make_state(), settings=s) is None


# ---------- which one? ----------

def test_buying_one_of_several_products_asks_which_one():
    brief = GiftBrief(recipient="cousin", wants="buy", chosen_ids=["d1", "d2"])
    q = brief_question(make_state(brief, intents=("direct",)), [Turn(user="a", assistant="b", shown_products=DOLLS,
                                                                    at=NOW)], get_settings())
    assert q is not None and q.which
    assert "Pink Bunny Doll (LKR 2,300)" in q.text and "Bunny Plush Doll (LKR 1,770)" in q.text
    assert q.text.lower().startswith("which one")


def test_which_one_is_asked_only_once():
    brief = GiftBrief(recipient="cousin", wants="buy", chosen_ids=["d1", "d2"])
    asked = Turn(user="I'll buy it", assistant="Which one?", shown_products=DOLLS, asked_which=True, at=NOW)
    assert brief_question(make_state(brief, intents=("direct",)), [asked], get_settings()) is None


def test_one_chosen_product_needs_no_question():
    brief = GiftBrief(recipient="cousin", wants="buy", chosen_ids=["d1"])
    assert brief_question(make_state(brief, intents=("direct",)), [], get_settings()) is None


def _clarify_turn():
    return Turn(user="I need a birthday gift", assistant="What's your budget?", recipients=[], clarify_for="", at=NOW)


def test_the_usual_budget_is_used_when_the_answer_gives_none():
    from concierge.agents.clarify import assumed_budget
    profile = UserProfile.model_validate({"user": {"default_budget_lkr": 10000}, "recipients": {}})
    turns = [_clarify_turn()]
    assert assumed_budget("for my son, he likes tech", TurnConstraints(), turns, profile) == 10000
    # the router copied the usual budget itself: still an assumption the answer must say
    assert assumed_budget("for my son", TurnConstraints(budget_max_lkr=10000), turns, profile) == 10000


def test_no_budget_is_assumed_when_the_user_gives_one_or_was_not_asked():
    from concierge.agents.clarify import assumed_budget
    profile = UserProfile.model_validate({"user": {"default_budget_lkr": 10000}, "recipients": {}})
    turns = [_clarify_turn()]
    assert assumed_budget("around 5000 rupees", TurnConstraints(budget_max_lkr=5000), turns, profile) is None
    assert assumed_budget("something cheap", TurnConstraints(budget_max_lkr=3000), turns, profile) is None
    assert assumed_budget("for my son", TurnConstraints(), [], profile) is None  # no question was asked
    assert assumed_budget("for my son", TurnConstraints(), turns, UserProfile()) is None  # no usual budget
