"""Clarify first (chat flow, 2026-12-11): a vague gift request gets one short question before any search."""
from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

from concierge.agents.clarify import clarify_question
from concierge.agents.types import AgentState
from concierge.config import get_settings
from concierge.memory.recall import RecallResult, UsedFact
from concierge.memory.semantic import UserProfile
from concierge.memory.short_term import Turn
from concierge.state import RouteDecision, TurnConstraints

NOW = datetime(2026, 12, 11, 9, tzinfo=ZoneInfo("Asia/Colombo"))
PROFILE = UserProfile.model_validate({"recipients": {"wife": {"relation": "wife", "gender": "female"}}})
SON_MSG = "I want to buy a gift for my son, he is an undergraduate"


def make_state(message=SON_MSG, intents=("catalog_search",), params=None, constraints=None, soft=None,
               recipients=None) -> AgentState:
    route = RouteDecision.model_validate({"intents": list(intents), "confidence": 0.9, "params": {
        "recipient": "son", "search_text": "gift for son", **(params or {})}})
    return AgentState(user_id="u", session_id="s", message=message, now=NOW, profile=PROFILE, route=route,
                      recall=RecallResult(recipients=recipients or [], recalled_soft=soft or []),
                      constraints=constraints or TurnConstraints())


def ask(state, turns=(), settings=None):
    return clarify_question(state, list(turns), settings or get_settings())


def test_a_vague_gift_request_gets_one_question_about_budget_and_interests():
    q = ask(make_state())
    assert q is not None
    assert "son" in q and "budget" in q.lower() and "what is he into" in q.lower()
    assert "anything" in q.lower()  # the user can skip the question


def test_a_named_kind_of_product_is_searched_at_once():
    assert ask(make_state(message="a chocolate cake for my son")) is None


def test_families_the_router_guessed_do_not_count_as_a_kind_of_gift():
    # live 2026-12-11: "he is an undergraduate" -> the router guessed five families; the user named none
    guessed = {"constraints": {"families": ["electronics", "books_stationery", "toys_kids"]}}
    assert ask(make_state(params=guessed)) is not None


def test_a_kapruka_category_the_user_named_counts():
    assert ask(make_state(params={"constraints": {"kapruka_category": "Cakes > Hilton Cakes"}})) is None


def test_a_budget_in_the_message_is_enough_to_search():
    msg = "a small gift for my son under 1500 rupees"
    assert ask(make_state(message=msg, constraints=TurnConstraints(budget_max_lkr=1500))) is None


def test_the_senders_default_budget_copied_by_the_router_is_not_a_budget_for_this_gift():
    # live 2026-12-11: the router copied u001's default_budget_lkr (10000) into the search
    assert ask(make_state(constraints=TurnConstraints(budget_max_lkr=10000))) is not None


def test_a_budget_saved_for_the_recipient_is_enough_to_search():
    profile = UserProfile.model_validate({"recipients": {"son": {"relation": "son", "fit": {
        "budget_lkr": {"default": {"max": 7000}}}}}})
    s = make_state(constraints=TurnConstraints(budget_max_lkr=7000))
    s.profile = profile
    assert ask(s) is None


def test_known_likes_are_enough_to_search():
    soft = [UsedFact(recipient="son", field="likes", value="cricket", how="all")]
    assert ask(make_state(soft=soft, recipients=["son"])) is None


def test_likes_of_another_recipient_do_not_count():
    soft = [UsedFact(recipient="wife", field="likes", value="orchids", how="all")]
    assert ask(make_state(soft=soft, recipients=["wife"])) is not None


def test_asked_once_per_recipient_in_a_session():
    asked = Turn(user=SON_MSG, assistant="What's your budget?", recipients=["son"], clarify_for="son", at=NOW)
    assert ask(make_state(message="a gift for my son"), [asked]) is None


def test_the_answer_to_a_question_is_never_asked_again():
    asked = Turn(user="a gift please", assistant="Who is it for?", recipients=[], clarify_for="", at=NOW)
    assert ask(make_state(message="for my son, he is at university"), [asked]) is None


def test_saying_anything_skips_the_question():
    assert ask(make_state(message="a gift for my son, anything is fine")) is None
    assert ask(make_state(message="Surprise me with a gift for my son")) is None


def test_only_a_pure_product_search_is_asked():
    assert ask(make_state(intents=("catalog_search", "logistics_check"))) is None
    assert ask(make_state(params={"repeat_past_gift": True})) is None
    assert ask(make_state(params={"refers_to": ["p1"]})) is None


def test_pronoun_comes_from_the_profile_then_the_relation():
    q = ask(make_state(message="a present for my wife", params={"recipient": "wife"}))
    assert q is not None and "what is she into" in q.lower()
    q = ask(make_state(message="a present for my boss", params={"recipient": "boss"}))
    assert q is not None and "what are they into" in q.lower()


def test_switched_off_in_settings():
    s = get_settings().model_copy(update={"clarify": get_settings().clarify.model_copy(update={"enabled": False})})
    assert ask(make_state(), settings=s) is None


def test_a_dislike_alone_does_not_say_what_to_buy():
    soft = [UsedFact(recipient="son", field="dislikes", value="black colour", how="all")]
    assert ask(make_state(soft=soft, recipients=["son"])) is not None


def test_the_senders_usual_budget_is_used_instead_of_asking_for_it():
    # eval S35: memory already holds u001's usual budget, so "what's your budget?" asks a known fact
    s = make_state()
    s.profile = UserProfile.model_validate({"user": {"default_budget_lkr": 10000}, "recipients": {}})
    q = ask(s)
    assert q is not None and "what's your budget" not in q.lower()
    assert "LKR 10,000" in q and "what is he into" in q.lower()
