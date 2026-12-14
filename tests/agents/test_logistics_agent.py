"""Logistics agent: district from the route, then the recipient, then the sender."""
from __future__ import annotations

from datetime import date, datetime
from zoneinfo import ZoneInfo

from concierge.agents.logistics_agent import LogisticsAgent
from concierge.agents.types import AgentState
from concierge.memory.long_term import CatalogHit
from concierge.memory.recall import RecallResult
from concierge.memory.semantic import UserProfile
from concierge.state import RouteDecision

from .test_delivery_check import RULES

NOW = datetime(2026, 12, 9, 9, 0, tzinfo=ZoneInfo("Asia/Colombo"))
PROFILE = UserProfile.model_validate({
    "user": {"district": "Kalutara"},
    "recipients": {"wife": {"relation": "wife", "logistics": {"district": {"value": "Jaffna", "source": "seed",
                                                                            "added_at": "2026-01-01", "last_confirmed": "2026-01-01"}}}},
})


def _state(params: dict, recipients: list[str]) -> AgentState:
    return AgentState(user_id="u", session_id="s", message="m", now=NOW, profile=PROFILE,
                      recall=RecallResult(recipients=recipients),
                      route=RouteDecision.model_validate({"intents": ["logistics_check"], "confidence": 0.9, "params": params}))


def test_district_from_profile_when_router_gave_none():
    r = LogisticsAgent(RULES).run(_state({"perishable": True, "delivery_date": "2026-12-20"}, ["wife"]))
    assert r.general.district == "Jaffna" and not r.general.feasible


def test_router_district_wins():
    r = LogisticsAgent(RULES).run(_state({"district": "Colombo", "delivery_date": "2026-12-09"}, ["wife"]))
    assert r.general.district == "Colombo" and r.general.feasible


def test_sender_district_last():
    r = LogisticsAgent(RULES).run(_state({}, []))
    assert r.general.district == "Kalutara"


def test_per_product_checks_keyed_by_id():
    hits = [CatalogHit(id="cake1", score=0.9, ingredients_verified=True, payload={"is_perishable": True}),
            CatalogHit(id="toy1", score=0.8, ingredients_verified=True, payload={"is_perishable": False})]
    out = LogisticsAgent(RULES).check_products(_state({"delivery_date": "2026-12-20"}, ["wife"]), hits)
    assert set(out) == {"cake1", "toy1"}
    assert not out["cake1"].feasible and out["toy1"].feasible
    assert out["toy1"].earliest_date == date(2026, 12, 12)


def test_unknown_router_recipient_does_not_use_previous_recipient_district():
    """Final review I4: "a gift for my brother" after a turn about the wife → not the wife's district."""
    s = _state({"recipient": "brother"}, ["wife"])
    s = s.model_copy(update={"message": "now a gift for my brother"})
    assert LogisticsAgent(RULES).run(s).general.district == "Kalutara"  # the sender's district


def test_router_alias_resolves_recipient_district():
    s = _state({"recipient": "Wife"}, [])
    assert LogisticsAgent(RULES).run(s).general.district == "Jaffna"


def test_the_result_says_where_the_district_came_from():
    # live test 2026-12-14: a watch for the father was "delivered to Colombo", the sender's own district, and the
    # answer never said that was a guess
    agent = LogisticsAgent(RULES)
    assert agent.run(_state({"district": "Colombo"}, ["wife"])).general.district_from == "said"
    assert agent.run(_state({}, ["wife"])).general.district_from == "recipient"
    assert agent.run(_state({}, [])).general.district_from == "sender"


def test_the_writer_is_told_to_say_the_sender_district_is_a_guess():
    from concierge.llm.prompts import SYNTHESISER_SYSTEM
    assert "district_from" in SYNTHESISER_SYSTEM.text
