"""Phase 3 state models (design §5.1-5.2)."""
from __future__ import annotations

from datetime import date

import pytest
from pydantic import ValidationError

from concierge.state import RouteDecision, TurnConstraints


def test_route_decision_validates():
    r = RouteDecision.model_validate({"intents": ["faq"], "confidence": 0.9,
                                      "params": {"delivery_date": "2026-12-13"}})
    assert r.params.delivery_date == date(2026, 12, 13)
    assert r.params.constraints == TurnConstraints()
    with pytest.raises(ValidationError):
        RouteDecision.model_validate({"intents": [], "confidence": 0.5})
    with pytest.raises(ValidationError):
        RouteDecision.model_validate({"intents": ["faq"], "confidence": 1.5})
    with pytest.raises(ValidationError):
        RouteDecision.model_validate({"intents": ["shopping"], "confidence": 0.5})


def test_agent_types_import():
    from concierge.agents.types import AgentState, CatalogResult, Draft, StepEvent, TurnResult  # noqa: F401
    assert Draft(answer="hi", product_ids=[]).asked_question is False


def test_route_params_moved_out_of_constraints():
    """gpt-4o-mini sometimes nests turn params inside constraints; they are moved up instead of failing the route."""
    d = RouteDecision.model_validate({"intents": ["catalog_search"], "confidence": 0.9, "params": {
        "constraints": {"repeat_past_gift": True, "time_sensitive": False, "perishable": True,
                        "delivery_date": "2026-12-13", "exclude_allergens": ["nuts"]}}})
    assert d.params.repeat_past_gift and d.params.perishable and str(d.params.delivery_date) == "2026-12-13"
    assert d.params.constraints.exclude_allergens == ["nuts"]
    kept = RouteDecision.model_validate({"intents": ["catalog_search"], "confidence": 0.9, "params": {
        "perishable": True, "constraints": {"perishable": False}}})
    assert kept.params.perishable is True  # a real top-level value wins


def test_nested_value_beats_a_top_level_null_or_default():
    d = RouteDecision.model_validate({"intents": ["logistics_check"], "confidence": 0.9, "params": {
        "district": None, "repeat_past_gift": False, "constraints": {"district": "Galle", "repeat_past_gift": True}}})
    assert d.params.district == "Galle" and d.params.repeat_past_gift is True
    kept = RouteDecision.model_validate({"intents": ["logistics_check"], "confidence": 0.9, "params": {
        "district": "Kandy", "constraints": {"district": "Galle"}}})
    assert kept.params.district == "Kandy"  # a real top-level value still wins


def test_count_exclude_shown_and_budget_min_are_read_even_when_misplaced():
    # gpt-4o-mini nests params in constraints and writes flags as intents (same rescue as chit_chat)
    d = RouteDecision.model_validate({"intents": ["catalog_search", "exclude_shown"], "confidence": 0.9,
                                      "params": {"constraints": {"count": 10, "budget_min_lkr": 8000}}})
    assert d.intents == ["catalog_search"] and d.params.exclude_shown and d.params.count == 10
    assert d.params.constraints.budget_min_lkr == 8000
