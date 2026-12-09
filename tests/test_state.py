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
