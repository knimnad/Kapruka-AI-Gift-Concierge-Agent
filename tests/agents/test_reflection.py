"""Reflect / Revise (CLAUDE.md Phase 4, design 2026-12-09-phase4). Fake LLMs only."""
from __future__ import annotations

import json
from datetime import datetime
from zoneinfo import ZoneInfo

from concierge.agents.reflection import Critic, Reviser
from concierge.agents.types import AgentState, CatalogResult, CriticVerdict, Draft, Violation
from concierge.llm.client import LLMError
from concierge.llm.prompts import UNVERIFIED_INGREDIENTS_WARNING
from concierge.memory.long_term import CatalogHit
from concierge.memory.recall import RecallResult
from concierge.memory.semantic import UserProfile
from concierge.state import RouteDecision, TurnConstraints

NOW = datetime(2026, 12, 9, 9, tzinfo=ZoneInfo("Asia/Colombo"))
NUTS = TurnConstraints(exclude_allergens=["nuts"], exclude_allergens_strict=["nuts"])


def F(value: str, **kw) -> dict:
    return {"value": value, "source": "user_stated", "added_at": "2026-01-01", "last_confirmed": "2026-01-01", **kw}


def hit(pid: str, name: str, **payload) -> CatalogHit:
    base = {"id": pid, "name": name, "price_lkr": 4280.0, "family": "cakes_bakery", "product_type": "gateau",
            "url": f"https://www.kapruka.com/p/{pid}", "availability": "in_stock", "contains_food": True,
            "allergens": ["gluten"], "may_contain_allergens": [], "ingredients_verified": True,
            "description": "A rich chocolate cake."}
    base.update(payload)
    return CatalogHit(id=pid, score=0.9, ingredients_verified=bool(base["ingredients_verified"]), payload=base)


NUT_CAKE = hit("nut", "Crunchy Almond Gateau", allergens=["nuts", "gluten"])
SAFE_CAKE = hit("safe", "Simple Joy Chocolate Cake")


def state(hits=None, c: TurnConstraints = NUTS, message: str = "a chocolate cake for my wife") -> AgentState:
    profile = UserProfile.model_validate({"recipients": {"wife": {"relation": "wife", "safety": {
        "allergies": [F("nuts", severity="severe")]}}}})
    return AgentState(user_id="u", session_id="s", message=message, now=NOW, profile=profile,
                      route=RouteDecision.model_validate({"intents": ["catalog_search"], "confidence": 0.9,
                                                          "params": {"recipient": "wife"}}),
                      recall=RecallResult(recipients=["wife"], recalled_structured={"wife": {"allergies": ["nuts (severe)"]}}),
                      constraints=c, catalog=CatalogResult(hits=list(hits if hits is not None else [NUT_CAKE, SAFE_CAKE])))


class Fake:
    """Records every call; returns the next output (an Exception is raised)."""

    def __init__(self, *outs):
        self.outs, self.calls = list(outs), []

    def __call__(self, messages, schema, **kw):
        self.calls.append({"messages": messages, "schema": schema, **kw})
        out = self.outs.pop(0) if len(self.outs) > 1 else self.outs[0]
        if isinstance(out, Exception):
            raise out
        return out


def user_json(fake: Fake, i: int = -1) -> dict:
    return json.loads(fake.calls[i]["messages"][-1]["content"])


# ---------- critic ----------

def test_critic_parses_pass_alias():
    v = CriticVerdict.model_validate({"pass": False, "violations": [
        {"product_id": "nut", "type": "allergy", "detail": "has almonds"}], "preference_score": 0.4})
    assert v.passed is False and v.violations[0].type == "allergy" and v.preference_score == 0.4
    assert CriticVerdict.model_validate({"pass": True}).violations == []


def test_critic_inputs_hold_products_and_memory_not_keys(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-secret-123")
    fake = Fake(CriticVerdict(passed=True))
    out = Critic(chat_json_fn=fake).run(state(), Draft(answer="Try the Crunchy Almond Gateau.", product_ids=["nut"]))
    assert out.passed and fake.calls[0]["name"] == "reflection_critic" and fake.calls[0]["schema"] is CriticVerdict
    data = user_json(fake)
    assert data["draft"]["answer"].startswith("Try the Crunchy")
    assert [p["id"] for p in data["recommended_products"]] == ["nut"]
    assert data["recommended_products"][0]["allergens"] == ["nuts", "gluten"]
    assert "nuts" in json.dumps(data["memory"]) and data["constraints"]["exclude_allergens"] == ["nuts"]
    assert "sk-test-secret-123" not in json.dumps(fake.calls[0]["messages"])


def test_critic_llm_error_passes_with_error():
    out = Critic(chat_json_fn=Fake(LLMError("down"))).run(state(), Draft(answer="x"))
    assert out.passed and out.error and "down" in out.error


# ---------- reviser ----------

CRITIQUE = [Violation(product_id="nut", type="allergy", detail="Crunchy Almond Gateau contains nuts",
                      source="safety_check")]


def test_reviser_strips_ids_outside_allowed():
    fake = Fake(Draft(answer="Here is the Simple Joy Chocolate Cake - LKR 4,280.", product_ids=["nut", "safe", "ghost"]))
    d = Reviser(chat_json_fn=fake).run(state(), Draft(answer="old", product_ids=["nut"]), CRITIQUE, ["safe"])
    assert d.product_ids == ["safe"] and fake.calls[0]["name"] == "reflection_revise"
    data = user_json(fake)
    assert [p["id"] for p in data["products"]] == ["safe"]
    assert data["draft"]["answer"] == "old" and data["critique"][0]["detail"].endswith("contains nuts")


def test_reviser_adds_warning_through_enforce_rules():
    unverified = hit("u", "Chocolate Fudge Cake", allergens=["unknown"], ingredients_verified=False)
    st = state([NUT_CAKE, unverified])
    fake = Fake(Draft(answer="Try the Chocolate Fudge Cake.", product_ids=["u"]))
    d = Reviser(chat_json_fn=fake).run(st, Draft(answer="old", product_ids=["nut"]), CRITIQUE, ["u"])
    assert UNVERIFIED_INGREDIENTS_WARNING.format(url=unverified.payload["url"]) in d.answer


def test_reviser_llm_error_returns_old_draft():
    old = Draft(answer="old", product_ids=["nut"])
    assert Reviser(chat_json_fn=Fake(LLMError("down"))).run(state(), old, CRITIQUE, ["safe"]) == old
