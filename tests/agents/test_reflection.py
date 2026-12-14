"""Reflect / Revise. Fake LLMs only."""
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


def test_critic_sees_the_per_product_delivery_results_when_nothing_is_recommended():
    # eval S09: every flower failed delivery, the honest "nothing can arrive by then" answer had no products, and the
    # critic called it ungrounded because it saw no delivery result at all
    from concierge.agents.types import DeliveryResult, LogisticsResult
    st = state()
    late = DeliveryResult(district="Kurunegala", feasible=False, earliest_date=None,
                          reason="the earliest delivery to Kurunegala is 2026-12-13, after 2026-12-10")
    st.logistics = LogisticsResult(per_product={"nut": late, "safe": late})
    fake = Fake(CriticVerdict(passed=True))
    Critic(chat_json_fn=fake).run(st, Draft(answer="Nothing can arrive by then.", product_ids=[]))
    checks = user_json(fake)["delivery_checks"]
    assert {c["product"] for c in checks} == {"Crunchy Almond Gateau", "Simple Joy Chocolate Cake"}
    assert all(c["feasible"] is False and "2026-12-13" in c["reason"] for c in checks)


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


# ---------- the loop ----------

from concierge.agents.reflection import Reflector  # noqa: E402
from concierge.config import get_settings  # noqa: E402


def reflector(critic_outs=(CriticVerdict(passed=True),), revise_outs=(None,), critic_enabled=True, max_iter=3,
              skip_critic=False, faq_max_iter=1):
    s = get_settings()
    s = s.model_copy(update={"reflection": s.reflection.model_copy(
        update={"critic_enabled": critic_enabled, "max_iterations": max_iter,
                "skip_critic_when_code_fails": skip_critic, "faq_max_iterations": faq_max_iter})})
    cf, rf = Fake(*critic_outs), Fake(*revise_outs)
    return Reflector(critic=Critic(chat_json_fn=cf), reviser=Reviser(chat_json_fn=rf), settings=s), cf, rf


SAFE_DRAFT = Draft(answer="The Simple Joy Chocolate Cake - LKR 4,280 - has no nuts.", product_ids=["safe"])
NUT_DRAFT = Draft(answer="Try the Crunchy Almond Gateau - LKR 4,280.", product_ids=["nut"])


def test_nut_cake_caught_by_code_and_replaced():
    r, cf, rf = reflector(revise_outs=(SAFE_DRAFT,))
    out = r.run(state(), NUT_DRAFT)
    assert out.passed and out.iterations == 2
    assert "Almond" not in out.draft.answer and out.draft.product_ids == ["safe"]
    assert out.by_safety_check == 1 and out.by_critic == 0 and out.missed_by_critic == 1
    assert [p["id"] for p in user_json(rf)["products"]] == ["safe"]


def test_unsafe_product_kept_every_round_never_reaches_answer():
    r, cf, rf = reflector(revise_outs=(NUT_DRAFT,))
    out = r.run(state(), NUT_DRAFT)
    assert not out.passed and out.iterations == 3 and len(rf.calls) == 2
    assert "Almond" not in out.draft.answer and "nut" not in out.draft.product_ids
    assert out.draft.asked_question and out.draft.from_fallback
    assert out.draft.product_ids == ["safe"] and "Simple Joy Chocolate Cake" in out.draft.answer


RED = hit("red", "Red Rose Bouquet", family="flowers_plants", contains_food=False, allergens=[], colours=["red"])
WHITE = hit("white", "White Rose Bouquet", family="flowers_plants", contains_food=False, allergens=[], colours=["white"])


def test_critic_preference_violation_fixed_in_round_two():
    bad = CriticVerdict.model_validate({"pass": False, "violations": [
        {"product_id": "red", "type": "preference", "detail": "she dislikes red roses"}]})
    r, cf, rf = reflector(critic_outs=(bad, CriticVerdict(passed=True)),
                          revise_outs=(Draft(answer="The White Rose Bouquet - LKR 4,280.", product_ids=["white"]),))
    out = r.run(state([RED, WHITE], TurnConstraints(), "roses for my wife"),
                Draft(answer="The Red Rose Bouquet - LKR 4,280.", product_ids=["red"]))
    assert out.passed and out.iterations == 2 and out.by_critic == 1 and out.by_safety_check == 0
    assert out.draft.product_ids == ["white"] and user_json(rf)["critique"][0]["source"] == "critic"


def test_pass_first_round_no_revise_call():
    r, cf, rf = reflector()
    out = r.run(state(), SAFE_DRAFT)
    assert out.passed and out.iterations == 1 and rf.calls == [] and len(cf.calls) == 1
    assert out.draft.answer == SAFE_DRAFT.answer


def test_critic_error_still_runs_code_check():
    r, cf, rf = reflector(critic_outs=(LLMError("down"),), revise_outs=(SAFE_DRAFT,))
    out = r.run(state(), NUT_DRAFT)
    assert out.passed and out.iterations == 2 and out.critic_errors == 2 and out.by_safety_check == 1
    assert out.missed_by_critic == 0  # a critic that did not run cannot miss anything


def test_research_called_once_and_filtered():
    hazel = hit("hazel", "Hazelnut Praline Cake", allergens=["nuts"])
    fresh = hit("fresh", "Fresh Fruit Gateau")
    calls = []

    def research(st, removed):
        calls.append(set(removed))
        return [NUT_CAKE, hazel, fresh]

    r, cf, rf = reflector(revise_outs=(NUT_DRAFT,))
    out = r.run(state([NUT_CAKE]), NUT_DRAFT, research=research)
    assert calls == [{"nut"}]
    assert all([p["id"] for p in user_json(rf, i)["products"]] == ["fresh"] for i in range(len(rf.calls)))
    assert not out.passed and out.draft.product_ids == ["fresh"] and "Hazelnut" not in out.draft.answer


def test_no_products_draft_passes_without_loop():
    r, cf, rf = reflector()
    st = state([])
    st.catalog = None
    out = r.run(st, Draft(answer="Cash on delivery is not available for cakes."))
    assert out.passed and out.iterations == 1 and out.violations == [] and rf.calls == []


def test_events_and_scores_per_round(monkeypatch):
    from concierge import tracing
    scores, events = {}, []
    monkeypatch.setattr(tracing, "score_trace", lambda name, value, **kw: scores.__setitem__(name, value))
    r, cf, rf = reflector(revise_outs=(SAFE_DRAFT,))
    r.run(state(), NUT_DRAFT, emit=lambda step, status, summary, t0: events.append((step, status, summary)))
    assert [(s, st) for s, st, _ in events] == [("reflect", "error"), ("revise", "ok"), ("reflect", "ok")]
    assert "safety check" in events[0][2] and "removed" in events[1][2]
    assert scores == {"reflection_pass": 1.0, "reflection_iterations": 2.0, "violations_caught_by_critic": 0.0,
                      "violations_caught_by_safety_check": 1.0, "violations_missed_by_critic": 1.0,
                      "preference_score": 1.0}


def test_intolerance_note_added_on_pass():
    mum = UserProfile.model_validate({"recipients": {"mother": {"relation": "mother", "safety": {
        "intolerances": [F("lactose")]}}}})
    milk = hit("milk", "Milk Toffee Box", allergens=["dairy"])
    st = state([milk], TurnConstraints(), "sweets for my mother")
    st.profile = mum
    st.route = RouteDecision.model_validate({"intents": ["catalog_search"], "confidence": 0.9,
                                             "params": {"recipient": "mother"}})
    r, cf, rf = reflector()
    out = r.run(st, Draft(answer="The Milk Toffee Box - LKR 4,280.", product_ids=["milk"]))
    assert out.passed and "lactose" in out.draft.answer.lower()
    again = r.run(st, out.draft)
    assert again.draft.answer.lower().count("lactose") == 1


def test_critic_disabled_skips_llm():
    r, cf, rf = reflector(critic_enabled=False, revise_outs=(SAFE_DRAFT,))
    out = r.run(state(), NUT_DRAFT)
    assert cf.calls == [] and out.passed and out.by_safety_check == 1 and out.missed_by_critic == 0


def test_grounding_violation_rewords_but_keeps_the_product():
    wrong = CriticVerdict.model_validate({"pass": False, "violations": [
        {"product_id": "safe", "type": "grounding", "detail": "price is LKR 4,280, not LKR 3,490"}]})
    r, cf, rf = reflector(critic_outs=(wrong, CriticVerdict(passed=True)), revise_outs=(SAFE_DRAFT,))
    out = r.run(state(), Draft(answer="The Simple Joy Chocolate Cake - LKR 3,490.", product_ids=["safe"]))
    assert out.passed and out.iterations == 2
    assert "safe" in [p["id"] for p in user_json(rf)["products"]]


def test_critic_memory_leaves_out_the_previous_recipient():
    st = state([SAFE_CAKE], TurnConstraints(), "now a gift for my brother")
    st.route = RouteDecision.model_validate({"intents": ["catalog_search"], "confidence": 0.9,
                                             "params": {"recipient": "brother"}})
    fake = Fake(CriticVerdict(passed=True))
    Critic(chat_json_fn=fake).run(st, SAFE_DRAFT)
    mem = user_json(fake)["memory"]
    assert mem["recipients"] == [] and mem["structured"] == {}


def test_critic_cards_never_carry_the_code_check_result():
    """The critic judges on its own (user decision 2026-12-10): it must not copy the code check's verdict."""
    fake = Fake(CriticVerdict(passed=True))
    Critic(chat_json_fn=fake).run(state(), Draft(answer="Two cakes.", product_ids=["nut", "safe"]))
    assert all("code_safety_check" not in c for c in user_json(fake)["recommended_products"])


def test_fallback_ends_with_the_question_after_warnings():
    from concierge.agents.reflection import FALLBACK_QUESTION, safe_fallback
    unverified = hit("u", "Chocolate Fudge Cake", allergens=["unknown"], ingredients_verified=False)
    st = state([NUT_CAKE, unverified])
    d = safe_fallback(st, CRITIQUE, ["u"], 3)
    assert d.answer.rstrip().endswith(FALLBACK_QUESTION)
    assert UNVERIFIED_INGREDIENTS_WARNING.format(url=unverified.payload["url"]) in d.answer
    assert d.product_ids == ["u"] and "Almond" not in d.answer


def test_critic_tag_claim_on_code_passed_product_blocks():
    """Both checks must pass (user decision 2026-12-10): a critic tag claim blocks even when the code check passed."""
    claim = CriticVerdict.model_validate({"pass": False, "violations": [
        {"product_id": "safe", "type": "allergy", "detail": "contains gluten, dairy and eggs"}]})
    r, cf, rf = reflector(critic_outs=(claim, CriticVerdict(passed=True)), revise_outs=(Draft(answer="No cake fits."),))
    out = r.run(state(), SAFE_DRAFT)
    assert out.iterations == 2 and len(rf.calls) == 1 and out.by_critic == 1
    assert "safe" not in out.draft.product_ids
    assert all(v.blocking for v in out.violations if v.source == "critic")


def test_critic_tag_claim_on_code_failed_product_still_blocks():
    right = CriticVerdict.model_validate({"pass": False, "violations": [
        {"product_id": "nut", "type": "allergy", "detail": "contains nuts"}]})
    r, cf, rf = reflector(critic_outs=(right, CriticVerdict(passed=True)), revise_outs=(SAFE_DRAFT,))
    out = r.run(state(), NUT_DRAFT)
    assert out.passed and out.by_critic == 1 and out.by_safety_check == 1 and out.missed_by_critic == 0


def test_critic_occasion_claim_on_code_passed_product_blocks():
    occ = CriticVerdict.model_validate({"pass": False, "violations": [
        {"product_id": "safe", "type": "occasion", "detail": "a party cake for a funeral"}]})
    r, cf, rf = reflector(critic_outs=(occ, CriticVerdict(passed=True)), revise_outs=(SAFE_DRAFT,))
    out = r.run(state(), SAFE_DRAFT)
    assert out.iterations == 2 and out.by_critic == 1


def test_fallback_lists_no_products_when_the_critic_failed_the_fit():
    from concierge.agents.reflection import FALLBACK_QUESTION, safe_fallback
    occasion = [Violation(product_id="safe", type="occasion", detail="a party cake for a funeral", source="critic")]
    d = safe_fallback(state(), occasion, ["safe"], 3)
    assert d.product_ids == [] and "Simple Joy" not in d.answer and "the occasion" in d.answer
    assert d.answer.rstrip().endswith(FALLBACK_QUESTION)
    code = [Violation(product_id="nut", type="allergy", detail="contains nuts", source="safety_check")]
    assert safe_fallback(state(), code, ["safe"], 3).product_ids == ["safe"]


def test_fallback_lists_products_when_the_critic_agrees_on_a_tag_fact():
    from concierge.agents.reflection import safe_fallback
    both = [Violation(product_id="nut", type="allergy", detail="contains nuts", source="safety_check"),
            Violation(product_id="nut", type="allergy", detail="contains nuts", source="critic")]
    assert safe_fallback(state(), both, ["safe"], 3).product_ids == ["safe"]


# ---------- regression tests ----------

def test_critic_allergy_claim_blocks_when_the_constraints_missed_it():
    """The router missed the allergy the message states: the critic's catch is the second net and must block."""
    right = CriticVerdict.model_validate({"pass": False, "violations": [
        {"product_id": "nut", "type": "allergy", "detail": "contains nuts; she is allergic to nuts"}]})
    r, cf, rf = reflector(critic_outs=(right, CriticVerdict(passed=True)), revise_outs=(SAFE_DRAFT,))
    out = r.run(state(c=TurnConstraints(), message="my wife is allergic to nuts, a chocolate cake please"),
                NUT_DRAFT)
    assert out.passed and out.iterations == 2 and out.by_critic == 1
    assert out.draft.product_ids == ["safe"] and "Almond" not in out.draft.answer


def test_critic_dietary_claim_blocks_when_the_constraints_missed_it():
    meat = hit("meat", "Chicken Pie Platter", allergens=["gluten"], dietary=[])
    veg = hit("veg", "Veggie Pie Platter", allergens=["gluten"], dietary=["vegetarian"])
    claim = CriticVerdict.model_validate({"pass": False, "violations": [
        {"product_id": "meat", "type": "dietary", "detail": "not vegetarian"}]})
    r, cf, rf = reflector(critic_outs=(claim, CriticVerdict(passed=True)),
                          revise_outs=(Draft(answer="The Veggie Pie Platter - LKR 4,280.", product_ids=["veg"]),))
    out = r.run(state([meat, veg], TurnConstraints(), "my wife is vegetarian, a party platter please"),
                Draft(answer="The Chicken Pie Platter - LKR 4,280.", product_ids=["meat"]))
    assert out.passed and out.iterations == 2 and out.draft.product_ids == ["veg"]


def _code_off(monkeypatch):
    from concierge.agents import safety_check as sc
    s = get_settings()
    off = s.model_copy(update={"reflection": s.reflection.model_copy(update={"safety_check_enabled": False})})
    monkeypatch.setattr(sc, "get_settings", lambda: off)
    return off


def test_safety_check_off_keeps_critic_tag_claims_blocking(monkeypatch):
    off = _code_off(monkeypatch)
    right = CriticVerdict.model_validate({"pass": False, "violations": [
        {"product_id": "nut", "type": "allergy", "detail": "contains nuts"}]})
    r, cf, rf = reflector(critic_outs=(right, CriticVerdict(passed=True)), revise_outs=(SAFE_DRAFT,))
    r.settings = r.settings.model_copy(update={"reflection": r.settings.reflection.model_copy(
        update={"safety_check_enabled": False})})
    out = r.run(state(), NUT_DRAFT)
    assert out.passed and out.iterations == 2 and out.by_critic == 1 and out.draft.product_ids == ["safe"]
    assert all("code_safety_check" not in c for c in user_json(cf, 0)["recommended_products"])
    assert off.reflection.safety_check_enabled is False


def test_crashing_critic_inputs_do_not_break_the_turn(monkeypatch):
    from concierge.agents import reflection as rf_mod

    def boom(*a, **k):
        raise RuntimeError("bad memory shape")

    monkeypatch.setattr(rf_mod, "critic_inputs", boom)
    out = Critic(chat_json_fn=Fake(CriticVerdict(passed=True))).run(state(), SAFE_DRAFT)
    assert out.passed and out.error and "bad memory shape" in out.error


def test_critic_uses_its_own_model_when_set(monkeypatch):
    from concierge.agents import reflection as rf_mod
    s = get_settings()
    own = s.model_copy(update={"env": s.env.model_copy(update={"critic_model": "openai/gpt-4.1-mini"})})
    monkeypatch.setattr(rf_mod, "get_settings", lambda: own)
    fake = Fake(CriticVerdict(passed=True))
    Critic(chat_json_fn=fake).run(state(), SAFE_DRAFT)
    assert fake.calls[0]["model"] == "openai/gpt-4.1-mini"


def test_critic_uses_the_main_model_when_unset():
    from concierge.config import EnvSettings
    assert EnvSettings.from_env({"CRITIC_MODEL": ""}).critic_model is None
    fake = Fake(CriticVerdict(passed=True))
    Critic(chat_json_fn=fake).run(state(), SAFE_DRAFT)
    assert fake.calls[0].get("model") is None


def test_outcome_keeps_the_last_preference_score():
    low = CriticVerdict.model_validate({"pass": False, "preference_score": 0.4, "violations": [
        {"product_id": "safe", "type": "occasion", "detail": "a party cake for a funeral"}]})
    high = CriticVerdict.model_validate({"pass": True, "preference_score": 0.9})
    r, cf, rf = reflector(critic_outs=(low, high), revise_outs=(SAFE_DRAFT,))
    assert r.run(state(), SAFE_DRAFT).preference_score == 0.9
    r2, _, _ = reflector(critic_outs=(CriticVerdict(passed=True),))
    r2.settings = r2.settings.model_copy(update={"reflection": r2.settings.reflection.model_copy(
        update={"critic_enabled": False})})
    assert r2.run(state(), SAFE_DRAFT).preference_score is None


def test_critic_prompt_keeps_its_output_short_and_reads_every_delivery_check():
    from concierge.llm.prompts import REFLECTION_CRITIC
    text = REFLECTION_CRITIC.text
    # speed: suggestions were ~1,000 output tokens per call and no code reads them
    assert "suggestions: [] when the draft passes" in text and "at most 2" in text
    assert "delivery_checks" in text  # eval S09: "nothing can arrive in time" must be checkable with no products


def test_revise_prompt_prefers_fewer_products_to_a_poor_fit():
    # eval S10: each revise filled the list back to 3 with another romantic bouquet, so every round failed
    from concierge.llm.prompts import REFLECTION_REVISE
    assert "never fill the list" in REFLECTION_REVISE.text.lower()


def test_critic_prompt_uses_only_this_turns_budget():
    # eval S24: "gold earrings for my wife" (no occasion) was failed 3 times on her anniversary-only budget
    from concierge.llm.prompts import REFLECTION_CRITIC
    text = REFLECTION_CRITIC.text
    assert "constraints.budget_max_lkr" in text
    assert "another occasion does not apply" in text


def test_critic_prompt_passes_an_honest_the_sources_do_not_say():
    # eval S29: "the pages don't mention Poya-day delivery" was failed for not being in the sources
    from concierge.llm.prompts import REFLECTION_CRITIC
    assert "the sources do not cover" in REFLECTION_CRITIC.text


def test_revise_prompt_never_turns_an_faq_answer_into_a_gift_question():
    # eval S29: with no products, revise asked "could you specify a different occasion or budget?"
    from concierge.llm.prompts import REFLECTION_REVISE
    text = REFLECTION_REVISE.text
    assert "the customer asked for products" in text
    assert "never ask about gifts" in text


def test_fallback_for_an_faq_only_turn_points_to_the_sources_without_a_gift_question():
    from concierge.agents.reflection import FALLBACK_QUESTION, safe_fallback
    from concierge.agents.types import FaqResult
    st = state(hits=[]).model_copy(update={
        "route": RouteDecision.model_validate({"intents": ["faq"], "confidence": 0.9, "params": {}}),
        "catalog": None, "faq": FaqResult(sources=["https://www.kapruka.com/online/samedaydelivery"])})
    grounding = [Violation(product_id=None, type="grounding", detail="no source mentions Poya", source="critic")]
    d = safe_fallback(st, grounding, [], 3)
    assert FALLBACK_QUESTION not in d.answer and "gift" not in d.answer.lower()
    assert "https://www.kapruka.com/online/samedaydelivery" in d.answer
    assert d.from_fallback and d.product_ids == []


# ---------- latency rules (2026-12-10: FAQ gets one round, the critic is skipped when the code check fails) ----------

def test_reflection_settings_for_latency():
    r = get_settings().reflection
    assert r.max_iterations == 3 and r.faq_max_iterations == 1 and r.skip_critic_when_code_fails is True


def test_critic_skipped_in_a_round_the_code_check_already_failed():
    r, cf, rf = reflector(revise_outs=(SAFE_DRAFT,), skip_critic=True)
    out = r.run(state(), NUT_DRAFT)
    assert out.passed and out.iterations == 2 and len(rf.calls) == 1
    assert len(cf.calls) == 1  # only round 2: round 1 already failed on the code check (nuts)
    assert out.by_safety_check == 1 and out.by_critic == 0 and out.missed_by_critic == 0


def test_skipped_critic_round_still_reports_the_code_violation(monkeypatch):
    events = []
    r, cf, rf = reflector(revise_outs=(SAFE_DRAFT,), skip_critic=True)
    r.run(state(), NUT_DRAFT, emit=lambda step, status, summary, t0: events.append((step, status, summary)))
    assert events[0][0] == "reflect" and events[0][1] == "error" and "1 by safety check" in events[0][2]
    assert "critic skipped" in events[0][2]


def test_faq_turn_gets_one_reflect_round_then_the_honest_fallback():
    from concierge.agents.types import FaqResult
    st = state(hits=[]).model_copy(update={
        "route": RouteDecision.model_validate({"intents": ["faq"], "confidence": 0.9, "params": {}}),
        "catalog": None, "faq": FaqResult(sources=["https://www.kapruka.com/shop/faq"])})
    bad = CriticVerdict.model_validate({"pass": False, "violations": [
        {"type": "grounding", "detail": "no source says 14 days"}]})
    r, cf, rf = reflector(critic_outs=(bad,), faq_max_iter=1)
    out = r.run(st, Draft(answer="Returns are accepted within 14 days."))
    assert not out.passed and out.iterations == 1 and rf.calls == [] and len(cf.calls) == 1
    assert out.draft.from_fallback and "support team" in out.draft.answer
    assert "https://www.kapruka.com/shop/faq" in out.draft.answer and "14 days" not in out.draft.answer


def test_critic_sees_earlier_products_so_a_reference_to_one_is_not_ungrounded():
    from concierge.agents.reflection import critic_inputs
    from concierge.llm.prompts import REFLECTION_CRITIC
    from concierge.memory.short_term import ShownProduct, Turn
    turns = [Turn(user="a gift for my son", assistant="Try the box.", recipients=["son"], at=NOW,
                  shown_products=[ShownProduct(id="g1", name="Graduate Gentleman Gift Box", price_lkr=11200)])]
    s = AgentState(user_id="u", session_id="s", message="anything cheaper?", now=NOW,
                   route=RouteDecision.model_validate({"intents": ["catalog_search"], "confidence": 0.9}),
                   recall=RecallResult(recipients=["son"], recalled_st=turns), catalog=CatalogResult())
    data = critic_inputs(s, Draft(answer="Cheaper than the Graduate Gentleman Gift Box: none."), [])
    assert data["earlier_products"] == [{"name": "Graduate Gentleman Gift Box", "price_lkr": 11200}]
    assert "earlier_products" in REFLECTION_CRITIC.text


def test_a_product_the_user_asked_about_stays_when_it_cannot_arrive_in_time():
    from datetime import date
    from concierge.agents.types import DeliveryResult, LogisticsResult
    late = DeliveryResult(district="Galle", feasible=False, earliest_date=date(2026, 12, 14),
                          reason="the earliest delivery to Galle is 2026-12-14, after 2026-12-12")
    s = state([SAFE_CAKE], message="can the first one reach Galle by Saturday?")
    s.catalog.from_chat = True
    s.logistics = LogisticsResult(per_product={"safe": late})
    honest = Draft(answer="No: the Simple Joy Chocolate Cake can reach Galle on 14 December at the earliest.",
                   product_ids=["safe"])
    r, cf, rf = reflector()
    out = r.run(s, honest)
    assert out.passed and out.iterations == 1 and rf.calls == []
    assert out.draft.answer == honest.answer  # no extra "Note:" line: notes are for intolerances only


def _chat_state(message="hi good evening, how are you today?", recipients=None, note="Past gifts for wife: Cake"):
    from concierge.agents.types import DirectResult
    return AgentState(user_id="u", session_id="s", message=message, now=NOW,
                      route=RouteDecision.model_validate({"intents": ["direct"], "confidence": 0.95}),
                      recall=RecallResult(recipients=recipients or []), direct=DirectResult(note=note))


def test_a_chat_only_answer_gets_one_reflect_round_and_a_chat_fallback():
    bad = CriticVerdict(passed=False, violations=[{"type": "grounding", "detail": "invents a birthday"}])
    r, cf, rf = reflector(critic_outs=(bad,), revise_outs=(Draft(answer="x"),))
    out = r.run(_chat_state(), Draft(answer="Your wife's birthday is on 13 December!"))
    assert not out.passed and out.iterations == 1 and rf.calls == []  # no Revise round for chit-chat
    assert "recommendation" not in out.draft.answer and "budget or date" not in out.draft.answer
    assert "gift" in out.draft.answer and "Past gifts" not in out.draft.answer  # no recipient asked about


def test_a_failed_memory_answer_falls_back_to_the_saved_facts():
    bad = CriticVerdict(passed=False, violations=[{"type": "grounding", "detail": "wrong date"}])
    r, _, _ = reflector(critic_outs=(bad,))
    s = _chat_state("what did I send my mother last time?", recipients=["mother"],
                    note="Past gifts for mother: Fruit Basket (avurudu, 2026-04-10, loved)")
    out = r.run(s, Draft(answer="You sent roses."))
    assert "Fruit Basket (avurudu, 2026-04-10, loved)" in out.draft.answer


def test_critic_sees_what_the_customer_said_earlier_in_the_chat():
    # live 2026-12-14: "a gift to my cousin in Anuradhapura" two turns back; the critic called "cousin" invented twice
    from concierge.memory.short_term import Turn
    st = state([SAFE_CAKE], TurnConstraints(), "this is fine, can it reach her by the 19th?")
    st.recall = RecallResult(recalled_st=[
        Turn(user="a gift for my cousin, she is in Anuradhapura", assistant="Happy to help!" * 50, at=NOW),
        Turn(user="I want to gift her a doll", assistant="Here is a doll.", at=NOW)])
    fake = Fake(CriticVerdict(passed=True))
    Critic(chat_json_fn=fake).run(st, SAFE_DRAFT)
    assert user_json(fake)["earlier_user_messages"] == ["a gift for my cousin, she is in Anuradhapura",
                                                        "I want to gift her a doll"]


def test_critic_sees_the_gift_brief():
    from concierge.state import GiftBrief
    st = state([SAFE_CAKE], TurnConstraints(), "can it reach her by the 19th?")
    st.brief = GiftBrief(recipient="cousin", district="Anuradhapura")
    fake = Fake(CriticVerdict(passed=True))
    Critic(chat_json_fn=fake).run(st, SAFE_DRAFT)
    assert user_json(fake)["gift_brief"] == {"recipient": "cousin", "district": "Anuradhapura"}


def test_critic_prompt_accepts_facts_from_earlier_messages():
    from concierge.llm.prompts import REFLECTION_CRITIC
    assert REFLECTION_CRITIC.version >= 10 and "earlier_user_messages" in REFLECTION_CRITIC.text


def test_writer_prompt_asks_which_one_and_skips_ingredients_for_non_food():
    from concierge.llm.prompts import SYNTHESISER_SYSTEM
    text = SYNTHESISER_SYSTEM.text
    assert "ask which one" in text and "toys" in text


def test_fallback_product_lines_carry_no_raw_link():
    from concierge.agents.reflection import safe_fallback
    # user test 2026-12-14: the list showed long kapruka.com addresses; each product card has its own button
    code = [Violation(type="allergy", detail="contains nuts", product_id="bad", source="safety_check")]
    d = safe_fallback(state(), code, ["safe"], 3)
    assert d.product_ids == ["safe"] and "https://" not in d.answer.split("\n\n")[1]


def test_writer_prompt_keeps_allergy_talk_to_food_and_skin_products():
    # live 2026-12-14: "Since your wife is allergic to nuts, these options are safe for her" for jewellery
    from concierge.llm.prompts import SYNTHESISER_SYSTEM
    assert SYNTHESISER_SYSTEM.version >= 13 and "ONLY for food, drinks and things put on the skin" in SYNTHESISER_SYSTEM.text
    assert "jewellery" in SYNTHESISER_SYSTEM.text
