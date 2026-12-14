"""Logistics agent: runs delivery_check for the turn's district and, when products were found, for each product."""
from __future__ import annotations

from concierge.agents.constraints import resolve_recipients
from concierge.agents.types import AgentState, DeliveryResult, LogisticsResult
from concierge.memory.long_term import CatalogHit
from concierge.memory.recall import RecallResult
from concierge.tools.delivery_check import delivery_check, load_delivery_rules


def _recipient_district(state: AgentState) -> str | None:
    if state.profile is None or state.route is None:
        return None
    keys = resolve_recipients(state.route, state.recall or RecallResult(), state.profile, state.message)
    for key in keys:
        rec = state.profile.recipients.get(key)
        if rec and rec.logistics.district:
            return rec.logistics.district.value
    return None


def district_and_origin(state: AgentState) -> tuple[str | None, str | None]:
    """Router's district (said) → recipient's saved district → sender's own district, and which one it was."""
    if state.route and state.route.params.district:
        return state.route.params.district, "said"
    saved = _recipient_district(state)
    if saved:
        return saved, "recipient"
    own = state.profile.user.district if state.profile else None
    return own, ("sender" if own else None)


def turn_district(state: AgentState) -> str | None:
    """Router's district → recipient's district → sender's district."""
    return district_and_origin(state)[0]


class LogisticsAgent:
    def __init__(self, rules: dict | None = None) -> None:
        self.rules = load_delivery_rules() if rules is None else rules

    def _check(self, state: AgentState, perishable: bool) -> DeliveryResult:
        target = state.route.params.delivery_date if state.route else None
        district, origin = district_and_origin(state)
        result = delivery_check(district, perishable=perishable, target_date=target, now=state.now, rules=self.rules)
        return result.model_copy(update={"district_from": origin})

    def run(self, state: AgentState) -> LogisticsResult:
        try:
            perishable = bool(state.route and state.route.params.perishable)
            return LogisticsResult(general=self._check(state, perishable))
        except Exception as exc:  # a tool failure must not end the turn
            return LogisticsResult(error=f"delivery check failed: {exc}")

    def check_products(self, state: AgentState, hits: list[CatalogHit]) -> dict[str, DeliveryResult]:
        return {h.id: self._check(state, bool(h.payload.get("is_perishable"))) for h in hits}
