"""Logistics agent: runs delivery_check for the turn's district and, when products were found, for each product."""
from __future__ import annotations

from concierge.agents.types import AgentState, DeliveryResult, LogisticsResult
from concierge.memory.long_term import CatalogHit
from concierge.tools.delivery_check import delivery_check, load_delivery_rules


def _recipient_district(state: AgentState) -> str | None:
    if state.profile is None:
        return None
    keys: list[str] = []
    if state.route and state.route.params.recipient:
        keys.append(state.route.params.recipient)
    if state.recall:
        keys.extend(state.recall.recipients)
    for key in keys:
        rec = state.profile.recipients.get(key)
        if rec and rec.logistics.district:
            return rec.logistics.district.value
    return None


def turn_district(state: AgentState) -> str | None:
    """Router's district → recipient's district → sender's district."""
    if state.route and state.route.params.district:
        return state.route.params.district
    return _recipient_district(state) or (state.profile.user.district if state.profile else None)


class LogisticsAgent:
    def __init__(self, rules: dict | None = None) -> None:
        self.rules = load_delivery_rules() if rules is None else rules

    def _check(self, state: AgentState, perishable: bool) -> DeliveryResult:
        target = state.route.params.delivery_date if state.route else None
        return delivery_check(turn_district(state), perishable=perishable, target_date=target, now=state.now, rules=self.rules)

    def run(self, state: AgentState) -> LogisticsResult:
        try:
            perishable = bool(state.route and state.route.params.perishable)
            return LogisticsResult(general=self._check(state, perishable))
        except Exception as exc:  # a tool failure must not end the turn
            return LogisticsResult(error=f"delivery check failed: {exc}")

    def check_products(self, state: AgentState, hits: list[CatalogHit]) -> dict[str, DeliveryResult]:
        return {h.id: self._check(state, bool(h.payload.get("is_perishable"))) for h in hits}
