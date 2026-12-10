"""Read-only UI view of one finished turn (Phase 6): product cards and FAQ badges, built from the turn's state."""
from __future__ import annotations

from concierge.agents.types import AgentState, DeliveryBadge, Draft, FaqView, ProductCard


def product_cards(draft: Draft, state: AgentState) -> list[ProductCard]:
    """The draft's products in draft order; ids not in this turn's catalog hits are dropped (real data only)."""
    hits = {h.id: h for h in (state.catalog.hits if state.catalog else [])}
    per = state.logistics.per_product if state.logistics else {}
    cards = []
    for pid in draft.product_ids:
        hit = hits.get(pid)
        if hit is None:
            continue
        p = hit.payload
        d = per.get(pid)
        badge = DeliveryBadge(feasible=d.feasible, earliest_date=d.earliest_date, reason=d.reason) if d else None
        cards.append(ProductCard(id=pid, name=p.get("name") or pid, price_lkr=p.get("price_lkr"),
                                 image_url=p.get("image_url"), availability=p.get("availability"),
                                 url=p.get("url"), delivery=badge))
    return cards


def faq_view(state: AgentState) -> FaqView | None:
    if state.faq is None:
        return None
    return FaqView(sources=list(state.faq.sources), from_cache=state.faq.cag_hit, live_web=state.faq.tavily_called)
