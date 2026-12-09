"""Catalog agent (CLAUDE.md Phase 3, design §5.4): catalog search + CRAG, and "same as last year".

Products, prices and stock come only from Qdrant. This path never uses web search.
"""
from __future__ import annotations

from collections.abc import Callable

from loguru import logger
from qdrant_client import QdrantClient, models

from concierge.agents.constraints import resolve_recipients
from concierge.agents.types import AgentState, CatalogResult, PastGiftOutcome
from concierge.ingest.indexer import point_id
from concierge.memory.long_term import CatalogHit, _check_other_allergens, _names, build_filter, split_allergens
from concierge.memory.recall import RecallResult
from concierge.memory.semantic import PastGift
from concierge.memory.vector_store import CATALOG, get_qdrant
from concierge.state import TurnConstraints
from concierge.tools.catalog_search import CatalogSearchTool

GetProduct = Callable[[str, TurnConstraints | None], dict | None]

# Fit fields a repeat request does not need: the user asked for that exact product again.
_FIT_FIELDS = {"families": [], "product_types": [], "occasion": None, "colours": [], "exclude_colours": [],
               "gender": None, "age_group": None, "sizes": {}, "kapruka_category": None, "kapruka_categories": [],
               "language": None, "same_day_needed": False}


def qdrant_get_product(product_id: str, constraints: TurnConstraints | None,
                       client: QdrantClient | None = None) -> dict | None:
    """The product's payload; with constraints, only if it passes the turn's filter."""
    client = client or get_qdrant()
    pid = point_id(product_id)
    if constraints is None:
        pts = client.retrieve(CATALOG, ids=[pid], with_payload=True)
    else:
        flt = models.Filter(must=[models.HasIdCondition(has_id=[pid]), build_filter(constraints)])
        pts, _ = client.scroll(CATALOG, scroll_filter=flt, limit=1, with_payload=True)
    return dict(pts[0].payload) if pts and pts[0].payload else None


def _text_allergen_reason(p: dict, c: TurnConstraints) -> str | None:
    """Allergies the tags do not cover ("strawberry") are checked in the product text, as search_catalog does."""
    al = split_allergens(c)
    if hit := [w for w in al.other if _names(p, [w])]:
        return f"mentions {', '.join(hit)}"
    if p.get("contains_food") and (hit := [w for w in al.other_household if _names(p, [w])]):
        return f"mentions {', '.join(hit)}, and someone at home is allergic"
    return None


def _safety_reason(p: dict, c: TurnConstraints) -> str | None:
    """Why an unfiltered product breaks this turn's safety rules, in plain words (None if it does not)."""
    if reason := _text_allergen_reason(p, c):
        return reason
    al = split_allergens(c)
    allergens, may = set(p.get("allergens") or []), set(p.get("may_contain_allergens") or [])
    if hit := sorted(allergens & set(al.named)):
        return f"contains {', '.join(hit)}"
    if hit := sorted(may & set(al.strict)):
        return f"may contain traces of {', '.join(hit)}"
    if p.get("contains_food") and (hit := sorted((allergens | may) & set(al.household))):
        return f"contains {', '.join(hit)}, and someone at home is allergic"
    if hit := sorted(set(p.get("ingredient_flags") or []) & set(c.exclude_ingredients)):
        return f"contains {', '.join(hit)}"
    if hit := sorted(set(p.get("toxic_to_pets") or []) & set(c.exclude_toxic_to_pets)):
        return f"is toxic to a {', '.join(hit)}"
    if p.get("age_restricted") and not c.allow_age_restricted:
        return "is age-restricted"
    if p.get("family") in c.exclude_families:
        return f"is in an avoided category ({p.get('family')})"
    if c.exclude_fragrant and p.get("fragrant"):
        return "is fragrant (pollen or fragrance sensitivity)"
    if hit := sorted(set(p.get("flower_types") or []) & set(c.exclude_flower_types)):
        return f"has {', '.join(hit)}"
    if p.get("contains_food") and (missing := [d for d in c.dietary if d not in (p.get("dietary") or [])]):
        return f"is not tagged {', '.join(missing)}"
    return None


def _latest_gift(state: AgentState) -> PastGift | None:
    if state.profile is None or state.route is None:
        return None
    keys = resolve_recipients(state.route, state.recall or RecallResult(), state.profile, state.message)
    if not keys:
        return None
    gifts = sorted(state.profile.recipients[keys[0]].past_gifts, key=lambda g: g.date, reverse=True)
    occasion = state.route.params.occasion
    same = [g for g in gifts if occasion and g.occasion == occasion]
    return (same or gifts or [None])[0]


class CatalogAgent:
    def __init__(self, tool: CatalogSearchTool | None = None, get_product: GetProduct | None = None) -> None:
        self.tool = tool or CatalogSearchTool()
        self.get_product = get_product or qdrant_get_product

    def _past_gift(self, gift: PastGift, c: TurnConstraints) -> tuple[PastGiftOutcome, dict | None, str]:
        """(outcome, payload if it can be offered, text to search for something similar)."""
        repeat_c = c.model_copy(update=_FIT_FIELDS)
        ok = self.get_product(gift.product_id, repeat_c)
        if ok is not None and (reason := _text_allergen_reason(ok, c)):
            similar = f"{ok.get('name') or gift.name} {ok.get('product_type') or ''}".strip()
            return PastGiftOutcome(product_id=gift.product_id, name=gift.name, status="unsafe", detail=reason), None, similar
        if ok is not None:
            return PastGiftOutcome(product_id=gift.product_id, name=gift.name, status="available"), ok, ""
        p = self.get_product(gift.product_id, None)
        if p is None:
            return PastGiftOutcome(product_id=gift.product_id, name=gift.name, status="not_in_catalog",
                                   detail="it is no longer in the catalog"), None, gift.name
        similar = f"{p.get('name') or gift.name} {p.get('product_type') or ''}".strip()
        # safety first: a cake that is both sold out and unsafe must be reported as unsafe
        if reason := _safety_reason(p, c):
            return PastGiftOutcome(product_id=gift.product_id, name=gift.name, status="unsafe", detail=reason), None, similar
        if p.get("availability") == "out_of_stock":
            return PastGiftOutcome(product_id=gift.product_id, name=gift.name, status="out_of_stock",
                                   detail="it is out of stock now"), None, similar
        price = p.get("price_lkr")
        if c.budget_max_lkr is not None and price is not None and price > c.budget_max_lkr:
            return PastGiftOutcome(product_id=gift.product_id, name=gift.name, status="over_budget",
                                   detail=f"it costs LKR {price:,.0f}, above the budget of LKR {c.budget_max_lkr:,.0f}"), None, similar
        return PastGiftOutcome(product_id=gift.product_id, name=gift.name, status="unsafe",
                               detail="it does not pass this request's safety filters"), None, similar

    def run(self, state: AgentState) -> CatalogResult:
        params = state.route.params if state.route else None
        text = (params.search_text if params else "") or state.message
        c = state.constraints
        gift = _latest_gift(state) if params and params.repeat_past_gift else None
        if gift is None:
            return self.tool.search_with_crag(text, c)
        try:
            outcome, payload, similar = self._past_gift(gift, c)
        except Exception as exc:  # Qdrant down: fall back to the normal search
            logger.error("past gift lookup failed: {}", exc)
            return self.tool.search_with_crag(text, c)
        result = self.tool.search_with_crag(similar or text, c)
        if payload is not None:
            first = CatalogHit(id=gift.product_id, score=1.0, ingredients_verified=bool(payload.get("ingredients_verified")),
                               payload=payload)
            al = split_allergens(c)
            if al.other or al.other_household:  # same downgrade as search_catalog: tags cannot prove it is absent
                first = (_check_other_allergens([first], al) or [first])[0]
            result.hits = [first, *[h for h in result.hits if h.id != gift.product_id]]
            result.weak = False
        result.past_gift = outcome
        return result
