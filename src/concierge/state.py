"""Agent state models shared by the orchestrator, the tools and the safety check."""
from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Intent = Literal["catalog_search", "faq", "logistics_check", "preference_update", "direct"]


class TurnConstraints(BaseModel):
    """Search filters and safety rules for one turn (CLAUDE.md Phase 3 `params.constraints`, design §5.8).

    The router fills its own fields; the constraint builder (Phase 3) adds the profile's safety facts, including
    the two extra allergen lists below. `build_filter` in `memory/long_term.py` is the one place they become a
    Qdrant filter. `dietary` values are all required (AND).
    """

    model_config = ConfigDict(extra="forbid")

    families: list[str] = []
    product_types: list[str] = []
    occasion: str | None = None
    colours: list[str] = []
    gender: str | None = None
    age_group: str | None = None
    sizes: dict[str, str] = {}
    exclude_allergens: list[str] = []
    exclude_may_contain: bool = False
    dietary: list[str] = []
    exclude_ingredients: list[str] = []
    exclude_toxic_to_pets: list[str] = []
    exclude_fragrant: bool = False
    kapruka_category: str | None = None
    exclude_families: list[str] = []
    allow_age_restricted: bool = False
    budget_max_lkr: float | None = None
    in_stock_only: bool = True
    same_day_needed: bool = False
    # filled from the profile, not by the router
    exclude_allergens_strict: list[str] = []       # severe or unstated-severity allergies: may-contain also excluded
    household_exclude_allergens: list[str] = []    # someone at home: applies to shared food only
    exclude_flower_types: list[str] = []           # pollen / pets on flowers
    exclude_colours: list[str] = []                # disliked colours (fit, CRAG may relax)
    kapruka_categories: list[str] = []             # CRAG sibling relaxation: any of these Kapruka prefixes
    language: str | None = None                    # books: sinhala / tamil / english; untagged books still pass

    def has_allergen_constraints(self) -> bool:
        return bool(self.exclude_allergens or self.exclude_allergens_strict or self.household_exclude_allergens)


class RouteParams(BaseModel):
    """What the router extracts for this turn only (CLAUDE.md Phase 3). Never saved directly."""

    recipient: str | None = None
    district: str | None = None
    occasion: str | None = None
    delivery_date: date | None = None
    search_text: str = ""
    constraints: TurnConstraints = TurnConstraints()
    time_sensitive: bool = False
    repeat_past_gift: bool = False
    perishable: bool | None = None


class RouteDecision(BaseModel):
    """The router's validated JSON output."""

    intents: list[Intent] = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str = ""
    params: RouteParams = RouteParams()
    clarify: str | None = None
