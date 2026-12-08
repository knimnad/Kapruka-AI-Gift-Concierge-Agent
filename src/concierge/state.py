"""Agent state models shared by the orchestrator, the tools and the safety check."""
from __future__ import annotations

from pydantic import BaseModel, ConfigDict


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

    def has_allergen_constraints(self) -> bool:
        return bool(self.exclude_allergens or self.exclude_allergens_strict or self.household_exclude_allergens)
