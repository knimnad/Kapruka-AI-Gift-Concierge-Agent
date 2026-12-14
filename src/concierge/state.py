"""Agent state models shared by the orchestrator, the tools and the safety check."""
from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Intent = Literal["catalog_search", "faq", "logistics_check", "preference_update", "direct"]


class TurnConstraints(BaseModel):
    """Search filters and safety rules for one turn.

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
    budget_min_lkr: float | None = None            # "between 8,000 and 10,000" (2026-12-14)
    in_stock_only: bool = True
    same_day_needed: bool = False
    # filled from the profile, not by the router
    exclude_allergens_strict: list[str] = []       # severe or unstated-severity allergies: may-contain also excluded
    household_exclude_allergens: list[str] = []    # someone at home: applies to shared food only
    exclude_flower_types: list[str] = []           # pollen / pets on flowers
    exclude_colours: list[str] = []                # disliked colours (fit, CRAG may relax)
    kapruka_categories: list[str] = []             # CRAG sibling relaxation: any of these Kapruka prefixes
    language: str | None = None                    # books: sinhala / tamil / english; untagged books still pass
    exclude_ids: list[str] = []                    # products already shown, when the user asks for other ones

    def has_allergen_constraints(self) -> bool:
        return bool(self.exclude_allergens or self.exclude_allergens_strict or self.household_exclude_allergens)


# RouteParams keys that are not TurnConstraints fields (`occasion` is both, so it stays where it was given).
_PARAM_KEYS = ("recipient", "district", "delivery_date", "search_text", "time_sensitive", "repeat_past_gift",
               "perishable", "refers_to", "chit_chat", "count", "exclude_shown", "prefer_brands")
_FLAG_PARAMS = ("repeat_past_gift", "time_sensitive", "perishable", "chit_chat", "exclude_shown", "prefer_brands")


class RouteParams(BaseModel):
    """What the router extracts for this turn only. Never saved directly."""

    recipient: str | None = None
    district: str | None = None
    occasion: str | None = None
    delivery_date: date | None = None
    search_text: str = ""
    constraints: TurnConstraints = TurnConstraints()
    time_sensitive: bool = False
    repeat_past_gift: bool = False
    perishable: bool | None = None
    # ids of products shown earlier in this chat that the message asks about ("the first one", "it", "that cake");
    # the orchestrator keeps only ids really shown in this session and loads them by id (no search)
    refers_to: list[str] = []
    # a `direct` message that is normal conversation, not about gifts, people, products or Kapruka ("how are you?",
    # "are you a real person?"): one quick chat reply instead of Writer + Checker (2026-12-14)
    chit_chat: bool = False
    # how many products the user asked for ("give me 10"); the writer shows up to synthesiser.max_products_asked
    count: int | None = Field(default=None, ge=1)
    # "other ones" / "you showed this before": leave out the products already shown in this chat (2026-12-14)
    exclude_shown: bool = False
    # "a good brand", "famous brands": products with a known brand are shown first
    prefer_brands: bool = False

    @model_validator(mode="before")
    @classmethod
    def _lift_misplaced(cls, data: object) -> object:
        """gpt-4o-mini sometimes nests these turn params inside `constraints` (which forbids extra keys): move
        them up instead of failing the whole route. A real value at the top level wins; an empty one (null, false,
        "") does not, because the LLM often writes every key with its default and puts the real value inside."""
        if isinstance(data, dict) and isinstance(data.get("constraints"), dict):
            cons = dict(data["constraints"])
            lifted = {k: cons.pop(k) for k in _PARAM_KEYS if k in cons}
            top = {k: v for k, v in data.items() if not (k in lifted and v in (None, False, ""))}
            data = {**lifted, **top, "constraints": cons}
        return data


Wants = Literal["ideas", "buy", "info", "chat"]


class GiftBrief(BaseModel):
    """What this chat has agreed so far (2026-12-14): one running note, saved with every turn of the session.

    The brief writer (`agents/brief.py`, its own small LLM call next to the router) sends only what THIS message
    adds or changes (the keys it gives); code merges that into the saved brief. It reads the meaning of the chat ("her" is the cousin from two turns ago,
    "I'll buy it" is the doll just shown), so a follow-up never starts from zero. Code only checks facts in it
    (`agents/brief.py`). It is never saved to the profile: Distill is the only writer of lasting facts.
    """

    model_config = ConfigDict(extra="ignore")

    recipient: str | None = None            # "cousin", "wife", "Nimali"
    recipient_gender: Literal["female", "male"] | None = None   # "her" → female
    district: str | None = None
    occasion: str | None = None
    delivery_date: date | None = None
    gift_kind: str | None = None            # only a kind the customer asked for: "doll", "chocolate cake"
    families: list[str] = []
    likes: list[str] = []                   # what the recipient is into, said in this chat
    budget_min_lkr: float | None = None
    budget_max_lkr: float | None = None
    chosen_ids: list[str] = []              # shown products the customer picked or is talking about
    wants: Wants = "ideas"                  # ideas: show products; buy: a chosen product; info: a question; chat
    open_to_anything: bool = False          # "anything", "surprise me": no questions before searching
    new_gift: bool = False                  # router only: a different gift starts a fresh brief

    @model_validator(mode="before")
    @classmethod
    def _loose(cls, data: object) -> object:
        """The LLM writes "unknown" for a gender, null for a list, or its own word for `wants`: keep the brief."""
        if not isinstance(data, dict):
            return data
        data = dict(data)
        if data.get("recipient_gender") not in ("female", "male"):
            data.pop("recipient_gender", None)  # left out, not set to null: a saved gender stays
        if data.get("wants") not in ("ideas", "buy", "info", "chat"):
            data.pop("wants", None)
        for k in ("families", "likes", "chosen_ids"):
            if not isinstance(data.get(k), list):
                data.pop(k, None)
        return data


class BriefUpdate(GiftBrief):
    """The brief writer's output: only the keys THIS message adds or changes, plus a one-line note of what the
    customer means (asked for first, so the model reads the chat before it fills the keys). The note is logged and
    shown in the Thinking panel, never saved."""

    meaning: str = ""
    asks_how_to_buy: bool = False   # "how can I purchase?": code answers with Kapruka's ordering steps


class RouteDecision(BaseModel):
    """The router's validated JSON output."""

    intents: list[Intent] = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str = ""
    params: RouteParams = RouteParams()
    clarify: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _flag_written_as_intent(cls, data: object) -> object:
        """gpt-4o-mini sometimes lists a true flag param as an intent (["catalog_search", "repeat_past_gift"]):
        move it into params instead of a failed parse and a retry. Any other unknown intent still fails."""
        if not isinstance(data, dict) or not isinstance(data.get("intents"), list):
            return data
        flags = [i for i in data["intents"] if i in _FLAG_PARAMS]
        if not flags:
            return data
        params = dict(data.get("params") or {})
        params.update({f: True for f in flags})
        return {**data, "intents": [i for i in data["intents"] if i not in _FLAG_PARAMS], "params": params}
