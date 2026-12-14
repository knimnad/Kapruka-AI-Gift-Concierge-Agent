"""Results passed between the orchestrator, the specialists and the synthesiser."""
from __future__ import annotations

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from concierge.memory.long_term import CatalogHit, FaqHit
from concierge.memory.recall import RecallResult, UsedFact
from concierge.memory.semantic import UserProfile
from concierge.memory.short_term import ShownProduct
from concierge.state import GiftBrief, RouteDecision, TurnConstraints


class StepEvent(BaseModel):
    """One small UI event per orchestrator step."""

    step: str
    status: Literal["ok", "skipped", "error"]
    summary: str
    latency_ms: int = 0
    data: dict | None = None  # small structured extras for the UI (CRAG, cache, memory change)


class DeliveryResult(BaseModel):
    district: str | None
    feasible: bool
    earliest_date: date | None
    same_day: bool = False
    reason: str
    source: str | None = None
    assumed: list[str] = []
    district_from: str | None = None  # said | recipient | sender: where the district came from


class LogisticsResult(BaseModel):
    general: DeliveryResult | None = None
    per_product: dict[str, DeliveryResult] = {}
    error: str | None = None


class PastGiftOutcome(BaseModel):
    product_id: str
    name: str
    status: Literal["available", "not_in_catalog", "out_of_stock", "over_budget", "unsafe"]
    detail: str = ""


class CatalogResult(BaseModel):
    hits: list[CatalogHit] = []
    weak: bool = False
    crag_triggered: bool = False
    relaxations: list[str] = []
    hits_before_crag: int | None = None  # first search's hit count when CRAG ran
    past_gift: PastGiftOutcome | None = None
    from_chat: bool = False  # products shown earlier in this chat, loaded by id ("the first one"), no search
    error: str | None = None


class WebHit(BaseModel):
    url: str
    title: str
    content: str
    score: float = 0.0


class FaqResult(BaseModel):
    cached_answer: str | None = None
    chunks: list[FaqHit] = []
    web: list[WebHit] = []
    sources: list[str] = []
    cag_hit: bool = False
    crag_triggered: bool = False
    tavily_called: bool = False
    incomplete: bool = False
    error: str | None = None


class DirectResult(BaseModel):
    note: str = ""


class Draft(BaseModel):
    answer: str
    product_ids: list[str] = []
    asked_question: bool = False
    from_fallback: bool = False   # set by code when the synthesiser LLM failed; never cached


class Violation(BaseModel):
    """One problem Reflect found in a draft. `blocking=False` is a warning only."""

    product_id: str | None = None
    type: str
    detail: str
    source: Literal["critic", "safety_check"]
    blocking: bool = True


class CriticViolation(BaseModel):
    product_id: str | None = None
    type: str
    detail: str


class CriticVerdict(BaseModel):
    """The LLM critic's JSON: {"pass", "violations", "preference_score", "suggestions"}."""

    model_config = ConfigDict(populate_by_name=True)

    passed: bool = Field(alias="pass")
    violations: list[CriticViolation] = []
    preference_score: float = Field(default=1.0, ge=0.0, le=1.0)
    suggestions: list[str] = []
    error: str | None = None  # set by code when the critic LLM failed; never by the LLM


class ReflectOutcome(BaseModel):
    """What the Reflect/Revise loop returns to the orchestrator."""

    draft: Draft
    passed: bool
    iterations: int
    violations: list[Violation] = []   # every violation of every round
    by_critic: int = 0                 # blocking violations found by the LLM critic (all rounds)
    by_safety_check: int = 0           # blocking violations found by the code safety check (all rounds)
    missed_by_critic: int = 0          # code-check violations the critic did not flag on the same product
    critic_errors: int = 0
    preference_score: float | None = None  # the last critic verdict's score (None: no critic verdict)


class AgentState(BaseModel):
    """Everything one turn knows. Memory is read once in Recall; specialists only read it from here."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    user_id: str
    session_id: str
    message: str
    now: datetime
    recall: RecallResult | None = None
    profile: UserProfile | None = None
    route: RouteDecision | None = None
    constraints: TurnConstraints = TurnConstraints()
    assumed_budget_lkr: float | None = None  # the usual budget, used because the answer to "what's your budget?" gave none
    brief: GiftBrief | None = None  # what this chat has agreed so far (2026-12-14)
    catalog: CatalogResult | None = None
    logistics: LogisticsResult | None = None
    faq: FaqResult | None = None
    direct: DirectResult | None = None


class DeliveryBadge(BaseModel):
    """The UI's delivery badge for one product card."""

    feasible: bool
    earliest_date: date | None = None
    reason: str = ""


class ProductCard(BaseModel):
    """One product as the UI shows it: real catalog fields only, the photo from the original image_url."""

    id: str
    name: str
    price_lkr: float | None = None
    image_url: str | None = None
    availability: str | None = None
    url: str | None = None
    delivery: DeliveryBadge | None = None


class FaqView(BaseModel):
    """FAQ source links and where the answer came from (cache or live web)."""

    sources: list[str] = []
    from_cache: bool = False
    live_web: bool = False


class TurnResult(BaseModel):
    answer: str
    products: list[ShownProduct] = []
    product_cards: list[ProductCard] = []
    faq: FaqView | None = None
    used_facts: list[UsedFact] = []
    route: RouteDecision
    constraints: TurnConstraints
    events: list[StepEvent] = []
    usage: dict[str, float] = {}
    metrics: dict[str, float] = {}  # this turn's LangFuse scores (Phase 5)
    trace_url: str | None = None


def delivery_district_from(state: "AgentState") -> str | None:
    """Where this turn's delivery district came from (said | recipient | sender), from any delivery check."""
    lg = state.logistics
    if lg is None:
        return None
    results = ([lg.general] if lg.general else []) + list(lg.per_product.values())
    return next((r.district_from for r in results if r.district_from), None)
