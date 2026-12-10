"""Request, response and SSE event models for the Concierge UI API (Phase 6)."""
from __future__ import annotations

from datetime import date

from pydantic import BaseModel, Field, field_validator

from concierge.agents.types import FaqView, ProductCard
from concierge.memory.recall import UsedFact
from concierge.memory.semantic import Recipient, UserProfile


class ChatRequest(BaseModel):
    user_id: str = Field(min_length=1, max_length=32)
    # used as a file name under data/sessions/: letters, digits, "_" and "-" only (no path tricks)
    session_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    message: str = Field(min_length=1, max_length=2000)

    @field_validator("message")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("message must not be empty")
        return v


class UserSummary(BaseModel):
    user_id: str
    name: str | None = None


class AllergyView(BaseModel):
    value: str
    severity: str | None = None


class HouseholdAllergyView(AllergyView):
    member: str | None = None


class PastGiftView(BaseModel):
    name: str
    occasion: str | None = None
    date: date
    outcome: str


class RecipientView(BaseModel):
    key: str
    relation: str
    name: str | None = None
    allergies: list[AllergyView] = []
    household_allergies: list[HouseholdAllergyView] = []
    dietary: list[str] = []
    likes: list[str] = []
    dislikes: list[str] = []
    district: str | None = None
    past_gifts: list[PastGiftView] = []

    @classmethod
    def of(cls, key: str, r: Recipient) -> "RecipientView":
        return cls(
            key=key, relation=r.relation, name=r.name,
            allergies=[AllergyView(value=f.value, severity=f.severity) for f in r.safety.allergies],
            household_allergies=[HouseholdAllergyView(value=f.value, severity=f.severity, member=f.member)
                                 for f in r.safety.household_allergies],
            dietary=[f.value for f in r.safety.dietary],
            likes=[f.value for f in r.taste.likes], dislikes=[f.value for f in r.taste.dislikes],
            district=r.logistics.district.value if r.logistics.district else None,
            past_gifts=[PastGiftView(name=g.name, occasion=g.occasion, date=g.date, outcome=g.outcome)
                        for g in r.past_gifts])


class ProfileView(BaseModel):
    user_id: str
    name: str | None = None
    recipients: list[RecipientView] = []

    @classmethod
    def of(cls, user_id: str, p: UserProfile) -> "ProfileView":
        return cls(user_id=user_id, name=p.user.name,
                   recipients=[RecipientView.of(k, r) for k, r in p.recipients.items()])


class AnswerEvent(BaseModel):
    answer: str
    products: list[ProductCard] = []
    faq: FaqView | None = None
    used_facts: list[UsedFact] = []
    intents: list[str] = []
    trace_url: str | None = None


class ErrorEvent(BaseModel):
    message: str
