"""Semantic memory: recipient profiles (CLAUDE.md §7 2d) and their store.

`data/recipient_profiles.json` is the source of truth and holds text only. Recall reads it; Distill is the only
writer, through `ProfileStore.update`, which re-reads the file under a process-wide lock so two background
Distills never lose each other's facts.
"""
from __future__ import annotations

import json
import re
import shutil
import threading
from datetime import date, datetime
from pathlib import Path
from typing import Any, Callable, Literal

from loguru import logger
from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

from concierge.config import PROJECT_ROOT
from concierge.crawler.store import write_json_atomic

DATA_DIR = PROJECT_ROOT / "data"
HEALTH_FLAGS = {"diabetic", "pregnant"}  # privacy: no other diagnoses are ever stored


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Fact(_Strict):
    value: str
    source: Literal["user_stated", "feedback", "order", "seed"]
    confidence: float = 1.0
    added_at: date
    last_confirmed: date
    severity: Literal["severe", "mild", "unknown"] | None = None
    member: str | None = None
    topic: str | None = None


class Safety(_Strict):
    allergies: list[Fact] = []
    intolerances: list[Fact] = []
    dietary: list[Fact] = []
    avoid_ingredients: list[Fact] = []
    health_flags: list[Fact] = []
    pollen_or_fragrance_sensitive: bool = False
    pets: list[Fact] = []
    household_allergies: list[Fact] = []

    @field_validator("health_flags")
    @classmethod
    def _fixed_health_flags(cls, v: list[Fact]) -> list[Fact]:
        bad = [f.value for f in v if f.value.strip().lower() not in HEALTH_FLAGS]
        if bad:
            raise ValueError(f"health_flags only allows {sorted(HEALTH_FLAGS)}, got {bad}")
        return v


class Budget(_Strict):
    min: float | None = None
    max: float | None = None


class Fit(_Strict):
    sizes: dict[str, Fact | None] = {}
    favourite_colours: list[Fact] = []
    disliked_colours: list[Fact] = []
    avoid_families: list[Fact] = []
    budget_lkr: dict[str, Budget] = {}
    language: Literal["si", "ta", "en"] | None = None
    already_owns: list[Fact] = []
    household_size: int | None = None


class Taste(_Strict):
    likes: list[Fact] = []
    dislikes: list[Fact] = []
    interests: list[Fact] = []
    favourite_brands: list[Fact] = []
    style: list[Fact] = []
    flavours: list[Fact] = []
    flower_preferences: list[Fact] = []
    notes: list[Fact] = []


class Logistics(_Strict):
    district: Fact | None = None
    area: Fact | None = None
    delivery_place: Literal["home", "office"] | None = None
    preferred_time: str | None = None
    surprise: bool | None = None


class ImportantDate(_Strict):
    occasion: str
    date: str  # "MM-DD"
    remind_days_before: int = 7

    @field_validator("date")
    @classmethod
    def _mm_dd(cls, v: str) -> str:
        if not re.fullmatch(r"(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])", v):
            raise ValueError("important date must be MM-DD")
        return v


class Occasions(_Strict):
    important_dates: list[ImportantDate] = []
    celebrates: list[str] = []


class PastGift(_Strict):
    product_id: str
    name: str
    category_path: list[str] = []
    occasion: str | None = None
    date: date
    outcome: Literal["loved", "ok", "disliked", "unknown"] = "unknown"
    reason: str | None = None


class Recipient(_Strict):
    relation: str
    name: str | None = None
    aliases: list[str] = []
    formality: Literal["intimate", "casual", "formal"] | None = None
    gender: Literal["female", "male", "other"] | None = None
    birth_year: int | None = None
    age_group: Literal["baby", "kids", "teen", "adult", "senior"] | None = None
    safety: Safety = Safety()
    fit: Fit = Fit()
    taste: Taste = Taste()
    logistics: Logistics = Logistics()
    occasions: Occasions = Occasions()
    past_gifts: list[PastGift] = []
    updated_at: datetime | None = None


class Sender(_Strict):
    name: str | None = None
    district: str | None = None
    default_budget_lkr: float | None = None
    gift_wrap: bool | None = None
    card_tone: str | None = None
    reply_language: Literal["si", "ta", "en"] | None = None


class UserProfile(_Strict):
    user: Sender = Sender()
    recipients: dict[str, Recipient] = {}


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.strip().lower()).strip("_")


def recipient_key(profile: UserProfile, relation: str, name: str | None) -> str:
    """Key for a recipient: the relation slug, or relation + name when that slug is a different person."""
    key = _slug(relation)
    existing = profile.recipients.get(key)
    if existing is None or not name or not existing.name or existing.name.strip().lower() == name.strip().lower():
        return key
    return f"{key}_{_slug(name)}"


_LOCK = threading.RLock()


class ProfileUnreadable(RuntimeError):
    """The stored record of this user fails validation: it is kept as it is and never overwritten."""


class ProfileStore:
    def __init__(self, path: Path = DATA_DIR / "recipient_profiles.json") -> None:
        self.path = Path(path)
        self._corrupt = False
        self._skipped: dict[str, Any] = {}  # raw JSON of users that failed validation, written back unchanged

    def load(self) -> dict[str, UserProfile]:
        self._corrupt = False
        self._skipped = {}
        if not self.path.exists():
            return {}
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                raise ValueError("top level must be an object")
        except (json.JSONDecodeError, ValueError, OSError) as err:
            logger.warning("profiles file {} unreadable ({}); starting empty", self.path, err)
            self._corrupt = True
            return {}
        out: dict[str, UserProfile] = {}
        for user_id, data in raw.items():
            try:
                out[user_id] = UserProfile.model_validate(data)
            except ValidationError as err:
                logger.error("profile {} cannot be read and is kept unchanged: {}", user_id,
                             str(err).splitlines()[0])
                self._skipped[user_id] = data
        return out

    def get(self, user_id: str) -> UserProfile | None:
        return self.load().get(user_id)

    def _write(self, profiles: dict[str, UserProfile]) -> None:
        if self._corrupt and self.path.exists():
            shutil.copyfile(self.path, self.path.with_name(self.path.name + ".corrupt"))
            logger.warning("kept the unreadable profiles file as {}", self.path.name + ".corrupt")
            self._corrupt = False
        out: dict[str, Any] = dict(self._skipped)
        out.update({uid: p.model_dump(mode="json") for uid, p in profiles.items()})
        write_json_atomic(self.path, out)

    def update(self, user_id: str, fn: Callable[[UserProfile], None]) -> UserProfile:
        """Re-read, apply `fn` to the user's profile (created if missing) and write, all under one lock."""
        with _LOCK:
            profiles = self.load()
            if user_id in self._skipped:
                raise ProfileUnreadable(f"profile {user_id!r} failed validation; fix the file by hand")
            profile = profiles.get(user_id) or UserProfile()
            fn(profile)
            profiles[user_id] = UserProfile.model_validate(profile.model_dump())
            self._write(profiles)
            return profiles[user_id]

    def replace_all(self, profiles: dict[str, UserProfile]) -> None:
        """Replace every user (the seed script): unreadable users are dropped here, on purpose."""
        with _LOCK:
            self.load()
            self._skipped = {}
            self._write(profiles)
