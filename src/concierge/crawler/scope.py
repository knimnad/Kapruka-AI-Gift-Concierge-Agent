"""Crawl scope: which Kapruka categories to crawl, caps, and politeness (config/crawl_scope.yaml)."""
from __future__ import annotations

from pathlib import Path
from urllib.parse import unquote

import yaml
from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from concierge.config import PROJECT_ROOT

DEFAULT_SCOPE_PATH = PROJECT_ROOT / "config" / "crawl_scope.yaml"


def normalize_l1(slug: str) -> str:
    """Kapruka L1 slug → our id: URL-decoded, lowercase, spaces → '_' ("home lifestyle" → "home_lifestyle")."""
    return "_".join(unquote(slug).strip().lower().split())


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class VisionRetry(_Frozen):
    temperature: float
    frequency_penalty: float
    presence_penalty: float
    max_tokens: int
    attempts: int

    def sampling(self) -> dict[str, float]:
        return {"temperature": self.temperature, "frequency_penalty": self.frequency_penalty,
                "presence_penalty": self.presence_penalty, "max_tokens": self.max_tokens}


class VisionScope(_Frozen):
    enabled: bool
    read_extra_images: bool
    timeout_s: float
    retry: VisionRetry | None = None


class CrawlScope(_Frozen):
    base_url: str
    user_agent: str
    delay_s: float
    jitter_s: float
    image_delay_s: float
    timeout_s: float
    max_retries: int
    include_l1: list[str]
    skip_l1: list[str]
    leaf_cap: int
    max_products_per_l1: int
    max_products_total: int
    images_per_product: int
    image_max_px: int
    image_min_px: int
    raw_snapshots_per_group: int
    vision: VisionScope
    # L1s whose listing pages hide products (liquor: "are you over 18?" pop-up, which the bot
    # never clicks). Their products come from the product-feed sitemap: ids containing the text.
    feed_l1_patterns: dict[str, str] = {}
    # L1s whose listing pages show no product cards until the over-18 click (never made), but still
    # link a few of their products in the page: those links whose id contains the text are selected.
    link_l1_patterns: dict[str, str] = {}

    @field_validator("include_l1", "skip_l1")
    @classmethod
    def _normalize(cls, v: list[str]) -> list[str]:
        return [normalize_l1(s) for s in v]

    @field_validator("feed_l1_patterns", "link_l1_patterns")
    @classmethod
    def _normalize_keys(cls, v: dict[str, str]) -> dict[str, str]:
        return {normalize_l1(k): p.lower() for k, p in v.items()}

    @model_validator(mode="after")
    def _no_overlap(self) -> "CrawlScope":
        both = sorted(set(self.include_l1) & set(self.skip_l1))
        if both:
            raise ValueError(f"categories both included and skipped: {', '.join(both)}")
        for name in ("feed_l1_patterns", "link_l1_patterns"):
            extra = sorted(set(getattr(self, name)) - set(self.include_l1))
            if extra:
                raise ValueError(f"{name} for categories not included: {', '.join(extra)}")
        return self


def load_scope(path: Path = DEFAULT_SCOPE_PATH) -> CrawlScope:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return CrawlScope(**data)
