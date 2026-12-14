"""CAG: a semantic answer cache for the FAQ path only (Week 07).

Question vs cached question is a symmetric comparison, so both sides use `kind="passage"`. Expired entries are
ignored and removed. `cacheable` holds the save rules: FAQ-only turns, kapruka.com sources, and no personal data,
products, prices or stock in the answer.
"""
from __future__ import annotations

import re
import uuid
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from typing import Literal
from urllib.parse import urlparse

from loguru import logger
from pydantic import BaseModel
from qdrant_client import QdrantClient, models

from concierge import tracing
from concierge.config import get_settings
from concierge.llm.client import embed
from concierge.memory.vector_store import CAG, get_qdrant

Kind = Literal["stable", "time_sensitive"]
_MONTHS = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*"
_DATE = re.compile(rf"\b\d{{1,2}}/\d{{1,2}}(?:/\d{{2,4}})?\b|\b\d{{1,2}}(?:st|nd|rd|th)\b|"
                   rf"\b{_MONTHS}\s+\d{{1,2}}\b|\b\d{{1,2}}\s+{_MONTHS}\b|\b\d{{4}}-\d{{2}}-\d{{2}}\b", re.I)
_PRICE = re.compile(r"\b(?:rs\.?|lkr|usd)\s*\d|\d[\d,.]*\s*(?:rs\.?|lkr|usd)\b|\$\s*\d|\b(?:lkr|usd)\b", re.I)
_STOCK = re.compile(r"\b(?:in stock|out of stock|sold out|available now|stock)\b", re.I)


class CagEntry(BaseModel):
    question: str
    answer: str
    sources: list[str]
    kind: Kind
    created_at: datetime
    expires_at: datetime
    writer_version: int = 0  # the writer prompt version that wrote the answer; 0 = saved before versions


def writer_version() -> int:
    """The writer prompt's version: an answer written by an older writer is not served (2026-12-15: an old answer
    about cake orders only kept coming back for "can I pay cash on delivery?")."""
    from concierge.llm.prompts import SYNTHESISER_SYSTEM
    return SYNTHESISER_SYSTEM.version


def _has_phrase(text: str, phrase: str) -> bool:
    return bool(re.search(rf"(?<!\w){re.escape(phrase.lower())}(?!\w)", text.lower()))


def is_time_sensitive(question: str, flag: bool) -> bool:
    """The router's flag, a keyword from `cag.time_sensitive_keywords`, or a date in the question."""
    if flag:
        return True
    if any(_has_phrase(question, k) for k in get_settings().cag.time_sensitive_keywords):
        return True
    return bool(_DATE.search(question))


def is_kapruka_url(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host == "kapruka.com" or host.endswith(".kapruka.com")


def cacheable(*, intents: list[str], answer: str, sources: list[str], personal_terms: list[str],
              product_names: list[str], shown_products: int) -> tuple[bool, str]:
    """(may this answer be cached?, why not). Never cache anything personal or product-related."""
    if list(intents) != ["faq"]:
        return False, "not a FAQ-only turn"
    if not sources:
        return False, "no sources"
    if not all(is_kapruka_url(u) for u in sources):
        return False, "a source is not on kapruka.com"
    if shown_products:
        return False, "the answer shows products"
    if _PRICE.search(answer):
        return False, "the answer has a price"
    if _STOCK.search(answer):
        return False, "the answer mentions stock"
    if any(t and _has_phrase(answer, t) for t in personal_terms):
        return False, "the answer has personal data"
    if any(n and n.lower() in answer.lower() for n in product_names):
        return False, "the answer names a product"
    return True, ""


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class CagCache:
    def __init__(self, client: QdrantClient | None = None, embed_fn: Callable = embed,
                 now_fn: Callable[[], datetime] = _utcnow, collection: str = CAG) -> None:
        self._client, self.embed_fn, self.now_fn = client, embed_fn, now_fn
        self.collection = collection  # the eval uses its own collection, never the real cache

    @property
    def client(self) -> QdrantClient:
        if self._client is None:
            self._client = get_qdrant()
        return self._client

    def _vec(self, text: str) -> list[float]:
        return self.embed_fn([text], "passage")[0].tolist()

    @tracing.observe(name="cag_lookup")
    def lookup(self, question: str) -> CagEntry | None:
        if not self.client.collection_exists(self.collection):
            return None
        res = self.client.query_points(self.collection, query=self._vec(question), using="text", limit=5,
                                       with_payload=True, score_threshold=get_settings().cag.threshold)
        now = self.now_fn()
        for p in res.points:
            try:
                entry = CagEntry.model_validate(p.payload)
            except Exception:  # a broken entry is removed, never served
                self.client.delete(self.collection, points_selector=models.PointIdsList(points=[p.id]))
                continue
            if entry.expires_at <= now or entry.writer_version != writer_version():
                self.client.delete(self.collection, points_selector=models.PointIdsList(points=[p.id]))
                continue
            return entry
        return None

    @tracing.observe(name="cag_save")
    def save(self, question: str, answer: str, sources: list[str], kind: Kind) -> bool:
        s = get_settings().cag
        hours = s.ttl_time_sensitive_hours if kind == "time_sensitive" else s.ttl_stable_hours
        if hours <= 0 or not self.client.collection_exists(self.collection):
            return False
        now = self.now_fn()
        entry = CagEntry(question=question, answer=answer, sources=sources, kind=kind, created_at=now,
                         expires_at=now + timedelta(hours=hours), writer_version=writer_version())
        pid = str(uuid.uuid5(uuid.NAMESPACE_URL, " ".join(question.lower().split())))
        point = models.PointStruct(id=pid, vector={"text": self._vec(question)}, payload=entry.model_dump(mode="json"))
        self.client.upsert(self.collection, points=[point])
        logger.info("CAG saved ({}, {} h): {}", kind, hours, question[:60])
        return True

    def purge_expired(self) -> int:
        if not self.client.collection_exists(self.collection):
            return 0
        now, expired, offset = self.now_fn(), [], None
        while True:
            pts, offset = self.client.scroll(self.collection, limit=256, offset=offset, with_payload=True)
            for p in pts:
                try:
                    if CagEntry.model_validate(p.payload).expires_at <= now:
                        expired.append(p.id)
                except Exception:
                    expired.append(p.id)
            if offset is None:
                break
        if expired:
            self.client.delete(self.collection, points_selector=models.PointIdsList(points=expired))
        return len(expired)
