"""Hybrid Recall (CLAUDE.md §6): runs first in every turn and fills the memory part of the agent state.

1. Short-term turns (60% of the token budget).
2. Exact lookup of the recipient(s) by relation / name / aliases, never by similarity. Their whole safety group,
   fit, logistics, occasions and past gifts are always loaded and are never cut by the budget. With no
   recipient found, a safety summary of every recipient is loaded instead.
3. Taste facts (40% budget, after the structured facts): all of them for small profiles, else topic-first
   (keyword topics + last shown families, expanded once by related_topics), then a similarity fill.
"""
from __future__ import annotations

import json
import re
from datetime import date
from functools import lru_cache
from typing import Callable, Literal

import numpy as np
from pydantic import BaseModel

from concierge import tracing
from concierge.config import Settings, get_settings
from concierge.ingest.rules_config import get_profile_mapping, get_taxonomy
from concierge.llm.client import embed
from concierge.memory.fact_embeddings import EmbedFn, FactEmbeddingCache, fact_key
from concierge.memory.semantic import Fact, ProfileStore, Recipient, UserProfile
from concierge.memory.short_term import ShortTermMemory, Turn
from concierge.memory.tokens import count_tokens


class UsedFact(BaseModel):
    recipient: str
    field: str
    value: str
    how: Literal["exact", "topic", "similarity", "all"]
    score: float | None = None


class RecallResult(BaseModel):
    recipients: list[str] = []
    summary_mode: bool = False
    recalled_st: list[Turn] = []
    recalled_structured: dict[str, dict] = {}
    recalled_soft: list[UsedFact] = []
    used_facts: list[UsedFact] = []
    stale_facts: list[UsedFact] = []


# ---------- recipient matching ----------

def _phrases(key: str, rec: Recipient) -> set[str]:
    words = {key.replace("_", " "), rec.relation, *(rec.aliases or [])}
    if rec.name:
        words.add(rec.name)
    return {" ".join(w.lower().split()) for w in words if w and w.strip()}


def match_recipients(message: str, profile: UserProfile) -> list[str]:
    """Recipients named in the message (whole words only), in the order they first appear."""
    text = " ".join(message.lower().split())
    first_pos: dict[str, int] = {}
    for key, rec in profile.recipients.items():
        for phrase in sorted(_phrases(key, rec), key=len, reverse=True):
            m = re.search(rf"(?<![\w-]){re.escape(phrase)}(?![\w-])", text)
            if m:
                first_pos[key] = min(first_pos.get(key, m.start()), m.start())
    return sorted(first_pos, key=first_pos.__getitem__)


# ---------- topics ----------

@lru_cache(maxsize=1)
def _topic_patterns() -> tuple[tuple[str, re.Pattern[str]], ...]:
    out = []
    for name, fam in get_taxonomy().families.items():
        if fam.keywords:
            alts = "|".join(re.escape(k.lower()) for k in sorted(fam.keywords, key=len, reverse=True))
            out.append((name, re.compile(rf"(?<!\w)(?:{alts})(?!\w)")))
    return tuple(out)


def detect_topics(message: str, last_families: list[str]) -> set[str]:
    text = message.lower()
    found = {name for name, pat in _topic_patterns() if pat.search(text)}
    found |= {f for f in last_families if f}
    related = get_profile_mapping().related_topics
    return found | {t for f in found for t in related.get(f, [])}


# ---------- Recall ----------

class Recall:
    def __init__(self, store: ProfileStore, cache: FactEmbeddingCache, *, embed_fn: EmbedFn = embed,
                 settings: Settings | None = None, today_fn: Callable[[], date] = date.today) -> None:
        self.store = store
        self.cache = cache
        self.embed_fn = embed_fn
        self.settings = settings or get_settings()
        self.today_fn = today_fn
        self.mapping = get_profile_mapping()

    @tracing.observe(name="recall")
    def run(self, user_id: str, message: str, st: ShortTermMemory, *, topic_first: bool = True) -> RecallResult:
        cfg = self.settings.recall
        st_budget = int(cfg.token_budget * cfg.st_share)
        lt_budget = int(cfg.token_budget * cfg.lt_share)
        res = RecallResult(recalled_st=st.recent(st_budget))
        profile = self.store.get(user_id)
        if profile is None or not profile.recipients:
            return res

        recipients = match_recipients(message, profile)
        if not recipients:
            recipients = [r for r in st.last_recipients() if r in profile.recipients]
        if not recipients:
            res.summary_mode = True
            res.recalled_structured = {k: self._safety_summary(r) for k, r in profile.recipients.items()}
            res.used_facts = [u for k, r in profile.recipients.items() for u in self._exact_facts(k, r, summary=True)]
            return res

        res.recipients = recipients
        res.recalled_structured = {k: self._structured(profile.recipients[k]) for k in recipients}
        res.used_facts = [u for k in recipients for u in self._exact_facts(k, profile.recipients[k])]
        res.stale_facts = [u for k in recipients for u in self._stale(k, profile.recipients[k])]

        used = count_tokens(json.dumps(res.recalled_structured, ensure_ascii=False))
        soft: list[UsedFact] = []
        families = [p.family for p in st.last_shown_products() if p.family]
        for key in recipients:
            soft += self._taste_facts(user_id, key, profile.recipients[key], message, families, topic_first)
        for fact in soft:
            cost = count_tokens(f"{fact.field}: {fact.value}")
            if used + cost > lt_budget:
                break
            res.recalled_soft.append(fact)
            used += cost
        res.used_facts += res.recalled_soft
        return res

    # ----- structured (exact) -----

    @staticmethod
    def _structured(rec: Recipient) -> dict:
        return {
            "relation": rec.relation, "name": rec.name, "gender": rec.gender, "age_group": rec.age_group,
            "birth_year": rec.birth_year, "formality": rec.formality,
            "safety": rec.safety.model_dump(mode="json"),
            "fit": rec.fit.model_dump(mode="json", exclude_defaults=True),
            "logistics": rec.logistics.model_dump(mode="json", exclude_defaults=True),
            "occasions": rec.occasions.model_dump(mode="json", exclude_defaults=True),
            "past_gifts": [g.model_dump(mode="json") for g in rec.past_gifts],
        }

    @staticmethod
    def _safety_summary(rec: Recipient) -> dict:
        s = rec.safety
        return {"allergies": [f.model_dump(mode="json") for f in s.allergies],
                "household_allergies": [f.model_dump(mode="json") for f in s.household_allergies],
                "pets": [f.model_dump(mode="json") for f in s.pets],
                "district": rec.logistics.district.value if rec.logistics.district else None}

    def _exact_facts(self, key: str, rec: Recipient, summary: bool = False) -> list[UsedFact]:
        out: list[UsedFact] = []
        fields = (["allergies", "household_allergies", "pets"] if summary
                  else [f for f in self.mapping.safety_fields if isinstance(getattr(rec.safety, f, None), list)])
        for field in fields:
            for fact in getattr(rec.safety, field):
                out.append(UsedFact(recipient=key, field=field, value=fact.value, how="exact"))
        if rec.logistics.district:
            out.append(UsedFact(recipient=key, field="district", value=rec.logistics.district.value, how="exact"))
        if not summary:
            out += [UsedFact(recipient=key, field="past_gifts", value=g.name, how="exact") for g in rec.past_gifts]
        return out

    def _stale(self, key: str, rec: Recipient) -> list[UsedFact]:
        days = self.settings.profile.stale_after_days
        today = self.today_fn()
        out: list[UsedFact] = []
        for field, spec in self.mapping.fields.items():
            if not spec.stale_key or spec.group not in ("fit", "logistics"):
                continue
            value = getattr(getattr(rec, spec.group), field, None)
            items: list[tuple[str, Fact]] = []
            if isinstance(value, Fact):
                items = [(spec.stale_key, value)]
            elif isinstance(value, dict):
                items = [("sizes_kids" if k == "kids" else spec.stale_key, v)
                         for k, v in value.items() if isinstance(v, Fact)]
            for stale_key, fact in items:
                limit = days.get(stale_key)
                if limit is not None and (today - fact.last_confirmed).days > limit:
                    out.append(UsedFact(recipient=key, field=field, value=fact.value, how="exact"))
        return out

    # ----- taste (soft) -----

    def _taste_facts(self, user_id: str, key: str, rec: Recipient, message: str,
                     last_families: list[str], topic_first: bool = True) -> list[UsedFact]:
        cfg = self.settings.recall
        facts = [(field, f) for field in self.mapping.taste_fields for f in getattr(rec.taste, field)]
        if len(facts) < cfg.recall_load_all_threshold:
            return [UsedFact(recipient=key, field=field, value=f.value, how="all") for field, f in facts]

        topics = detect_topics(message, last_families) if topic_first else set()
        picked = [UsedFact(recipient=key, field=field, value=f.value, how="topic")
                  for field, f in facts if f.topic in topics]
        taken = {(u.field, u.value) for u in picked}

        rest = {fact_key(user_id, key, field, f.value): (field, f) for field, f in facts
                if (field, f.value) not in taken}
        cached = [c for c in self.cache.facts_for(user_id, key)
                  if fact_key(user_id, key, c.field, c.text) in rest and c.embedding]
        if cached:
            query = self.embed_fn([message], "query" if cfg.use_query_prefix else "passage")[0]
            scores = self.cache.matrix(cached) @ np.asarray(query, dtype=np.float32)
            order = np.argsort(-scores)[: cfg.recall_top_k]
            for i in order:
                if scores[i] < cfg.recall_min_score:
                    break
                c = cached[int(i)]
                picked.append(UsedFact(recipient=key, field=c.field, value=c.text, how="similarity",
                                       score=float(scores[i])))
        return picked
