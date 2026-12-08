"""Distill (CLAUDE.md §6): after the answer is sent, extract lasting facts and add / overwrite / skip them.

Distill is the only writer of recipient profiles. Safety facts follow stricter rules than everything else:
they are stored only when the user's own message states them, severity only goes up automatically, and they
are removed only on an explicit user statement (`action: "remove"`).
"""
from __future__ import annotations

import json
import re
from datetime import date, datetime, timezone
from typing import Any, Callable, Literal

import numpy as np
from loguru import logger
from pydantic import BaseModel, ValidationError

from concierge import tracing
from concierge.config import PROJECT_ROOT, get_settings
from concierge.ingest.rules_config import get_profile_mapping, get_tag_rules, get_taxonomy, normalise
from concierge.llm.client import LLMError, chat_json, embed
from concierge.llm.prompts import get_prompt_text
from concierge.memory.fact_embeddings import EmbedFn, FactEmbeddingCache
from concierge.memory.recall import match_recipients
from concierge.memory.semantic import (Budget, Fact, ImportantDate, PastGift, ProfileStore, ProfileUnreadable,
                                       Recipient, UserProfile, recipient_key)
from concierge.memory.short_term import ShownProduct

PROMPT_NAME = "kapruka-distill-facts"
SEVERITY_RANK = {"mild": 0, "unknown": 1, "severe": 2}  # unknown severity is treated as severe downstream
SENDER_KEYS = {"user", "me", "myself", "sender"}


class ExtractedFact(BaseModel):
    recipient: str
    field: str
    value: str
    action: Literal["add", "remove"] = "add"
    severity: Literal["severe", "mild", "unknown"] | None = None
    member: str | None = None
    topic: str | None = None
    product_id: str | None = None
    name: str | None = None
    key: str | None = None


class DistillOutput(BaseModel):
    facts: list[ExtractedFact] = []


class Change(BaseModel):
    recipient: str
    field: str
    action: Literal["new", "update", "duplicate", "removed", "rejected"]
    old: str | None = None
    new: str | None = None
    reason: str = ""


# ---------- trigger ----------

def should_distill(message: str, intents: list[str] | None, matched_recipients: list[str]) -> tuple[bool, str]:
    text = message.strip()
    if len(text) < get_settings().distill.min_message_chars:
        return False, "message too short"
    plain = re.sub(r"[^\w\s]", "", text.lower()).strip()
    if plain in {s.lower() for s in get_tag_rules().small_talk}:
        return False, "small talk"
    if intents == ["direct"] and not matched_recipients:
        return False, "direct chat with no recipient"
    return True, "ok"


# ---------- extract ----------

def render_prompt(text: str) -> str:
    m = get_profile_mapping()
    fields = [f"{name} ({spec.group})" for name, spec in m.fields.items()] + ["past_gifts (history)"]
    fields += [f"{name} (sender; recipient \"user\")" for name in m.sender_fields]
    return text.replace("<<FIELDS>>", ", ".join(dict.fromkeys(fields))).replace("<<TOPICS>>", ", ".join(m.topics))


def _profile_brief(profile: UserProfile | None) -> dict[str, Any]:
    if profile is None:
        return {}
    return {key: {"relation": r.relation, "name": r.name, "aliases": r.aliases,
                  "safety": r.safety.model_dump(mode="json", exclude_defaults=True),
                  "taste": {f: [x.value for x in getattr(r.taste, f)] for f in get_profile_mapping().taste_fields
                            if getattr(r.taste, f)}}
            for key, r in profile.recipients.items()}


def extract_facts(message: str, answer: str, profile: UserProfile | None, shown: list[ShownProduct], *,
                  chat_json_fn: Callable[..., DistillOutput] = chat_json) -> list[ExtractedFact]:
    """One LLM call (traced by the client as the `distill_facts` generation)."""
    system = render_prompt(get_prompt_text(PROMPT_NAME))
    body = json.dumps({"user_message": message, "assistant_answer": answer,
                       "products_shown": [{"id": p.id, "name": p.name} for p in shown],
                       "current_profiles": _profile_brief(profile)}, ensure_ascii=False)
    out = chat_json_fn([{"role": "system", "content": system}, {"role": "user", "content": body}],
                       DistillOutput, name="distill_facts")
    return list(out.facts)


# ---------- decide ----------

def _words_in(message: str, value: str) -> bool:
    """True when the value, its canonical form or a synonym appears in the message (whole words)."""
    rules = get_tag_rules()
    canonical = normalise(value, rules)
    candidates = {value.lower().strip(), canonical, *[w.lower() for w in rules.synonyms.get(canonical, [])]}
    text = message.lower()
    return any(re.search(rf"(?<!\w){re.escape(c)}(?!\w)", text) for c in candidates if c)


def _any_phrase(message: str, phrases: list[str]) -> bool:
    text = message.lower().replace("’", "'")
    return any(re.search(rf"(?<!\w){re.escape(p.lower())}(?!\w)", text) for p in phrases if p)


def _direct_topic(value: str) -> str:
    text = value.lower()
    for name, fam in get_taxonomy().families.items():
        if any(re.search(rf"(?<!\w){re.escape(k.lower())}(?!\w)", text) for k in fam.keywords):
            return name
    return "general"


def _fact(value: str, today: date, **kw: Any) -> Fact:
    return Fact(value=value, source="user_stated", confidence=1.0, added_at=today, last_confirmed=today,
                **{k: v for k, v in kw.items() if v is not None})


def _cos(embed_fn: EmbedFn, a: str, others: list[str]) -> np.ndarray:
    if not others:
        return np.zeros(0)
    vecs = embed_fn([a, *others], "passage")
    return vecs[1:] @ vecs[0]


def _resolve_recipient(profile: UserProfile, fact: ExtractedFact) -> str:
    if fact.name:
        by_name = [k for k in match_recipients(fact.name, profile)
                   if (profile.recipients[k].name or "").lower() == fact.name.strip().lower()]
        if by_name:
            return by_name[0]
    found = [k for k in match_recipients(fact.recipient, profile)
             if not fact.name or not profile.recipients[k].name]
    if found:
        return found[0]
    key = recipient_key(profile, fact.recipient, fact.name)
    if key not in profile.recipients:
        profile.recipients[key] = Recipient(relation=fact.recipient.strip().lower(),
                                            name=fact.name, aliases=[fact.recipient.strip().lower()])
    return key


def apply_fact(profile: UserProfile, fact: ExtractedFact, *, message: str, shown: list[ShownProduct], today: date,
               embed_fn: EmbedFn, catalog_ids: set[str]) -> Change:
    """Apply one extracted fact to `profile` in place and say what happened."""
    m = get_profile_mapping()
    value = " ".join(fact.value.strip().split())
    if fact.recipient.strip().lower() in SENDER_KEYS:
        return _apply_sender(profile, fact.field, value)
    if not value or (fact.field not in m.fields and fact.field != "past_gifts"):
        return Change(recipient=fact.recipient, field=fact.field, action="rejected", new=value, reason="unknown field")
    if fact.field in ("relation",):
        return Change(recipient=fact.recipient, field=fact.field, action="rejected", new=value, reason="read-only")
    group = "history" if fact.field == "past_gifts" else m.fields[fact.field].group

    if group == "safety":
        cues = m.flag_cues.get(fact.field)
        stated = _any_phrase(message, cues) if cues else _words_in(message, value)
        if not stated:
            return Change(recipient=fact.recipient, field=fact.field, action="rejected", new=value,
                          reason="safety fact not stated by the user")
        if fact.action == "remove" and not _any_phrase(message, m.safety_remove_cues):
            return Change(recipient=fact.recipient, field=fact.field, action="rejected", new=value,
                          reason="no change stated: a safety fact is removed only when the user says so")

    key = _resolve_recipient(profile, fact)
    rec = profile.recipients[key]
    ch = _dispatch(rec, key, group, fact, value, message=message, shown=shown, today=today,
                   embed_fn=embed_fn, catalog_ids=catalog_ids)
    if ch.action in ("new", "update", "removed"):
        rec.updated_at = datetime.now(timezone.utc)
    return ch


def _dispatch(rec: Recipient, key: str, group: str, fact: ExtractedFact, value: str, **ctx: Any) -> Change:
    field = fact.field
    if group == "history":
        return _past_gift(rec, key, fact, value, ctx["shown"], ctx["catalog_ids"], ctx["today"])
    if group == "taste":
        return _taste(rec, key, fact, value, ctx["today"], ctx["embed_fn"])
    if group == "safety" and field in type(rec.safety).model_fields:
        return _safety(rec, key, fact, value, ctx["today"])
    if field == "aliases":
        return _alias(rec, key, value, fact.action)
    target = getattr(rec, group) if group in ("fit", "logistics", "occasions") else rec
    return _structured(rec, target, key, fact, value, ctx["today"])


def _alias(rec: Recipient, key: str, value: str, action: str) -> Change:
    alias = value.lower()
    if action == "remove":
        if alias in rec.aliases:
            rec.aliases.remove(alias)
            return Change(recipient=key, field="aliases", action="removed", old=alias)
        return Change(recipient=key, field="aliases", action="duplicate", new=alias, reason="not stored")
    if alias in [a.lower() for a in rec.aliases]:
        return Change(recipient=key, field="aliases", action="duplicate", new=alias)
    rec.aliases.append(alias)
    return Change(recipient=key, field="aliases", action="new", new=alias)


def _safety(rec: Recipient, key: str, fact: ExtractedFact, value: str, today: date) -> Change:
    field = fact.field
    current = getattr(rec.safety, field)
    if isinstance(current, bool):  # pollen_or_fragrance_sensitive
        new = fact.action != "remove"
        if current == new:
            return Change(recipient=key, field=field, action="duplicate", new=str(new))
        setattr(rec.safety, field, new)
        return Change(recipient=key, field=field, action="update" if not new else "new", old=str(current), new=str(new))
    canonical = normalise(value)
    existing = next((f for f in current if normalise(f.value) == canonical and f.member == fact.member), None)
    if fact.action == "remove":
        if existing is None:
            return Change(recipient=key, field=field, action="duplicate", old=canonical, reason="not stored")
        current.remove(existing)
        return Change(recipient=key, field=field, action="removed", old=existing.value,
                      reason="user said it no longer applies")
    severity = fact.severity or ("unknown" if field in ("allergies", "household_allergies") else None)
    if existing is not None:
        existing.last_confirmed = today
        if severity and SEVERITY_RANK.get(severity, -1) > SEVERITY_RANK.get(existing.severity or "mild", -1):
            old = existing.severity
            existing.severity = severity
            return Change(recipient=key, field=field, action="update", old=f"{canonical} ({old})",
                          new=f"{canonical} ({severity})")
        return Change(recipient=key, field=field, action="duplicate", new=canonical)
    try:
        current.append(_fact(canonical, today, severity=severity, member=fact.member))
        type(rec.safety).model_validate(rec.safety.model_dump())
    except (ValidationError, ValueError) as err:
        current.pop()
        return Change(recipient=key, field=field, action="rejected", new=canonical, reason=str(err).splitlines()[0])
    return Change(recipient=key, field=field, action="new", new=canonical)


def _taste(rec: Recipient, key: str, fact: ExtractedFact, value: str, today: date, embed_fn: EmbedFn) -> Change:
    m = get_profile_mapping()
    field = fact.field
    threshold = get_settings().distill.distill_dup_threshold
    if len(value.split()) == 1 and value.lower() in {w.lower() for w in get_tag_rules().ambiguous_words}:
        return Change(recipient=key, field=field, action="rejected", new=value, reason="ambiguous single word")
    current: list[Fact] = getattr(rec.taste, field)

    def same(stored: list[Fact]) -> int | None:
        for i, f in enumerate(stored):
            if normalise(f.value) == normalise(value):
                return i
        scores = _cos(embed_fn, value, [f.value for f in stored])
        if len(scores) and float(scores.max()) >= threshold:
            return int(scores.argmax())
        return None

    if fact.action == "remove":
        idx = same(current)
        if idx is None:
            return Change(recipient=key, field=field, action="duplicate", old=value, reason="not stored")
        old = current.pop(idx)
        return Change(recipient=key, field=field, action="removed", old=old.value)

    topic = fact.topic if fact.topic in m.topics else _direct_topic(value)
    opposite = next((b if a == field else a for a, b in m.opposite_pairs if field in (a, b)), None)
    if opposite and opposite in type(rec.taste).model_fields:
        opp: list[Fact] = getattr(rec.taste, opposite)
        idx = same(opp)
        if idx is not None:
            old = opp.pop(idx)
            current.append(_fact(value, today, topic=topic))
            return Change(recipient=key, field=field, action="update", old=f"{opposite}: {old.value}",
                          new=f"{field}: {value}")
    idx = same(current)
    if idx is not None:
        current[idx].last_confirmed = today
        return Change(recipient=key, field=field, action="duplicate", new=value)
    current.append(_fact(value, today, topic=topic))
    return Change(recipient=key, field=field, action="new", new=value)


def _past_gift(rec: Recipient, key: str, fact: ExtractedFact, value: str, shown: list[ShownProduct],
               catalog_ids: set[str], today: date) -> Change:
    product = next((p for p in shown if p.id == fact.product_id), None)
    if product is None or fact.product_id not in catalog_ids:
        return Change(recipient=key, field="past_gifts", action="rejected", new=fact.product_id,
                      reason="product not shown this turn or not in the catalog")
    outcome = value.lower() if value.lower() in ("loved", "ok", "disliked", "unknown") else "unknown"
    existing = next((g for g in rec.past_gifts if g.product_id == product.id), None)
    if existing is not None:
        if outcome != "unknown" and existing.outcome != outcome:
            old = existing.outcome
            existing.outcome = outcome
            return Change(recipient=key, field="past_gifts", action="update", old=f"{product.name}: {old}",
                          new=f"{product.name}: {outcome}")
        return Change(recipient=key, field="past_gifts", action="duplicate", new=product.name)
    rec.past_gifts.append(PastGift(product_id=product.id, name=product.name, occasion=fact.key, date=today,
                                   outcome=outcome))
    return Change(recipient=key, field="past_gifts", action="new", new=product.name)


_BOOL = {"true": True, "yes": True, "1": True, "false": False, "no": False, "0": False}


def _structured(rec: Recipient, target: Any, key: str, fact: ExtractedFact, value: str, today: date) -> Change:
    field = fact.field
    current = getattr(target, field)
    try:
        if field == "budget_lkr":
            k = (fact.key or "default").lower()
            amount = float(re.sub(r"[^\d.]", "", value))
            old = current.get(k)
            if old is not None and old.max == amount:
                return Change(recipient=key, field=field, action="duplicate", new=f"{k}: {amount:g}")
            current[k] = Budget(min=old.min if old else None, max=amount)
            return Change(recipient=key, field=field, action="update" if old else "new",
                          old=f"{k}: {old.max:g}" if old and old.max is not None else None, new=f"{k}: {amount:g}")
        if field == "sizes":
            k = (fact.key or "clothing").lower()
            return _single_fact(current, k, key, field, value, today, holder_is_dict=True)
        if field == "important_dates":
            occ = (fact.key or "birthday").lower()
            new = ImportantDate(occasion=occ, date=value)
            old = next((d for d in current if d.occasion == occ), None)
            if old is not None and old.date == new.date:
                return Change(recipient=key, field=field, action="duplicate", new=f"{occ} {value}")
            if old is not None:
                current.remove(old)
            current.append(new)
            return Change(recipient=key, field=field, action="update" if old else "new",
                          old=f"{occ} {old.date}" if old else None, new=f"{occ} {value}")
        if isinstance(current, list):  # list of Facts (fit) or plain strings (celebrates)
            canonical = normalise(value)
            if field == "avoid_families" and canonical not in get_taxonomy().families:
                return Change(recipient=key, field=field, action="rejected", new=value, reason="unknown family")
            values = [normalise(x.value if isinstance(x, Fact) else x) for x in current]
            if fact.action == "remove":
                if canonical in values:
                    current.pop(values.index(canonical))
                    return Change(recipient=key, field=field, action="removed", old=canonical)
                return Change(recipient=key, field=field, action="duplicate", old=canonical, reason="not stored")
            m = get_profile_mapping()
            opposite = next((b if a == field else a for a, b in m.opposite_pairs if field in (a, b)), None)
            if opposite and hasattr(target, opposite):
                opp = getattr(target, opposite)
                opp_values = [normalise(x.value) for x in opp]
                if canonical in opp_values:
                    old = opp.pop(opp_values.index(canonical))
                    current.append(_fact(canonical, today))
                    return Change(recipient=key, field=field, action="update", old=f"{opposite}: {old.value}",
                                  new=f"{field}: {canonical}")
            if canonical in values:
                item = current[values.index(canonical)]
                if isinstance(item, Fact):
                    item.last_confirmed = today
                return Change(recipient=key, field=field, action="duplicate", new=canonical)
            current.append(canonical if field == "celebrates" else _fact(canonical, today))
            return Change(recipient=key, field=field, action="new", new=canonical)
        if isinstance(current, Fact) or field in ("district", "area"):
            return _single_fact(target, field, key, field, value, today, holder_is_dict=False)
        # plain single values (language, household_size, gender, formality, birth_year, delivery_place…)
        parsed: Any = _BOOL.get(value.lower(), value) if isinstance(current, bool) or field == "surprise" else value
        if field in ("household_size", "birth_year"):
            parsed = int(re.sub(r"\D", "", value))
        if isinstance(parsed, str) and field not in ("name", "preferred_time"):
            parsed = parsed.lower()
        if current == parsed:
            return Change(recipient=key, field=field, action="duplicate", new=str(parsed))
        setattr(target, field, parsed)
        type(target).model_validate(target.model_dump())
        return Change(recipient=key, field=field, action="update" if current not in (None, "") else "new",
                      old=None if current is None else str(current), new=str(parsed))
    except (ValidationError, ValueError) as err:
        if not isinstance(current, (list, dict)):
            setattr(target, field, current)
        return Change(recipient=key, field=field, action="rejected", new=value, reason=str(err).splitlines()[0])


def _single_fact(holder: Any, slot: str, key: str, field: str, value: str, today: date, *,
                 holder_is_dict: bool) -> Change:
    old = holder.get(slot) if holder_is_dict else getattr(holder, slot)
    if old is not None and normalise(old.value) == normalise(value):
        old.last_confirmed = today
        return Change(recipient=key, field=field, action="duplicate", new=value)
    new = _fact(value, today)
    if holder_is_dict:
        holder[slot] = new
    else:
        setattr(holder, slot, new)
    return Change(recipient=key, field=field, action="update" if old is not None else "new",
                  old=old.value if old is not None else None, new=value)


def _apply_sender(profile: UserProfile, field: str, value: str) -> Change:
    if field not in get_profile_mapping().sender_fields:
        return Change(recipient="user", field=field, action="rejected", new=value, reason="unknown sender field")
    old = getattr(profile.user, field)
    parsed: Any = value
    if field == "default_budget_lkr":
        parsed = float(re.sub(r"[^\d.]", "", value) or "nan")
    elif field == "gift_wrap":
        parsed = _BOOL.get(value.lower(), True)
    try:
        setattr(profile.user, field, parsed)
        type(profile.user).model_validate(profile.user.model_dump())
    except (ValidationError, ValueError) as err:
        setattr(profile.user, field, old)
        return Change(recipient="user", field=field, action="rejected", new=value, reason=str(err).splitlines()[0])
    if old == parsed:
        return Change(recipient="user", field=field, action="duplicate", new=str(parsed))
    return Change(recipient="user", field=field, action="update" if old is not None else "new",
                  old=None if old is None else str(old), new=str(parsed))


# ---------- the Distill step ----------

def _catalog_ids() -> set[str]:
    path = PROJECT_ROOT / "data" / "catalog.json"
    try:
        return {p["id"] for p in json.loads(path.read_text(encoding="utf-8"))}
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as err:
        logger.warning("catalog ids unavailable ({}); past gifts will be rejected", err)
        return set()


class Distiller:
    def __init__(self, store: ProfileStore, cache: FactEmbeddingCache, *, embed_fn: EmbedFn = embed,
                 chat_json_fn: Callable[..., DistillOutput] = chat_json,
                 today_fn: Callable[[], date] = date.today, catalog_ids: set[str] | None = None) -> None:
        self.store = store
        self.cache = cache
        self.embed_fn = embed_fn
        self.chat_json_fn = chat_json_fn
        self.today_fn = today_fn
        self._catalog_ids = catalog_ids

    @property
    def catalog_ids(self) -> set[str]:
        if self._catalog_ids is None:
            self._catalog_ids = _catalog_ids()
        return self._catalog_ids

    @tracing.observe(name="distill")
    def run(self, user_id: str, message: str, answer: str, shown: list[ShownProduct],
            intents: list[str] | None, matched_recipients: list[str]) -> list[Change]:
        ok, reason = should_distill(message, intents, matched_recipients)
        if not ok:
            logger.info("distill skipped: {}", reason)
            return []
        try:
            facts = extract_facts(message, answer, self.store.get(user_id), shown, chat_json_fn=self.chat_json_fn)
        except LLMError as err:
            logger.warning("distill extraction failed: {}", err)
            return []
        if not facts:
            return []
        changes: list[Change] = []
        today = self.today_fn()

        def apply_all(profile: UserProfile) -> None:
            changes.clear()
            for f in facts:
                try:
                    changes.append(apply_fact(profile, f, message=message, shown=shown, today=today,
                                              embed_fn=self.embed_fn, catalog_ids=self.catalog_ids))
                except Exception as err:  # noqa: BLE001 - one bad fact must never drop the others
                    logger.exception("distill could not apply {}.{}", f.recipient, f.field)
                    changes.append(Change(recipient=f.recipient, field=f.field, action="rejected", new=f.value,
                                          reason=f"error: {type(err).__name__}"))

        try:
            self.store.update(user_id, apply_all)
        except ProfileUnreadable as err:
            logger.error("distill skipped: {}", err)
            return []
        self.cache.sync(self.store.load())
        for c in changes:
            logger.info("distill {} {}.{}: {} -> {} {}", c.action, c.recipient, c.field, c.old, c.new, c.reason)
        return changes
