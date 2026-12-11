"""Code safety check inside Reflect (CLAUDE.md Phase 4, design 2026-12-09-phase4 §4.3). No LLM.

Compares every product the draft recommends with this turn's constraints and the recipients' profiles. It is the
safety floor of Reflect: whatever the LLM critic says, a product failing a blocking rule here never reaches the user.
"""
from __future__ import annotations

import json
import re

from concierge import tracing
from concierge.agents.constraints import resolve_recipients
from concierge.agents.types import AgentState, Draft, Violation
from concierge.config import get_settings
from concierge.ingest.rules_config import get_tag_rules, normalise
from concierge.llm.prompts import UNVERIFIED_INGREDIENTS_WARNING
from concierge.memory.long_term import CatalogHit, _names, split_allergens
from concierge.memory.recall import RecallResult
from concierge.memory.semantic import Recipient
from concierge.state import TurnConstraints

MIN_NAME_CHARS = 6  # a product counts as "named in the text" only for names at least this long


def text_allergen_reason(p: dict, c: TurnConstraints) -> str | None:
    """Allergies the tags do not cover ("strawberry") are checked in the product text, as search_catalog does."""
    al = split_allergens(c)
    if hit := [w for w in al.other if _names(p, [w])]:
        return f"mentions {', '.join(hit)}"
    if p.get("contains_food") and (hit := [w for w in al.other_household if _names(p, [w])]):
        return f"mentions {', '.join(hit)}, and someone at home is allergic"
    return None


def safety_reason(p: dict, c: TurnConstraints) -> tuple[str, str] | None:
    """(violation type, why) when a product breaks this turn's safety rules, in plain words; None if it does not."""
    if reason := text_allergen_reason(p, c):
        return "allergy", reason
    al = split_allergens(c)
    allergens, may = set(p.get("allergens") or []), set(p.get("may_contain_allergens") or [])
    if hit := sorted(allergens & set(al.named)):
        return "allergy", f"contains {', '.join(hit)}"
    if hit := sorted(may & set(al.strict)):
        return "allergy", f"may contain traces of {', '.join(hit)}"
    if p.get("contains_food") and (hit := sorted((allergens | may) & set(al.household))):
        return "allergy", f"contains {', '.join(hit)}, and someone at home is allergic"
    if hit := sorted(set(p.get("ingredient_flags") or []) & set(c.exclude_ingredients)):
        return "dietary", f"contains {', '.join(hit)}"
    if hit := sorted(set(p.get("toxic_to_pets") or []) & set(c.exclude_toxic_to_pets)):
        return "pet", f"is toxic to a {', '.join(hit)}"
    if p.get("age_restricted") and not c.allow_age_restricted:
        return "age", "is age-restricted"
    if p.get("family") in c.exclude_families:
        return "family", f"is in an avoided category ({p.get('family')})"
    if c.exclude_fragrant and p.get("fragrant"):
        return "pollen", "is fragrant (pollen or fragrance sensitivity)"
    if hit := sorted(set(p.get("flower_types") or []) & set(c.exclude_flower_types)):
        return "pollen", f"has {', '.join(hit)}"
    if p.get("contains_food") and (missing := [d for d in c.dietary if d not in (p.get("dietary") or [])]):
        return "dietary", f"is not tagged {', '.join(missing)}"
    return None


def needs_warning(hit: CatalogHit, state: AgentState) -> bool:
    """The fixed unverified-ingredients line is required: unknown ingredients and someone has an allergy."""
    if hit.ingredients_verified:
        return False
    c = state.constraints
    if c.exclude_allergens or c.exclude_allergens_strict:
        return True
    return bool(c.household_exclude_allergens and hit.payload.get("contains_food"))


def _hits(state: AgentState) -> dict[str, CatalogHit]:
    return {h.id: h for h in (state.catalog.hits if state.catalog else [])}


def _flat(text: str) -> str:
    return " ".join(text.lower().split())


# cut a long name before " - Brand", "(100g)", "|", "/", " Recommended only ..." or " 4 Pieces"
_CORE_CUT = re.compile(r"\s(?:-\s|\(|\||/|recommended\b|\d)")
PREFIX_WORDS = 3  # a name start this long counts when no other product of this turn shares it


def _core_name(name: str) -> str:
    """The part of a long catalog name an answer is likely to use: cut before a " - ", "(", "|", "/", a size or
    weight number, or "Recommended ..." ("Hilton Heather Sand 4 Pieces (100g)" -> "hilton heather sand")."""
    m = _CORE_CUT.search(name)
    return name[:m.start()].strip() if m else name


def in_text(phrase: str, text: str) -> bool:
    return bool(re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", text))


def _name_keys(names: dict[str, str]) -> dict[str, list[str]]:
    """Per product: the full name, its core name, and its first words when no other product starts the same way."""
    def prefix(n: str) -> str:
        words = _core_name(n).split()
        return " ".join(words[:PREFIX_WORDS]) if len(words) > PREFIX_WORDS else ""
    starts = [prefix(n) for n in names.values()]
    joined = "\n".join(names.values())
    out: dict[str, list[str]] = {}
    for pid, name in names.items():
        keys = [name, _core_name(name)]
        if (pre := prefix(name)) and starts.count(pre) == 1:
            keys.append(pre)
        # the full name counts alone; a shortened key needs two words, so "cake" never matches, and must not sit
        # inside another product's name ("cadbury dairy milk" for a pack is also the start of the bar)
        out[pid] = [k for k in dict.fromkeys(keys)
                    if len(k) >= MIN_NAME_CHARS and (k == name or (len(k.split()) >= 2
                                                                    and not _elsewhere(k, pid, names, joined)))]
    return out


def _elsewhere(key: str, pid: str, names: dict[str, str], joined: str) -> bool:
    """Is `key` a whole phrase inside another product's name? A plain substring count first: fast on a catalog."""
    if joined.count(key) <= names[pid].count(key):
        return False
    return any(key in n and in_text(key, n) for p, n in names.items() if p != pid)


def recommended_ids(state: AgentState, draft: Draft) -> list[str]:
    """The draft's product ids, then any of this turn's products the answer text names: by its full name, its core
    name, or a name start no other product shares (an LLM shortens long catalog names)."""
    hits = _hits(state)
    out = [pid for pid in dict.fromkeys(draft.product_ids) if pid in hits]
    text = _flat(draft.answer)
    names = {pid: _flat(str(h.payload.get("name") or "")) for pid, h in hits.items()}
    for pid, keys in _name_keys(names).items():
        if pid not in out and any(in_text(k, text) for k in keys):
            out.append(pid)
    return out


def _recipients(state: AgentState) -> list[tuple[str, Recipient]]:
    if state.profile is None or state.route is None:
        return []
    keys = resolve_recipients(state.route, state.recall or RecallResult(), state.profile, state.message)
    return [(k, state.profile.recipients[k]) for k in keys]


def budget_limit(state: AgentState) -> float | None:
    """This turn's budget; the CRAG-relaxed budget (+`crag.budget_relax_pct`) when catalog CRAG relaxed it."""
    budget = state.constraints.budget_max_lkr
    if budget is None:
        return None
    if state.catalog and "budget" in state.catalog.relaxations:
        return budget * (1 + get_settings().crag.budget_relax_pct / 100)
    return budget


def _youngest_age(state: AgentState, recipients: list[tuple[str, Recipient]]) -> int | None:
    ages = [state.now.year - r.birth_year for _, r in recipients if r.birth_year]
    return min(ages) if ages else None


def _product_violations(state: AgentState, hit: CatalogHit, answer: str,
                        recipients: list[tuple[str, Recipient]]) -> list[Violation]:
    p, c, pid = hit.payload, state.constraints, hit.id
    name = p.get("name") or pid
    out: list[Violation] = []

    def add(kind: str, detail: str, blocking: bool = True) -> None:
        out.append(Violation(product_id=pid, type=kind, detail=f"{name} {detail}", source="safety_check",
                             blocking=blocking))

    if reason := safety_reason(p, c):
        add(*reason)
    age = _youngest_age(state, recipients)
    low = (p.get("age_range") or {}).get("min")
    if age is not None and isinstance(low, (int, float)) and low > age:
        add("age", f"is for ages {low:g}+, but the recipient is {age}")
    price, limit = p.get("price_lkr"), budget_limit(state)
    if limit is not None and isinstance(price, (int, float)) and price > limit + 0.005:
        add("budget", f"costs LKR {price:,.0f}, above the budget of LKR {limit:,.0f}")
    if c.in_stock_only and p.get("availability") == "out_of_stock":
        add("stock", "is out of stock")
    per = state.logistics.per_product if state.logistics else {}
    if pid in per and not per[pid].feasible:
        # a product the user asked about by reference ("can the first one reach Galle?"): "no, the earliest date
        # is ..." is the answer, not a bad recommendation (eval S36). The critic still fails a false promise.
        asked_about = bool(state.catalog and state.catalog.from_chat)
        add("delivery", f"cannot arrive in time: {per[pid].reason}", blocking=not asked_about)
    url = p.get("url") or ""
    if needs_warning(hit, state) and UNVERIFIED_INGREDIENTS_WARNING.format(url=url) not in answer:
        add("warning", "has no ingredient list, and the answer lacks the 'can't guarantee the ingredients' line")
    rules = get_tag_rules()
    present = set(p.get("allergens") or []) | set(p.get("may_contain_allergens") or [])
    for key, rec in recipients:
        for f in rec.safety.intolerances:
            if normalise(f.value, rules) in present:
                add("intolerance", f"contains {normalise(f.value, rules)}; your {rec.relation or key} has a "
                                   f"{f.value} intolerance", blocking=False)
    return out


def enabled() -> bool:
    """`reflection.safety_check_enabled` in settings.yaml: the one switch Reflect and this check both read."""
    return get_settings().reflection.safety_check_enabled


@tracing.observe(name="safety_check")
def check_draft(state: AgentState, draft: Draft) -> list[Violation]:
    """Every rule of design §4.3 for every recommended product. [] when switched off in settings.yaml."""
    if not enabled():
        return []
    hits = _hits(state)
    out: list[Violation] = _price_violations(state, draft.answer)
    ids = recommended_ids(state, draft)
    if not ids:
        return out
    recipients = _recipients(state)
    for pid in ids:
        out.extend(_product_violations(state, hits[pid], draft.answer, recipients))
    return out


_PRICE_IN_TEXT = re.compile(r"(?:\blkr|\brs\.?)\s*(\d[\d,]*(?:\.\d+)?)", re.I)
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


def _numbers(text: str) -> set[float]:
    out = set()
    for m in _NUMBER.findall(text):
        try:
            out.add(round(float(m.replace(",", "")), 2))
        except ValueError:
            pass
    return out


def _known_amounts(state: AgentState) -> set[float]:
    """Every amount the answer may quote: this turn's product prices, the budget (and its CRAG relaxation), and
    numbers in the product names ("Gift Voucher - Rs. 5000"), the message, the recalled memory and the FAQ / web
    text."""
    known: set[float] = set()
    for h in (state.catalog.hits if state.catalog else []):
        for key in ("price_lkr", "original_price"):
            v = h.payload.get(key)
            if isinstance(v, (int, float)):
                known.add(round(float(v), 2))
    budget = state.constraints.budget_max_lkr
    if budget is not None:
        known |= {round(budget, 2), round(budget * (1 + get_settings().crag.budget_relax_pct / 100), 2)}
    texts = [state.message] + [str(h.payload.get("name") or "") for h in (state.catalog.hits if state.catalog else [])]
    if state.recall:
        texts.append(json.dumps(state.recall.recalled_structured, default=str))
        texts += [f.value for f in state.recall.recalled_soft]
    if state.faq:
        texts += [state.faq.cached_answer or ""] + [c.text for c in state.faq.chunks] + [w.content for w in state.faq.web]
    for t in texts:
        known |= _numbers(t)
    return known


def _price_violations(state: AgentState, answer: str) -> list[Violation]:
    """CLAUDE.md §1.4: never invent a price. An LKR / Rs amount in the answer must be one of the known amounts."""
    known = _known_amounts(state)
    out = []
    for m in _PRICE_IN_TEXT.finditer(answer):
        amount = round(float(m.group(1).replace(",", "")), 2)
        if amount not in known:
            out.append(Violation(type="grounding", source="safety_check",
                                 detail=f"the answer says LKR {amount:,.0f}, which is not a price or amount from "
                                        "this turn's products, budget, message, memory or sources"))
    return out

