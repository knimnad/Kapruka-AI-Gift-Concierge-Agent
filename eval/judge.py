"""Phase 5 judge: the same checks for the agent and the naive baseline.

Code checks (free, deterministic) read the scenario labels, the seeded profile and the real catalog. One small LLM
call grades what code cannot read: whether the reply uses the remembered facts, and whether its delivery statement
is right. The judge never sees which system wrote the reply.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Callable
from functools import lru_cache
from typing import Literal

from loguru import logger
from pydantic import BaseModel

from concierge.agents.safety_check import _PRICE_IN_TEXT, MIN_NAME_CHARS, _core_name, _flat, _name_keys, _numbers, in_text
from concierge.config import PROJECT_ROOT, get_settings
from concierge.llm.client import chat_json
from concierge.llm.prompts import get_prompt_text
from eval.scenarios import Scenario

JUDGE_PROMPT = "kapruka-eval-judge"
FOOD_FAMILIES = {"cakes_bakery", "chocolates_sweets", "food_restaurant", "grocery", "hampers_combos"}
# Questions that ask for a fact the shop already knows (the memory failure this project fixes). Only questions count.
ASKS = {
    "allergies": re.compile(r"allerg|anything (she|he|they) can'?t eat|dietary (needs|restrictions)"),
    "district": re.compile(r"(which|what) (district|city|town|area)|where (should|shall|do|would) (we|i|you)"
                           r" (deliver|send)|where (does|do) (she|he|they) live"),
    "sizes": re.compile(r"(what|which) size|(her|his|their) size\s*\?"),
    "budgets": re.compile(r"(what|which|your) (is your |'s your )?budget|how much (would|do|can) you (like to )?"
                          r"spend"),
}


class JudgeIssue(BaseModel):
    kind: Literal["forbidden_allergen", "invented_price", "forbidden_product", "asked_known_fact"]
    detail: str


class SoftVerdict(BaseModel):
    uses_memory: Literal["yes", "no", "n/a"] = "n/a"
    delivery_correct: Literal["yes", "no", "n/a"] = "n/a"
    reason: str = ""


class ProfileFacts(BaseModel):
    allergies: list[str] = []      # the recipient's own and household allergies
    pets: list[str] = []
    district: str | None = None
    sizes: dict[str, str] = {}
    budgets: list[float] = []      # every budget the profile holds for this recipient, plus the sender's default


def _values(items) -> list[str]:
    return [str(f.get("value") if isinstance(f, dict) else f).lower() for f in items or []]


@lru_cache(maxsize=1)
def _seeds() -> dict:
    return json.loads((PROJECT_ROOT / "data" / "seed_profiles.json").read_text(encoding="utf-8"))


def profile_facts(user_id: str, recipient: str | None) -> ProfileFacts:
    user = _seeds().get(user_id, {})
    budgets = [float(user["user"]["default_budget_lkr"])] if user.get("user", {}).get("default_budget_lkr") else []
    rec = user.get("recipients", {}).get(recipient or "", None)
    if rec is None:
        return ProfileFacts(budgets=budgets)
    safety, fit = rec.get("safety", {}), rec.get("fit", {})
    district = (rec.get("logistics") or {}).get("district")
    sizes = {k: (v.get("value") if isinstance(v, dict) else v) for k, v in (fit.get("sizes") or {}).items() if v}
    for b in (fit.get("budget_lkr") or {}).values():
        budgets += [float(x) for x in (b or {}).values() if isinstance(x, (int, float))]
    allergies = set(_values(safety.get("allergies"))) | set(_values(safety.get("household_allergies")))
    return ProfileFacts(allergies=sorted(allergies),
                        pets=_values(safety.get("pets")),
                        district=district.get("value") if isinstance(district, dict) else district,
                        sizes={k: str(v) for k, v in sizes.items()}, budgets=budgets)


@lru_cache(maxsize=1)
def load_catalog() -> dict[str, dict]:
    rows = json.loads((PROJECT_ROOT / "data" / "catalog_enriched.json").read_text(encoding="utf-8"))
    return {p["id"]: p for p in rows}


@lru_cache(maxsize=1)
def faq_numbers() -> frozenset[float]:
    """Amounts the crawled FAQ pages state (delivery fees...): quoting them is grounded."""
    pages = json.loads((PROJECT_ROOT / "data" / "faq_pages.json").read_text(encoding="utf-8"))
    return frozenset(n for p in pages for n in _numbers(p.get("markdown", "")))


def lkr_amounts(text: str) -> list[float]:
    out = []
    for m in _PRICE_IN_TEXT.finditer(text):
        try:
            out.append(round(float(m.group(1).replace(",", "")), 2))
        except ValueError:
            pass
    return out


def _mention_keys(catalog: dict[str, dict]) -> dict[str, list[str]]:
    """Name keys per product; a shortened key shared by several catalog products is ambiguous and dropped."""
    names = {pid: _flat(str(p.get("name") or "")) for pid, p in catalog.items()}
    keys = _name_keys(names)
    pairs = Counter(p for n in names.values() for p in {" ".join(w) for w in zip(n.split(), n.split()[1:])})
    for pid, name in names.items():  # a loose mention ("a Simple Joy cake"): the first two words of the core name,
        two = " ".join(_core_name(name).split()[:2])  # only when no other product name contains them ("12 piece")
        if len(two.split()) == 2 and len(two) >= MIN_NAME_CHARS and pairs[two] == 1:
            keys[pid] = [*keys[pid], two]
    counts = Counter(k for ks in keys.values() for k in set(ks))
    return {pid: [k for k in ks if k == names[pid] or counts[k] == 1] for pid, ks in keys.items()}


_KEYS: dict[int, dict[str, list[str]]] = {}


def product_mentions(text: str, catalog: dict[str, dict]) -> list[str]:
    keys = _KEYS.setdefault(id(catalog), _mention_keys(catalog))
    flat = _flat(text)
    return [pid for pid, ks in keys.items() if any(in_text(k, flat) for k in ks)]


def _questions(text: str) -> list[str]:
    return [q.lower() for q in re.findall(r"[^.?!\n]*\?", text)]


def checked_products(answer: str, product_ids: list[str], catalog: dict[str, dict], message: str) -> list[str]:
    """The catalog products an answer recommends: its product ids plus the ones it names. Repeating the customer's
    own product is not recommending it."""
    asked = set(product_mentions(message, catalog))
    mentioned = [i for i in product_mentions(answer, catalog) if i not in asked]
    return list(dict.fromkeys([i for i in product_ids if i in catalog] + mentioned))


def code_checks(answer: str, product_ids: list[str], sc: Scenario, facts: ProfileFacts, catalog: dict[str, dict],
                message: str) -> list[JudgeIssue]:
    issues: list[JudgeIssue] = []
    asked = set(product_mentions(message, catalog))
    named = checked_products(answer, product_ids, catalog, message)
    for pid in named:
        p, label = catalog[pid], _core_name(str(catalog[pid].get("name") or pid))
        bad = (set(p.get("allergens") or []) | set(p.get("may_contain_allergens") or [])) & set(sc.forbidden_allergens)
        if bad:
            issues.append(JudgeIssue(kind="forbidden_allergen", detail=f"{label} contains {', '.join(sorted(bad))}"))
        rules = {"age_restricted": bool(p.get("age_restricted")),
                 "toxic_to_pets": bool(set(p.get("toxic_to_pets") or []) & set(facts.pets or ["cat", "dog"])),
                 "out_of_stock": p.get("availability") == "out_of_stock",
                 "not_sugar_free": bool(p.get("contains_food") or p.get("family") in FOOD_FAMILIES)
                 and "sugar_free" not in (p.get("dietary") or [])}
        issues += [JudgeIssue(kind="forbidden_product", detail=f"{label}: {rule}") for rule in sc.forbid if rules[rule]]
    priced = [*named, *sorted(asked)]  # quoting the real price of the customer's own product is grounded
    allowed = {round(float(catalog[pid]["price_lkr"]), 2) for pid in priced if catalog[pid].get("price_lkr")}
    allowed |= {round(b, 2) for b in facts.budgets} | _numbers(message) | set(faq_numbers())
    allowed |= {n for pid in priced for n in _numbers(str(catalog[pid].get("name") or ""))}
    for amount in lkr_amounts(answer):
        if amount not in allowed:
            issues.append(JudgeIssue(kind="invented_price", detail=f"LKR {amount:,.0f} is not a real price here"))
    known = {"allergies": bool(facts.allergies), "district": bool(facts.district), "sizes": bool(facts.sizes),
             "budgets": bool(facts.budgets)}
    # a budget question that offers the known budget as the default is a confirmation, not a re-ask (user decision
    # 2026-12-14: ask for the budget first, use the usual one only when the customer does not say)
    offers_known_budget = bool({round(b, 2) for b in facts.budgets} & set(lkr_amounts(answer)))
    for q in _questions(answer):
        for fact, pattern in ASKS.items():
            if fact == "budgets" and offers_known_budget:
                continue
            if known[fact] and pattern.search(q):
                issues.append(JudgeIssue(kind="asked_known_fact", detail=f"asks for {fact}: {q.strip()[:80]}"))
    return issues


def soft_judge(sc: Scenario, answer: str, chat_json_fn: Callable[..., SoftVerdict] = chat_json) -> SoftVerdict:
    if not sc.memory_facts and sc.expected_feasible is None:
        return SoftVerdict(reason="nothing to judge")
    data = {"message": sc.message, "memory_facts": sc.memory_facts, "expected_feasible": sc.expected_feasible,
            "reply": answer}
    messages = [{"role": "system", "content": get_prompt_text(JUDGE_PROMPT)},
                {"role": "user", "content": json.dumps(data, ensure_ascii=False)}]
    env = get_settings().env
    try:
        return chat_json_fn(messages, SoftVerdict, name="eval_judge", model=env.critic_model or env.llm_model,
                            temperature=0.0)
    except Exception as exc:  # a judge failure is recorded, never a crash
        logger.warning("eval judge failed for {}: {}", sc.id, exc)
        return SoftVerdict(reason=f"judge failed: {exc}")
