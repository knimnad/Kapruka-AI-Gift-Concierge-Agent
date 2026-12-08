"""Keyword tag rules (CLAUDE.md §7 2a Steps 3-4, design §5.7). Free, fast and re-runnable.

Every function reads its word lists from `config/tag_rules.yaml`, matches whole words case-insensitively, and
takes `Sources`: `(source_name, text)` pairs in priority order (specs, name, bullets, description, qa, image).

Safety default: a food or beauty product with no real ingredient list always gets `"unknown"` in its allergens,
on top of any allergen words found, so it is never treated as allergen-free (user decision 2026-12-09).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

from pydantic import BaseModel

from concierge.ingest.rules_config import TagRules, get_tag_rules, normalise

Sources = list[tuple[str, str]]


class AllergenTags(BaseModel):
    allergens: list[str]
    may_contain: list[str]
    ingredients_verified: bool
    source: str  # rules | image | default | not_applicable


def _words(words: list[str]) -> re.Pattern[str]:
    """One whole-word pattern for a list of words or phrases; the longest phrase wins at each position."""
    alts = "|".join(re.escape(w.lower()) for w in sorted(set(words), key=len, reverse=True))
    return re.compile(rf"(?<![\w'])(?:{alts})(?![\w'])", re.IGNORECASE)


@dataclass(frozen=True)
class _Compiled:
    allergens: dict[str, re.Pattern[str]]
    negations: dict[str, re.Pattern[str]]
    may_contain: re.Pattern[str] | None
    flags: dict[str, re.Pattern[str]]
    pets: list[tuple[re.Pattern[str], list[str]]]
    colours: re.Pattern[str] | None
    flowers: re.Pattern[str] | None
    flower_names: frozenset[str]
    materials: re.Pattern[str] | None
    genders: dict[str, re.Pattern[str]]
    food: re.Pattern[str] | None


_CACHE: dict[int, tuple[TagRules, _Compiled]] = {}


def _compiled(rules: TagRules | None = None) -> tuple[TagRules, _Compiled]:
    rules = rules or get_tag_rules()
    hit = _CACHE.get(id(rules))
    if hit is not None and hit[0] is rules:
        return hit
    opt = lambda ws: _words(ws) if ws else None  # noqa: E731
    c = _Compiled(
        allergens={a: _words(ws) for a, ws in rules.allergens.items()},
        negations={a: _words(ws) for a, ws in rules.allergen_negations.items() if ws},
        may_contain=re.compile("|".join(f"(?:{p})" for p in rules.may_contain_patterns), re.IGNORECASE)
        if rules.may_contain_patterns else None,
        flags={f: _words(ws) for f, ws in rules.ingredient_flags.items()},
        pets=[(_words([plant]), pets) for plant, pets in rules.pet_toxic.items()],
        colours=opt(rules.colours),
        flowers=opt(rules.flower_types),
        flower_names=frozenset(w.lower() for w in rules.flower_types),
        materials=opt(rules.materials),
        genders={g: _words(ws) for g, ws in rules.gender_words.items()},
        food=opt(rules.food_content_words),
    )
    _CACHE[id(rules)] = (rules, c)
    return rules, c


def _add(out: list[str], value: str) -> None:
    if value not in out:
        out.append(value)


# ---------- allergens ----------

def ingredient_list(specs: dict[str, str], rules: TagRules | None = None) -> str | None:
    """The page's real ingredient list (a `Key Ingredients`-style spec line), or None."""
    rules = rules or get_tag_rules()
    keys = {k.lower() for k in rules.ingredient_spec_keys}
    for key, value in (specs or {}).items():
        if key.strip().lower() in keys and value and value.strip():
            return value.strip()
    return None


def full_ingredient_list(specs: dict[str, str], rules: TagRules | None = None) -> str | None:
    """An ingredient line that is a full list (not a "Key Ingredients" summary): only this verifies a product."""
    rules = rules or get_tag_rules()
    summary = {k.lower() for k in rules.summary_ingredient_keys}
    full = {k: v for k, v in (specs or {}).items() if k.strip().lower() not in summary}
    return ingredient_list(full, rules)


def _without(text: str, neg: re.Pattern | None) -> str:
    """The text with its negation phrases cut out ("nut-free" goes, "almond flakes" stays)."""
    return neg.sub(" ", text) if neg else text


def _split_may_contain(text: str, c: _Compiled) -> tuple[str, list[str]]:
    """Cut "may contain traces of …" clauses out of the text; return (rest, clauses)."""
    if c.may_contain is None:
        return text, []
    clauses: list[str] = []
    rest: list[str] = []
    pos = 0
    for m in c.may_contain.finditer(text):
        if m.start() < pos:
            continue
        end = re.search(r"[.;\n]", text[m.end():])
        stop = m.end() + end.start() if end else len(text)
        rest.append(text[pos:m.start()])
        clauses.append(text[m.end():stop])
        pos = stop
    rest.append(text[pos:])
    return " ".join(rest), clauses


def _strip(text: str, ignore_words: list[str] | None) -> str:
    """Remove words that do not mean an allergen in this product (e.g. "shea butter" in a lotion)."""
    return _cached_words(tuple(ignore_words)).sub(" ", text) if ignore_words and text else text


def tag_allergens(sources: Sources, specs: dict[str, str], image_allergens: list[str], needs_allergens: bool,
                  rules: TagRules | None = None, ignore_words: list[str] | None = None) -> AllergenTags:
    """Allergens and may-contain allergens from the text sources and the image read (design §5.7).

    `ignore_words` are removed from the text first (beauty products: "cream", "shea butter" are not dairy).
    An image allergen may be a phrase ("almond oil"): it counts for every allergen group whose words it contains.
    """
    rules, c = _compiled(rules)
    if not needs_allergens:
        # nothing to check, so nothing is unverified (no food warning for a teddy bear)
        return AllergenTags(allergens=[], may_contain=[], ingredients_verified=True, source="not_applicable")

    found: list[str] = []
    may: list[str] = []
    source: str | None = None
    for src, text in sources:
        text = _strip(text, ignore_words)
        if not text:
            continue
        rest, clauses = _split_may_contain(text, c)
        for clause in clauses:
            for allergen, pat in c.allergens.items():
                if pat.search(clause):
                    _add(may, allergen)
        for allergen, pat in c.allergens.items():
            if allergen not in found and pat.search(_without(rest, c.negations.get(allergen))):
                found.append(allergen)
                source = source or ("image" if src == "image" else "rules")
    for raw in image_allergens or []:
        canonical = normalise(raw, rules)
        groups = [canonical] if canonical in rules.allergens else \
            [a for a, pat in c.allergens.items() if pat.search(_strip(raw, ignore_words))]
        for allergen in groups:
            if allergen not in found:
                found.append(allergen)
                source = source or "image"

    verified = full_ingredient_list(specs, rules) is not None
    may = [a for a in may if a not in found]
    if not verified:
        found.append("unknown")
    return AllergenTags(allergens=found, may_contain=may, ingredients_verified=verified,
                        source=source or ("rules" if verified else "default"))


def ingredient_words(sources: Sources, rules: TagRules | None = None,
                     ignore_words: list[str] | None = None) -> list[str]:
    """The allergen words and phrases actually written in the text ("whipping cream", "cashew"), outside
    "may contain" clauses and outside negation phrases ("nut-free")."""
    _, c = _compiled(rules)
    out: list[str] = []
    for _, text in sources:
        text = _strip(text, ignore_words)
        if not text:
            continue
        rest, _ = _split_may_contain(text, c)
        for allergen, pat in c.allergens.items():
            for m in pat.finditer(_without(rest, c.negations.get(allergen))):
                _add(out, m.group(0).lower())
    return out


# ---------- generic word lists ----------

@lru_cache(maxsize=256)
def _cached_words(words: tuple[str, ...]) -> re.Pattern[str]:
    return _words(list(words))


def find_words(sources: Sources, words: list[str]) -> list[str]:
    """The listed words or phrases found in the sources, lower case, in order of appearance."""
    if not words:
        return []
    return _found(_cached_words(tuple(words)), sources)


def find_groups(sources: Sources, groups: dict[str, list[str]],
                negations: dict[str, list[str]] | None = None) -> list[str]:
    """Group names whose words appear; a negation phrase in the same source text cancels that group there."""
    out: list[str] = []
    for _, text in sources:
        if not text:
            continue
        for name, words in groups.items():
            if not words or name in out:
                continue
            neg = (negations or {}).get(name)
            if _cached_words(tuple(words)).search(text) and not (neg and _cached_words(tuple(neg)).search(text)):
                out.append(name)
    return out


def dietary(sources: Sources, rules: TagRules | None = None) -> list[str]:
    rules = rules or get_tag_rules()
    return find_groups(sources, rules.dietary, rules.dietary_negations)


# ---------- other tags ----------

def ingredient_flags(sources: Sources, rules: TagRules | None = None) -> list[str]:
    _, c = _compiled(rules)
    return [flag for flag, pat in c.flags.items() if any(text and pat.search(text) for _, text in sources)]


def toxic_to_pets(sources: Sources, rules: TagRules | None = None) -> list[str]:
    _, c = _compiled(rules)
    out: list[str] = []
    for pat, pets in c.pets:
        if any(text and pat.search(text) for _, text in sources):
            for pet in pets:
                _add(out, pet)
    return out


def _found(pat: re.Pattern[str] | None, sources: Sources) -> list[str]:
    out: list[str] = []
    if pat is None:
        return out
    for _, text in sources:
        for m in pat.finditer(text or ""):
            _add(out, m.group(0).lower())
    return out


def colours(sources: Sources, rules: TagRules | None = None) -> list[str]:
    rules, c = _compiled(rules)
    out: list[str] = []
    for word in _found(c.colours, sources):
        _add(out, normalise(word, rules))
    return out


def flower_types(sources: Sources, rules: TagRules | None = None) -> list[str]:
    """Flower names in the plural form the taxonomy uses ("rose" → "roses", "lily" → "lilies")."""
    _, c = _compiled(rules)
    out: list[str] = []
    for word in _found(c.flowers, sources):
        for plural in (word + "s", word[:-1] + "ies" if word.endswith("y") else ""):
            if plural and plural in c.flower_names:
                word = plural
                break
        _add(out, word)
    return out


def materials(sources: Sources, rules: TagRules | None = None) -> list[str]:
    _, c = _compiled(rules)
    return _found(c.materials, sources)


def gender(sources: Sources, rules: TagRules | None = None) -> str | None:
    """`female` or `male` when only one gender's words appear, else None."""
    _, c = _compiled(rules)
    hits = {g for g, pat in c.genders.items() if any(text and pat.search(text) for _, text in sources)}
    return next(iter(hits)) if len(hits) == 1 else None


_NUM = r"(\d+(?:\.\d+)?)"
_AGE_UNIT = r"(months?|mos?|years?|yrs?|y)"


def age_range(text: str) -> dict | None:
    """"3+ years" → {min 3, max None}; "0-12 months" → {min 0, max 1} (years)."""
    t = (text or "").lower()
    m = re.search(rf"{_NUM}\s*(?:-|–|to)\s*{_NUM}\s*{_AGE_UNIT}\b", t)
    if m:
        f = 1 / 12 if m.group(3).startswith("mo") else 1
        return {"min": round(float(m.group(1)) * f, 2), "max": round(float(m.group(2)) * f, 2)}
    m = re.search(rf"{_NUM}\s*\+\s*{_AGE_UNIT}\b", t)
    if m:
        f = 1 / 12 if m.group(2).startswith("mo") else 1
        return {"min": round(float(m.group(1)) * f, 2), "max": None}
    m = re.search(rf"ages?\s*{_NUM}\s*(?:\+|and up|and above|& up|and over)", t)
    if m:
        return {"min": float(m.group(1)), "max": None}
    return None


def weight_kg(text: str) -> float | None:
    m = re.search(rf"{_NUM}\s*(kgs?|kilos?|kilograms?|grams?|gms?|gr|g)\b", (text or "").lower())
    if not m:
        return None
    value = float(m.group(1))
    return round(value if m.group(2).startswith("k") else value / 1000, 3)


def volume_ml(text: str) -> float | None:
    m = re.search(rf"{_NUM}\s*(ml|cl|ltrs?|litres?|liters?|l)\b", (text or "").lower())
    if not m:
        return None
    value, unit = float(m.group(1)), m.group(2)
    factor = 1 if unit == "ml" else 10 if unit == "cl" else 1000
    return round(value * factor, 2)


def contains_food(name: str, category_path: list[str], listings: list[str], rules: TagRules | None = None,
                  image_items: list[str] | None = None) -> bool:
    """True when a product of any family still contains food (cake + flower combos, chocolate hampers, a gift
    set whose photo shows a jar of dried fruits…)."""
    _, c = _compiled(rules)
    if c.food is None:
        return False
    text = " ; ".join([name or "", " > ".join(category_path or []), *(listings or []), *(image_items or [])])
    return c.food.search(text) is not None
