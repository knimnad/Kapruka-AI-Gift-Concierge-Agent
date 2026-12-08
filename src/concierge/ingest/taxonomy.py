"""Map Kapruka's own categories and listing names into our taxonomy (CLAUDE.md §7 2a Step 1).

Kapruka's menus mix product types, vendors and occasions ("Cakes > Colombo Hilton" is a vendor, "Flowers >
Birthday Flowers" an occasion, "Anniversary Products > Jewellery" an occasion container). This module turns them
into a clean `family`, `product_type`, `occasions`, `vendor` and a few hints, and records where each came from.
All words and rules come from `config/taxonomy.yaml`.
"""
from __future__ import annotations

import re
from collections import Counter
from functools import lru_cache

from pydantic import BaseModel

from concierge.ingest.rules_config import CategoryRule, ContainerHint, TaxonomyConfig, get_taxonomy


class TaxonomyTags(BaseModel):
    family: str
    product_type: str | None = None
    occasions: list[str] = []
    vendor: str | None = None
    colours: list[str] = []
    flower_types: list[str] = []
    collections: list[str] = []
    gender: str | None = None
    age_group: str | None = None
    relations: list[str] = []
    source: dict[str, str] = {}


def category_prefixes(path: list[str]) -> list[str]:
    """Every level of the path as a full prefix string, so one keyword filter works at any level."""
    return [" > ".join(path[: i + 1]) for i in range(len(path))]


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


@lru_cache(maxsize=4096)
def _pattern(phrase: str) -> re.Pattern[str]:
    return re.compile(rf"(?<![\w']){re.escape(phrase.lower())}(?![\w'])")


def _has(text: str, phrase: str) -> bool:
    return _pattern(phrase).search(text) is not None


@lru_cache(maxsize=1024)
def _any_pattern(phrases: tuple[str, ...]) -> re.Pattern[str]:
    alts = "|".join(re.escape(p.lower()) for p in sorted(phrases, key=len, reverse=True))
    return re.compile(rf"(?<![\w'])(?:{alts})(?![\w'])")


def _has_any(text: str, phrases: list[str]) -> bool:
    return bool(phrases) and _any_pattern(tuple(phrases)).search(text) is not None


def _without_catch_all(listings: list[str], cap: int) -> list[str]:
    """Drop listings whose parent holds `cap` or more of this product's listings (a catch-all group)."""
    parents = Counter(m.rsplit(" > ", 1)[0] for m in listings if " > " in m)
    return [m for m in listings if " > " not in m or parents[m.rsplit(" > ", 1)[0]] < cap]


_RULE_CACHE: dict[int, tuple[TaxonomyConfig, list[tuple[str, CategoryRule]]]] = {}


def _rules_by_prefix(tax: TaxonomyConfig) -> list[tuple[str, CategoryRule]]:
    hit = _RULE_CACHE.get(id(tax))
    if hit is None or hit[0] is not tax:
        rules = sorted(((_norm(r.prefix), r) for r in tax.category_rules), key=lambda x: len(x[0]), reverse=True)
        hit = _RULE_CACHE[id(tax)] = (tax, rules)
    return hit[1]


def _match_rule(path: list[str], tax: TaxonomyConfig) -> CategoryRule | None:
    if not path:
        return None
    joined = _norm(" > ".join(path))
    for prefix, rule in _rules_by_prefix(tax):
        if joined == prefix or joined.startswith(prefix + " > "):
            return rule
    return None


def _split_container(path: list[str], tax: TaxonomyConfig) -> tuple[ContainerHint | None, list[str]]:
    if path and path[0] in tax.containers:
        return tax.containers[path[0]], path[1:]
    return None, path


def _family_from_name(name: str, tax: TaxonomyConfig) -> str | None:
    text = _norm(name)
    best: tuple[int, str] | None = None
    for fam, d in tax.families.items():
        for kw in d.keywords:
            if _has(text, kw) and (best is None or len(kw) > best[0]):
                best = (len(kw), fam)
    return best[1] if best else None


def _product_type(name: str, path: list[str], family: str, tax: TaxonomyConfig) -> str | None:
    """The longest type keyword in the name (then the path), among the types the family allows."""
    fam = tax.families.get(family)
    allowed = set(fam.product_types) if fam and fam.product_types else None
    for text in (_norm(name), _norm(" ".join(path))):
        best: tuple[int, str] | None = None
        for ptype, words in tax.product_types.items():
            if allowed is not None and ptype not in allowed:
                continue
            for w in words:
                if _has(text, w) and (best is None or len(w) > best[0]):
                    best = (len(w), ptype)
        if best:
            return best[1]
    return None


def map_product(product: dict, tax: TaxonomyConfig | None = None) -> TaxonomyTags:
    tax = tax or get_taxonomy()
    path = [p for p in (product.get("category_path") or []) if p]
    listings = [m for m in (product.get("listing_memberships") or []) if m]
    name = product.get("name") or ""
    source: dict[str, str] = {}

    hint, rest = _split_container(path, tax)
    rule = _match_rule(rest, tax)
    family = rule.family if rule else None
    if family:
        source["family"] = "breadcrumb"
    if family is None:
        for listing in listings:
            _, lrest = _split_container(listing.split(" > "), tax)
            lrule = _match_rule(lrest, tax)
            if lrule:
                rule, family, source["family"] = lrule, lrule.family, "listing"
                break
    if family is None:
        family = _family_from_name(name, tax)
        if family:
            source["family"] = "name"
    if family is None:
        family, source["family"] = "other", "default"

    tags = TaxonomyTags(family=family)

    # product type: the rule's own type is the most reliable, then the name, then the path
    tags.product_type = (rule.product_type if rule and rule.product_type else None) or _product_type(name, rest, family, tax)
    if tags.product_type:
        source["product_type"] = "breadcrumb" if rule and rule.product_type else "name"

    # vendor: the longest known vendor name inside a path element
    best_vendor: tuple[int, str] | None = None
    for element in path:
        el = _norm(element)
        for v in tax.vendors:
            if _has(el, v) and (best_vendor is None or len(v) > best_vendor[0]):
                best_vendor = (len(v), v)
    tags.vendor = best_vendor[1] if best_vendor else (rule.vendor if rule else None)
    if tags.vendor:
        source["vendor"] = "breadcrumb"

    # hints from the container and the rule
    genders: set[str] = set()
    ages: set[str] = set()
    for h in (hint, rule):
        if h is None:
            continue
        if h.occasion:
            tags.occasions.append(h.occasion)
            source.setdefault("occasions", "breadcrumb")
        if h.gender:
            genders.add(h.gender)
        if h.age_group:
            ages.add(h.age_group)
        if h.collection:
            tags.collections.append(h.collection)
    if hint is not None:
        if hint.colour:
            tags.colours.append(hint.colour)
        if hint.flower_type:
            tags.flower_types.append(hint.flower_type)
        if hint.relation:
            tags.relations.append(hint.relation)
    if genders or ages:
        source.setdefault("gender", "breadcrumb")

    # listing words (listing names first, then the path itself, then the product name for occasions)
    words = tax.listing_words
    word_listings = _without_catch_all(listings, tax.listing_catch_all_size)
    texts = [("listing", _norm(m)) for m in word_listings] + [("breadcrumb", _norm(" > ".join(path)))]
    slots = {"occasion": tags.occasions, "colour": tags.colours, "flower_type": tags.flower_types,
             "collection": tags.collections}
    target_source = {"occasion": "occasions", "colour": "colours", "flower_type": "flower_types",
                     "collection": "collections"}
    for src, text in texts:
        for kind, table in words.items():
            for value, phrases in table.items():
                if _has_any(text, phrases):
                    if kind == "gender":
                        genders.add(value)
                        source.setdefault("gender", src)
                    elif kind == "age_group":
                        ages.add(value)
                    elif value not in slots[kind]:
                        slots[kind].append(value)
                        source.setdefault(target_source[kind], src)
    for value, phrases in words.get("occasion", {}).items():
        if value not in tags.occasions and _has_any(_norm(name), phrases):
            tags.occasions.append(value)
            source.setdefault("occasions", "name")

    tags.gender = next(iter(genders)) if len(genders) == 1 else None
    tags.age_group = "kids" if "kids" in ages else (next(iter(ages)) if ages else None)
    tags.occasions = list(dict.fromkeys(tags.occasions))
    tags.collections = list(dict.fromkeys(tags.collections))
    tags.source = source
    return tags


def unmapped_paths(products: list[dict]) -> Counter:
    """Category paths (first two levels) of products that fell through to the `other` family."""
    out: Counter = Counter()
    tax = get_taxonomy()
    for p in products:
        if map_product(p, tax).family == "other":
            out[" > ".join((p.get("category_path") or ["(none)"])[:2])] += 1
    return out
