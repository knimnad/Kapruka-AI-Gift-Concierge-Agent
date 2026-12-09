"""Catalog enrichment: `data/catalog.json` → `data/catalog_enriched.json` (CLAUDE.md §7 2a, design §5.7).

Pure functions, no network (unless the optional LLM fallback is switched on), re-runs in seconds.
Source order for every attribute: specs → breadcrumb → listings → name → bullets → description → Q&A → image.
List attributes collect values from every source (so conflicting text keeps both); single values take the first.

Safety attributes (allergens, may-contain, dietary, ingredient flags, pet toxicity, fragrance, age restriction)
are set on every product, so a Qdrant filter never lets an untagged item through.
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Literal

from loguru import logger
from pydantic import BaseModel

from concierge.config import PROJECT_ROOT, get_settings
from concierge.ingest import tag_rules as tr
from concierge.ingest.rules_config import TagRules, TaxonomyConfig, get_tag_rules, get_taxonomy, normalise
from concierge.ingest.taxonomy import category_prefixes, map_product
from concierge.llm.client import LLMError, chat_json
from concierge.llm.prompts import get_prompt_text

CATALOG_PATH = PROJECT_ROOT / "data" / "catalog.json"
ENRICHED_PATH = PROJECT_ROOT / "data" / "catalog_enriched.json"
REPORT_PATH = PROJECT_ROOT / "reports" / "enrichment_report.json"
PROMPT_NAME = "kapruka-enrich-product"

# attributes every product gets (the rest come from the family's `attributes` list)
SAFETY_ATTRS = ["allergens", "may_contain_allergens", "dietary", "ingredient_flags", "toxic_to_pets", "fragrant"]
COMMON_REPORT_ATTRS = ["product_type", "vendor", "occasions", "price_band", "recipient_fit.gender",
                       "recipient_fit.age_group", "recipient_fit.relations", "same_day_available", *SAFETY_ATTRS]

Sources = tr.Sources


# ---------- sources ----------

def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return " ".join(f"{k}: {_as_text(v)}" for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return " ; ".join(_as_text(v) for v in value)
    return str(value)


def _drop_boilerplate(text: str, rules: TagRules) -> str:
    """Remove site-wide marketing lines ("From roses to lilies, …") that say nothing about this product."""
    for phrase in rules.boilerplate_phrases:
        text = re.sub(phrase, " ", text, flags=re.IGNORECASE)
    return text


def build_sources(p: dict, rules: TagRules | None = None) -> Sources:
    """`(source, text)` pairs in the guide's order."""
    rules = rules or get_tag_rules()
    specs = p.get("specs") or {}
    ir = p.get("image_read") or {}
    qa = " ".join(f"{q.get('q', '')} {q.get('a', '')}" for q in (p.get("qa") or []) if isinstance(q, dict))
    image = " ; ".join(t for t in [_as_text(ir.get("caption")), _as_text(ir.get("visible_items")),
                                   _as_text(ir.get("colours")), _as_text(ir.get("style")),
                                   _as_text(ir.get("text_on_product"))] if t)
    return [
        ("specs", " ; ".join(f"{k}: {v}" for k, v in specs.items())),
        ("breadcrumb", " > ".join(p.get("category_path") or [])),
        ("listing", " | ".join(p.get("listing_memberships") or [])),
        ("name", p.get("name") or ""),
        ("bullets", _as_text(p.get("bullets"))),
        ("description", _drop_boilerplate(p.get("description") or "", rules)),
        ("qa", qa),
        ("image", image),
    ]


def _pick(sources: Sources, *names: str) -> Sources:
    return [s for s in sources if s[0] in names]


TEXT = ("specs", "breadcrumb", "listing", "name", "bullets", "description")
PRODUCT_TEXT = ("specs", "name", "bullets", "description")


def _union(fn: Callable[[Sources], list], sources: Sources) -> tuple[list, str | None]:
    out: list = []
    first: str | None = None
    for src in sources:
        values = fn([src])
        if values:
            first = first or src[0]
            for v in values:
                if v not in out:
                    out.append(v)
    return out, first


def _first(fn: Callable[[str], Any], sources: Sources) -> tuple[Any, str | None]:
    for name, text in sources:
        value = fn(text or "")
        if value is not None:
            return value, name
    return None, None


def _spec(specs: dict[str, str], *keys: str) -> str | None:
    wanted = [k.lower() for k in keys]
    for key, value in (specs or {}).items():
        if key.strip().lower() in wanted and value and str(value).strip():
            return str(value).strip()
    return None


def _num(pattern: str, cast: Callable[[str], Any] = float) -> Callable[[str], Any]:
    rx = re.compile(pattern, re.IGNORECASE)

    def fn(text: str) -> Any:
        m = rx.search(text)
        return cast(m.group(1)) if m else None
    return fn


_SERVES = _num(r"serves?\s*(?:up\s*to\s*)?(?:\d+\s*(?:-|–|to)\s*)?(\d+)", int)
_STEMS = _num(r"(\d+)\s+(?:[a-z]+\s+){0,3}?(?:roses|stems|tulips|lilies|orchids|carnations|sunflowers|flowers)\b",
              int)
_KARAT = _num(r"(\d{1,2})\s*(?:k|kt|karat)\b", int)
_ABV = _num(r"(\d+(?:\.\d+)?)\s*%\s*(?:abv|vol|alc)")
_POWER = _num(r"(\d+(?:\.\d+)?)\s*(?:w|watts?)\b")
_SIZE_CM = _num(r"(\d+(?:\.\d+)?)\s*cm\b")
_CAPACITY = _num(r"(\d+(?:\.\d+)?\s*(?:gb|tb|mah|litres?|liters?|l))\b", lambda s: s.replace(" ", "").lower())
_SIZE_TOKENS = re.compile(r"\b(XXS|XS|S|M|L|XL|XXL|XXXL|2XL|3XL|4XL|\d{1,2}\s*-\s*\d{1,2}\s*Y)\b")
_SIZE_WORDS = {"SMALL": "S", "MEDIUM": "M", "LARGE": "L"}


def _warranty_months(text: str) -> int | None:
    m = re.search(r"(\d+)\s*(months?|years?|yrs?)\s*(?:of\s*)?(?:\w+\s*)?warranty", text, re.IGNORECASE) or \
        re.search(r"warranty\s*[:\-]?\s*(\d+)\s*(months?|years?|yrs?)", text, re.IGNORECASE)
    if not m:
        return None
    n = int(m.group(1))
    return n if m.group(2).lower().startswith("m") else n * 12


def _sizes(specs: dict[str, str], name: str) -> tuple[list[str], str | None]:
    raw = _spec(specs, "size", "sizes", "available sizes")
    if raw:
        # a free-text "Size" line: keep size tokens only, never sentences or dimensions
        out: list[str] = []
        for part in (p.strip().upper() for p in re.split(r"[,/|]", raw) if p.strip()):
            tokens = [re.sub(r"\s+", "", t) for t in _SIZE_TOKENS.findall(part)]
            tokens += [_SIZE_WORDS[w] for w in re.findall(r"\b(SMALL|MEDIUM|LARGE)\b", part)]
            if "FREE SIZE" in part:
                tokens.append("FREE SIZE")
            if not tokens and re.fullmatch(r"\d{1,3}(\.\d)?", part):
                tokens = [part]
            out += [t for t in tokens if t not in out]
        return out, ("specs" if out else None)
    found = [re.sub(r"\s+", "", m).upper() for m in _SIZE_TOKENS.findall(name or "")]
    return (list(dict.fromkeys(found)), "name") if found else ([], None)


def _price_band(price: float | None, bands: dict[str, float]) -> str | None:
    if price is None:
        return None
    band = None
    for name, lower in sorted(bands.items(), key=lambda x: x[1]):
        if price >= lower:
            band = name
    return band


def _age_group(tax_age: str | None, age: dict | None) -> str | None:
    if tax_age:
        return tax_age
    if age and age.get("max") is not None and age["max"] <= 2:
        return "baby"
    if age and age.get("min") is not None and age["min"] < 13:
        return "kids"
    return None


# ---------- family attributes ----------

def _family_attr(attr: str, ctx: dict) -> tuple[Any, str | None]:
    """One family attribute and the source it came from (None, None when it is not found)."""
    s, p, specs, rules = ctx["sources"], ctx["product"], ctx["specs"], ctx["rules"]
    text, prod = _pick(s, *TEXT), _pick(s, *PRODUCT_TEXT)
    if attr == "colours":
        spec_colour = _spec(specs, "colour", "color", "colours", "colors")
        spec_src = [("specs", spec_colour)] if spec_colour else []
        tax_src = [(ctx["tax"].source.get("colours", "breadcrumb"), " ".join(ctx["tax"].colours))]
        return _union(lambda x: tr.colours(x, rules), spec_src + tax_src + _pick(s, "name", "bullets", "description",
                                                                                "image"))
    if attr == "flower_types":
        tax_src = [(ctx["tax"].source.get("flower_types", "listing"), " ".join(ctx["tax"].flower_types))]
        return _union(lambda x: tr.flower_types(x, rules), _pick(s, "specs") + tax_src + _pick(s, "name", "bullets",
                                                                                              "description"))
    if attr == "material":
        return _union(lambda x: tr.materials(x, rules), prod)
    if attr == "metal":
        found, src = _union(lambda x: tr.find_words(x, rules.metals), prod)
        return (found[0] if found else None), src
    if attr == "gemstone":
        return _union(lambda x: tr.find_words(x, rules.gemstones), prod)
    if attr == "connectivity":
        return _union(lambda x: tr.find_words(x, rules.connectivity), prod)
    if attr == "flavours":
        return _union(lambda x: tr.find_words(x, rules.flavours), _pick(s, "specs", "name", "bullets", "description"))
    if attr == "ingredients":
        return ctx["ingredients"], ctx["ingredients_source"]
    if attr == "cake_base":
        v = _spec(specs, "cake base", "base")
        return v, ("specs" if v else None)
    if attr == "author":
        v = _spec(specs, "author", "authors", "writer")
        return v, ("specs" if v else None)
    if attr == "dimensions":
        v = _spec(specs, "dimensions", "dimension", "product dimensions", "size (cm)")
        return v, ("specs" if v else None)
    if attr == "weight_kg":
        w = _spec(specs, "weight", "net weight") or (p.get("weight") if isinstance(p.get("weight"), str) else None)
        if w and tr.weight_kg(w) is not None:
            return tr.weight_kg(w), "specs"
        return _first(tr.weight_kg, _pick(s, "name", "bullets", "description"))
    if attr == "volume_ml":
        return _first(tr.volume_ml, prod)
    if attr == "serves":
        return _first(_SERVES, prod)
    if attr == "stem_count":
        return _first(_STEMS, _pick(s, "name", "specs", "bullets", "description"))
    if attr == "karat":
        return _first(_KARAT, prod)
    if attr == "abv":
        return _first(_ABV, prod)
    if attr == "power_w":
        return _first(_POWER, prod)
    if attr == "capacity":
        return _first(_CAPACITY, prod)
    if attr == "size_cm":
        return _first(_SIZE_CM, prod)
    if attr == "warranty_months":
        w = _spec(specs, "warranty")
        if w:
            months = _warranty_months(f"warranty {w}")
            if months is not None:
                return months, "specs"
        return _first(_warranty_months, prod)
    if attr == "age_range":
        a = _spec(specs, "age", "age range", "recommended age", "suitable age")
        if a and tr.age_range(a):
            return tr.age_range(a), "specs"
        return _first(tr.age_range, _pick(s, "name", "bullets", "description"))
    if attr == "language":
        found, src = _union(lambda x: tr.find_groups(x, rules.languages), _pick(s, "specs", "name", "breadcrumb"))
        return (found[0] if found else None), src
    if attr in rules.text_flags:
        found, src = _union(lambda x: tr.find_groups(x, {attr: rules.text_flags[attr]}), text)
        return (True if found else None), src
    if attr == "sizes":
        return _sizes(specs, p.get("name") or "")
    if attr == "style":
        styles = [ctx["tax"].product_type] if ctx["tax"].product_type else []
        img = [x for x in ((p.get("image_read") or {}).get("style") or []) if isinstance(x, str)]
        out = list(dict.fromkeys([*styles, *[x.lower() for x in img]]))
        return out, ("name" if styles else "image" if out else None)
    if attr == "arrangement":
        arr = {"bouquet": "bouquet", "flower_basket": "basket", "flower_box": "box", "potted_plant": "potted"}
        v = arr.get(ctx["tax"].product_type or "")
        if v is None and tr.find_words(text, ["vase"]):
            v = "vase"
        return v, (ctx["tax"].source.get("product_type", "name") if v else None)
    if attr in ("device_type", "drink_type"):
        return ctx["tax"].product_type, ctx["tax"].source.get("product_type")
    if attr == "gender":
        return ctx["gender"], ctx["gender_source"]
    if attr == "age_group":
        return ctx["age_group"], ctx["age_group_source"]
    if attr == "brand":
        return p.get("brand"), ("specs" if p.get("brand") else None)
    if attr == "vendor":
        return ctx["tax"].vendor, ctx["tax"].source.get("vendor")
    if attr == "value":
        return p.get("price_lkr"), ("specs" if p.get("price_lkr") is not None else None)
    if attr == "delivery_method":
        found = tr.find_words(text, ["e-voucher", "evoucher", "e voucher", "email", "e-mail", "digital"])
        return ("e-voucher" if found else None), ("name" if found else None)
    # attributes with no free source yet (skin_type, fragrance_family, model, character, format,
    # personalization_type, items): left empty, reported as missing in the coverage report
    return None, None


# ---------- one product ----------

def enrich_product(p: dict, tax: TaxonomyConfig | None = None, rules: TagRules | None = None) -> dict:
    tax = tax or get_taxonomy()
    rules = rules or get_tag_rules()
    t = map_product(p, tax)
    fam = tax.families[t.family]
    sources = build_sources(p, rules)
    specs = p.get("specs") or {}
    path = p.get("category_path") or []
    listings = p.get("listing_memberships") or []
    tag_source: dict[str, str] = {}

    out = dict(p)
    out["family"] = t.family
    out["product_type"] = t.product_type
    out["vendor"] = t.vendor
    out["occasions"] = t.occasions
    out["collections"] = t.collections
    out["category_prefixes"] = category_prefixes(path)
    for key in ("family", "product_type", "vendor", "occasions", "collections"):
        if key in t.source or (key == "family"):
            tag_source[key] = t.source.get(key, "default")

    # --- safety ---
    # A product listed in very many listings is spread over the store ("Personalized Hampers" on a mug):
    # its listings say nothing about what is inside it.
    food_listings = listings if len(listings) < tax.listing_catch_all_size else []
    # The photo's visible items show what is inside a gift set ("jar of dried fruits", "bottle of baby soap").
    image_items = [str(x) for x in ((p.get("image_read") or {}).get("visible_items") or []) if x]
    food_content = tr.contains_food(p.get("name") or "", path, food_listings, rules, image_items=image_items)
    # Personal care outside the beauty family (baby soap, lotions) can still hold nut oils.
    care = bool(tr.find_words([*_pick(sources, "name", "breadcrumb"), ("image", " ; ".join(image_items))],
                              rules.care_content_words))
    needs = fam.food or fam.beauty or care or food_content
    # In cosmetics "cream" and "shea butter" are not dairy.
    ignore = rules.beauty_ignore_words if (fam.beauty or care) and not fam.food and not food_content else None
    image_allergens = [a for a in ((p.get("image_read") or {}).get("possible_allergens") or []) if isinstance(a, str)]
    # only the page's own specs table can verify the ingredients, never a labelled bullet line
    from_bullets = set(p.get("spec_keys_from_bullets") or [])
    table_specs = {k: v for k, v in specs.items() if k not in from_bullets}
    al = tr.tag_allergens(sources, table_specs, image_allergens, needs, rules, ignore_words=ignore)
    out["allergens"] = al.allergens
    out["may_contain_allergens"] = al.may_contain
    out["ingredients_verified"] = al.ingredients_verified
    # Food that a household shares (any family): household allergies and dietary needs apply to it.
    out["contains_food"] = bool(fam.food or food_content)
    tag_source["allergens"] = al.source

    ingredients: list[str] = []
    ingredients_source: str | None = None
    if needs:
        listed = tr.ingredient_list(specs, rules)
        if listed:
            ingredients = [i.strip().lower() for i in re.split(r"[,;]", listed) if i.strip()]
            ingredients_source = "specs"
        for word in tr.ingredient_words(_pick(sources, "name", "bullets", "description"), rules, ignore_words=ignore):
            if not any(word in item for item in ingredients):
                ingredients.append(word)
                ingredients_source = ingredients_source or "description"

    diet_sources = _pick(sources, *TEXT)
    diet, diet_src = _union(lambda x: tr.dietary(x, rules), diet_sources) if needs else ([], None)
    for implied in rules.implied_dietary.get(t.family, []):
        if implied not in diet:
            diet.append(implied)
            diet_src = diet_src or "breadcrumb"
    out["dietary"] = diet
    tag_source["dietary"] = diet_src or ("not_applicable" if not needs else "default")

    flags, flag_src = _union(lambda x: tr.ingredient_flags(x, rules), _pick(sources, *TEXT, "qa")) if needs \
        else ([], None)
    if t.family == "wine_spirits" and "alcohol" not in flags:
        flags.append("alcohol")
        flag_src = flag_src or "breadcrumb"
    out["ingredient_flags"] = flags
    tag_source["ingredient_flags"] = flag_src or ("not_applicable" if not needs else "default")

    has_plants = t.family == "flowers_plants" or bool(
        tr.find_words(_pick(sources, "breadcrumb", "listing", "name"), rules.plant_content_words))
    pets, pet_src = _union(lambda x: tr.toxic_to_pets(x, rules), _pick(sources, *TEXT, "image")) if has_plants         else ([], None)
    out["toxic_to_pets"] = pets
    tag_source["toxic_to_pets"] = pet_src or ("default" if has_plants else "not_applicable")

    fragrant_words, frag_src = _union(lambda x: tr.find_words(x, rules.fragrant_flowers), _pick(sources, *TEXT))
    if t.product_type == "perfume":
        out["fragrant"], frag_src = True, frag_src or tag_source.get("product_type", "name")
    else:
        out["fragrant"] = True if fragrant_words else None
    if frag_src:
        tag_source["fragrant"] = frag_src

    out["age_restricted"] = bool(p.get("age_restricted")) or t.family == "wine_spirits"
    tag_source["age_restricted"] = "breadcrumb" if t.family == "wine_spirits" else "specs" if p.get(
        "age_restricted") else "default"

    # --- fit ---
    gender_val, gender_src = (t.gender, t.source.get("gender")) if t.gender else _first(
        lambda text: tr.gender([("x", text)], rules), _pick(sources, "name", "bullets", "description"))
    age, age_src = _family_attr("age_range", {"sources": sources, "product": p, "specs": specs, "rules": rules,
                                              "tax": t})
    age_group = _age_group(t.age_group, age)
    age_group_src = t.source.get("gender", "breadcrumb") if t.age_group else (age_src if age_group else None)
    out["recipient_fit"] = {"gender": [gender_val] if gender_val else ["any"],
                            "age_group": [age_group] if age_group else ["any"],
                            "relations": t.relations or ["any"]}
    if gender_val:
        tag_source["recipient_fit.gender"] = gender_src or "name"
    if age_group:
        tag_source["recipient_fit.age_group"] = age_group_src or "breadcrumb"
    if t.relations:
        tag_source["recipient_fit.relations"] = "breadcrumb"

    # --- commerce ---
    out["price_band"] = _price_band(p.get("price_lkr"), tax.price_bands)
    out["is_physical"] = t.family != "vouchers"
    out["is_perishable"] = fam.perishable
    out["needs_fast_delivery"] = fam.perishable
    tag_source["is_perishable"] = "breadcrumb"
    out["same_day_available"] = "same_day" in t.collections
    tag_source["same_day_available"] = t.source.get("collections", "listing") if out["same_day_available"] \
        else "default"
    personal = t.family == "personalized_gifts" or bool(
        tr.find_groups(_pick(sources, "breadcrumb", "listing", "name"), {"p": rules.text_flags.get("personalizable",
                                                                                                    [])}))
    out["personalizable"] = personal
    out["gift_suitable"] = True

    # --- family attributes ---
    ctx = {"sources": sources, "product": p, "specs": specs, "rules": rules, "tax": t,
           "ingredients": ingredients, "ingredients_source": ingredients_source,
           "gender": gender_val, "gender_source": gender_src, "age_group": age_group,
           "age_group_source": age_group_src}
    for attr in fam.attributes:
        if attr in SAFETY_ATTRS or attr in ("brand", "vendor"):
            continue
        if attr == "age_range":
            value, src = age, age_src
        else:
            value, src = _family_attr(attr, ctx)
        if isinstance(value, list) or attr in {"colours", "flower_types", "material", "gemstone", "connectivity",
                                               "flavours", "ingredients", "sizes", "style"}:
            value = value or []
        out[attr] = value
        if src and value not in (None, []):
            tag_source[attr] = src

    out["tag_source"] = tag_source
    conf = [tax.source_confidence.get(v, 0.5) for v in tag_source.values()]
    out["tag_confidence"] = round(sum(conf) / len(conf), 3) if conf else 0.0
    return out


def enrich_catalog(products: list[dict]) -> list[dict]:
    tax, rules = get_taxonomy(), get_tag_rules()
    return [enrich_product(p, tax, rules) for p in products]


# ---------- coverage report ----------

def _get(e: dict, attr: str) -> Any:
    value: Any = e
    for part in attr.split("."):
        value = value.get(part) if isinstance(value, dict) else None
    return value


def _filled(attr: str, value: Any) -> bool:
    if attr in ("allergens",):
        return isinstance(value, list) and "unknown" not in value
    if value is None or value == [] or value == ["any"] or value == {}:
        return False
    return not (attr == "same_day_available" and value is False)


def coverage_report(enriched: list[dict]) -> dict:
    tax = get_taxonomy()
    per: dict[str, dict[str, dict]] = {}
    for e in enriched:
        fam = e["family"]
        attrs = list(dict.fromkeys([*COMMON_REPORT_ATTRS, *tax.families[fam].attributes]))
        for attr in attrs:
            if attr == "allergens" and e.get("tag_source", {}).get("allergens") == "not_applicable":
                continue  # a book or a phone needs no allergen tags: it is not "known safe"
            cell = per.setdefault(attr, {}).setdefault(fam, {"filled": 0, "total": 0, "sources": {}})
            cell["total"] += 1
            if _filled(attr, _get(e, attr)):
                cell["filled"] += 1
                src = e.get("tag_source", {}).get(attr, "unknown")
                cell["sources"][src] = cell["sources"].get(src, 0) + 1
    unmapped = Counter(" > ".join((e.get("category_path") or ["(none)"])[:2]) for e in enriched
                       if e["family"] == "other")
    return {"products": len(enriched), "per_attribute": per, "unmapped_paths": dict(unmapped),
            "llm_fallback_candidates": len(llm_fallback_candidates(enriched))}


# ---------- optional LLM fallback (2a Step 5) ----------

def llm_fallback_candidates(enriched: list[dict]) -> list[str]:
    """Food/beauty items whose allergens are still unknown, and clothing with no gender."""
    out = []
    for e in enriched:
        unknown_allergens = "unknown" in (e.get("allergens") or [])
        no_gender = e["family"] == "clothing" and (e.get("recipient_fit") or {}).get("gender") == ["any"]
        if unknown_allergens or no_gender:
            out.append(e["id"])
    return out


class EnrichLLMOutput(BaseModel):
    allergens: list[str] = []
    gender: Literal["female", "male", "any"] | None = None


def enrich_product_llm(p: dict, *, chat_json_fn: Callable[..., EnrichLLMOutput] = chat_json) -> dict:
    """Fill what the rules missed with one LLM call (traced by the client as the `enrich_product_llm` generation).

    It can only add allergens (never remove `unknown`, never mark a product safe) and set a missing gender.
    """
    rules = get_tag_rules()
    body = json.dumps({"name": p.get("name"), "category": " > ".join(p.get("category_path") or []),
                       "specs": p.get("specs") or {}, "bullets": p.get("bullets") or [],
                       "description": (p.get("description") or "")[:2000]}, ensure_ascii=False)
    res = chat_json_fn([{"role": "system", "content": get_prompt_text(PROMPT_NAME)},
                        {"role": "user", "content": body}], EnrichLLMOutput, name="enrich_product_llm")
    out = dict(p)
    out["allergens"] = list(p.get("allergens") or [])
    out["tag_source"] = dict(p.get("tag_source") or {})
    added = False
    for raw in res.allergens:
        allergen = normalise(raw, rules)
        if allergen in rules.allergens and allergen not in out["allergens"]:
            out["allergens"].append(allergen)
            added = True
    if added and not [a for a in p.get("allergens") or [] if a != "unknown"]:
        out["tag_source"]["allergens"] = "llm"
    fit = dict(out.get("recipient_fit") or {})
    if res.gender in ("female", "male") and fit.get("gender") in (None, ["any"]):
        fit["gender"] = [res.gender]
        out["recipient_fit"] = fit
        out["tag_source"]["recipient_fit.gender"] = "llm"
        if "gender" in out:
            out["gender"] = res.gender
    return out


def apply_llm_fallback(enriched: list[dict], *, enabled: bool, sample: int,
                       chat_json_fn: Callable[..., EnrichLLMOutput] | None = None) -> int:
    """Run the LLM fallback in place on at most `sample` candidates; returns the number of LLM calls."""
    if not enabled:
        return 0
    wanted = set(llm_fallback_candidates(enriched)[:sample])
    calls = 0
    for i, e in enumerate(enriched):
        if e["id"] in wanted:
            try:
                enriched[i] = enrich_product_llm(e, chat_json_fn=chat_json_fn or chat_json)
            except LLMError as exc:
                logger.warning("enrich_product_llm failed for {}: {}", e["id"], exc)
            calls += 1
    return calls


# ---------- main ----------

def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def main() -> int:
    if not CATALOG_PATH.exists():
        logger.error("missing {}; run `make crawl` first", CATALOG_PATH)
        return 1
    products = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    enriched = enrich_catalog(products)
    cfg = get_settings().enrichment
    candidates = llm_fallback_candidates(enriched)
    if cfg.llm_fallback:
        calls = apply_llm_fallback(enriched, enabled=True, sample=cfg.fallback_sample)
        logger.info("LLM fallback: {} calls on {} candidates", calls, len(candidates))
    else:
        logger.info("LLM fallback off: {} candidates (food/beauty with unknown allergens, clothing without gender)",
                    len(candidates))
    report = coverage_report(enriched)
    _write_json(ENRICHED_PATH, enriched)
    _write_json(REPORT_PATH, report)
    verified = sum(1 for e in enriched if e["ingredients_verified"] and e["tag_source"]["allergens"] != "not_applicable")
    logger.info("enriched={} families={} verified_food={} unmapped={} -> {}", len(enriched),
                len({e['family'] for e in enriched}), verified, sum(report["unmapped_paths"].values()), ENRICHED_PATH)
    return 0


if __name__ == "__main__":
    sys.exit(main())
