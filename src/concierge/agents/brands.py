"""A product's real brand, for customers who ask for brands.

Kapruka's `brand` meta field is mostly the shop or partner-seller name ("Kapruka", "Social Mart"), so it cannot be
shown as the brand as it is. `find_brand` looks, in order, at: a known brand in that field, the specs "Brand" line,
then a known brand in the product name, the text on the product image and the description. Known brands and the
values that name no brand live in `config/tag_rules.yaml` (`known_brands`, `not_brands`). No LLM.
"""
from __future__ import annotations

import re
from functools import lru_cache

from concierge.ingest.rules_config import get_tag_rules

# "compatible with Samsung phones": a device it works with, not the product's own brand
_COMPATIBLE = re.compile(r"(compatible with|works with|suitable for|fits|for use with|supports|designed for)\W*"
                         r"(?:\w+\W+){0,2}$", re.I)
_CUT = re.compile(r"\s*(?:[,;(]|\s[-–]\s|\.\s)")


@lru_cache(maxsize=1)
def _known() -> list[tuple[str, re.Pattern[str]]]:
    brands = sorted(get_tag_rules().known_brands, key=len, reverse=True)  # "Ferrero Rocher" before shorter names
    return [(b, re.compile(r"(?<![\w])" + re.escape(b) + r"(?![\w])", re.I)) for b in brands]


def _known_in(text: str, skip_compatible: bool = False) -> str | None:
    for brand, pat in _known():
        for m in pat.finditer(text):
            if skip_compatible and _COMPATIBLE.search(text[max(0, m.start() - 40):m.start()]):
                continue
            return brand
    return None


def _from_specs(value: str) -> str | None:
    v = _CUT.split(value.strip(), maxsplit=1)[0].strip()
    if not v or not v[0].isupper() or len(v.split()) > 5:
        return None
    if v.lower() in {x.lower() for x in get_tag_rules().not_brands}:
        return None
    if known := _known_in(v):
        return known
    return v.title() if v.isupper() and len(v) > 4 else v


def find_brand(p: dict) -> tuple[str | None, str | None]:
    """(brand, where it was found): "brand field", "specs", "product name", "image" or "description"."""
    field = str(p.get("brand") or "").strip()
    if field and (known := _known_in(field)):
        return known, "brand field"
    for key, value in (p.get("specs") or {}).items():
        if key.strip().lower() == "brand" and isinstance(value, str) and (brand := _from_specs(value)):
            return brand, "specs"
    image = (p.get("image_read") or {}).get("text_on_product") or ""
    for text, source in ((p.get("name") or "", "product name"), (str(image), "image")):
        if brand := _known_in(text):
            return brand, source
    if brand := _known_in(str(p.get("description") or ""), skip_compatible=True):
        return brand, "description"
    return None, None
