"""Strict loaders for the rules config files (taxonomy, tag rules, profile mapping).

All word lists and mappings live in `config/*.yaml`, never in code. A typo or unknown key in a
YAML file fails loudly here instead of silently dropping a rule.
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, model_validator

from concierge.config import PROJECT_ROOT

CONFIG_DIR = PROJECT_ROOT / "config"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------- taxonomy.yaml ----------

class FamilyDef(_Strict):
    name: str = ""
    attributes: list[str]
    food: bool = False
    beauty: bool = False
    perishable: bool = False
    keywords: list[str] = []
    product_types: list[str] = []


class CategoryRule(_Strict):
    prefix: str
    family: str
    product_type: str | None = None
    occasion: str | None = None
    gender: str | None = None
    age_group: str | None = None
    collection: str | None = None
    vendor: str | None = None


class ContainerHint(_Strict):
    """Hints from an occasion/collection top level such as 'Anniversary Products'."""

    occasion: str | None = None
    gender: str | None = None
    age_group: str | None = None
    collection: str | None = None
    colour: str | None = None
    flower_type: str | None = None
    relation: str | None = None


class TaxonomyConfig(_Strict):
    families: dict[str, FamilyDef]
    category_rules: list[CategoryRule] = []
    containers: dict[str, ContainerHint] = {}
    listing_words: dict[str, dict[str, list[str]]] = {}
    listing_catch_all_size: int = 12
    vendors: list[str] = []
    product_types: dict[str, list[str]] = {}
    price_bands: dict[str, float] = {}
    source_confidence: dict[str, float] = {}

    @model_validator(mode="after")
    def _check(self) -> "TaxonomyConfig":
        for name, fam in self.families.items():
            fam.name = name
        unknown = {r.family for r in self.category_rules} - set(self.families)
        if unknown:
            raise ValueError(f"category_rules use unknown families: {sorted(unknown)}")
        bad = {t for f in self.families.values() for t in f.product_types} - set(self.product_types)
        if bad:
            raise ValueError(f"families list unknown product_types: {sorted(bad)}")
        return self


# ---------- tag_rules.yaml ----------

class TagRules(_Strict):
    allergens: dict[str, list[str]]
    allergen_negations: dict[str, list[str]] = {}
    may_contain_patterns: list[str] = []
    ingredient_spec_keys: list[str] = []
    summary_ingredient_keys: list[str] = []
    ingredient_flags: dict[str, list[str]] = {}
    pet_toxic: dict[str, list[str]] = {}
    colours: list[str] = []
    flower_types: list[str] = []
    materials: list[str] = []
    gender_words: dict[str, list[str]] = {}
    food_content_words: list[str] = []
    synonyms: dict[str, list[str]] = {}
    small_talk: list[str] = []
    ambiguous_words: list[str] = []
    # enrichment word lists (2a Step 2)
    dietary: dict[str, list[str]] = {}
    dietary_negations: dict[str, list[str]] = {}
    implied_dietary: dict[str, list[str]] = {}
    flavours: list[str] = []
    fragrant_flowers: list[str] = []
    gemstones: list[str] = []
    metals: list[str] = []
    languages: dict[str, list[str]] = {}
    connectivity: list[str] = []
    text_flags: dict[str, list[str]] = {}
    plant_content_words: list[str] = []
    care_content_words: list[str] = []
    beauty_ignore_words: list[str] = []
    boilerplate_phrases: list[str] = []
    known_brands: list[str] = []
    not_brands: list[str] = []

    @model_validator(mode="after")
    def _check_patterns(self) -> "TagRules":
        for pat in [*self.may_contain_patterns, *self.boilerplate_phrases]:
            re.compile(pat)
        return self


def _read_yaml(path: Path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}


def load_taxonomy(path: Path = CONFIG_DIR / "taxonomy.yaml") -> TaxonomyConfig:
    return TaxonomyConfig.model_validate(_read_yaml(path))


def load_tag_rules(path: Path = CONFIG_DIR / "tag_rules.yaml") -> TagRules:
    return TagRules.model_validate(_read_yaml(path))


@lru_cache(maxsize=1)
def get_taxonomy() -> TaxonomyConfig:
    return load_taxonomy()


@lru_cache(maxsize=1)
def get_tag_rules() -> TagRules:
    return load_tag_rules()


@lru_cache(maxsize=8)
def _synonym_index(items: tuple[tuple[str, tuple[str, ...]], ...]) -> dict[str, str]:
    index: dict[str, str] = {}
    for canonical, words in items:
        index[canonical.lower()] = canonical
        for w in words:
            index[w.lower()] = canonical
    return index


def normalise(value: str, rules: TagRules | None = None) -> str:
    """Lower-case, collapse spaces, and map a known synonym to its canonical value ("Peanuts" → "nuts")."""
    rules = rules or get_tag_rules()
    clean = " ".join(value.strip().lower().split())
    items = tuple((k, tuple(v)) for k, v in rules.synonyms.items())
    return _synonym_index(items).get(clean, clean)


# ---------- profile_mapping.yaml ----------

Role = Literal["filter", "safety", "rank", "wording", "recall_lookup", "delivery", "critic"]


class FieldSpec(_Strict):
    group: str
    roles: list[Role]
    attribute: str | None = None
    stale_key: str | None = None
    single: bool = False


class ProfileMapping(_Strict):
    fields: dict[str, FieldSpec]
    sender_fields: dict[str, FieldSpec] = {}
    extra_topics: list[str] = []
    related_topics: dict[str, list[str]] = {}
    opposite_pairs: list[tuple[str, str]] = []
    shared_food_families: list[str] = []
    safety_remove_cues: list[str] = []
    flag_cues: dict[str, list[str]] = {}
    # derived (not in the YAML)
    topics: list[str] = []
    taste_fields: list[str] = []
    safety_fields: list[str] = []

    def by_group(self, group: str) -> list[str]:
        return [name for name, spec in self.fields.items() if spec.group == group]


def load_profile_mapping(path: Path = CONFIG_DIR / "profile_mapping.yaml",
                         taxonomy: TaxonomyConfig | None = None) -> ProfileMapping:
    data = _read_yaml(path)
    for derived in ("topics", "taste_fields", "safety_fields"):
        if derived in data:
            raise ValueError(f"{derived} is derived; do not set it in {path.name}")
    m = ProfileMapping.model_validate(data)
    families = list((taxonomy or get_taxonomy()).families)
    m.topics = families + [t for t in m.extra_topics if t not in families]
    m.taste_fields = m.by_group("taste")
    m.safety_fields = m.by_group("safety")
    unknown = ({k for k in m.related_topics} | {t for v in m.related_topics.values() for t in v}) - set(m.topics)
    unknown |= set(m.shared_food_families) - set(families)
    if unknown:
        raise ValueError(f"profile_mapping.yaml uses unknown topics/families: {sorted(unknown)}")
    return m


@lru_cache(maxsize=1)
def get_profile_mapping() -> ProfileMapping:
    return load_profile_mapping()
