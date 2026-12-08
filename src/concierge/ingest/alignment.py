"""Profile ↔ catalog alignment (CLAUDE.md 2d, design §5.9).

For every profile field with a `filter` role, measure how many products in the families that carry its product
attribute actually have a value. A fit field below `profile.min_attribute_coverage` is downgraded from hard
filter to critic-only (the LLM critic and the wording still use it; Qdrant does not filter on a mostly-empty
attribute). Safety fields are never downgraded: missing values on food or beauty already count as `unknown`.

The result is applied once, by hand, to `config/profile_mapping.yaml` (recorded in the plan's ledger), and a test
re-checks the committed YAML against the committed `catalog_enriched.json`.
"""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from concierge.ingest.rules_config import ProfileMapping, TaxonomyConfig, get_profile_mapping, get_taxonomy


class FieldCoverage(BaseModel):
    field: str
    attribute: str
    families: list[str]
    coverage: float
    role_before: list[str]
    role_after: list[str]


def _get(product: dict, attr: str) -> Any:
    value: Any = product
    for part in attr.split("."):
        value = value.get(part) if isinstance(value, dict) else None
    return value


def _filled(value: Any) -> bool:
    return value not in (None, [], ["unknown"])


def _families_for(attribute: str, tax: TaxonomyConfig, present: list[str]) -> list[str]:
    """Families whose taxonomy attribute list has this attribute; a common attribute counts every family seen."""
    listed = [name for name, fam in tax.families.items() if attribute in fam.attributes]
    return listed or present


def attribute_coverage(enriched: list[dict], min_coverage: float, mapping: ProfileMapping | None = None,
                       tax: TaxonomyConfig | None = None) -> list[FieldCoverage]:
    mapping = mapping or get_profile_mapping()
    tax = tax or get_taxonomy()
    present = sorted({p.get("family") for p in enriched if p.get("family")})
    rows: list[FieldCoverage] = []
    for name, spec in mapping.fields.items():
        if "filter" not in spec.roles or not spec.attribute:
            continue
        families = _families_for(spec.attribute, tax, present)
        pool = [p for p in enriched if p.get("family") in families]
        coverage = sum(_filled(_get(p, spec.attribute)) for p in pool) / len(pool) if pool else 0.0
        after = list(spec.roles)
        if spec.group != "safety" and coverage < min_coverage:
            after = list(dict.fromkeys("critic" if r == "filter" else r for r in after))
        rows.append(FieldCoverage(field=name, attribute=spec.attribute, families=families,
                                  coverage=round(coverage, 4), role_before=list(spec.roles), role_after=after))
    return rows
