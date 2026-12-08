"""Profile ↔ catalog alignment (CLAUDE.md 2d, design §5.9)."""
from __future__ import annotations

from concierge.ingest.alignment import FieldCoverage, attribute_coverage
from concierge.ingest.rules_config import ProfileMapping, get_profile_mapping


def before_alignment() -> ProfileMapping:
    """The mapping as it was before Task 16 downgraded sizes and language: these tests check the rule itself."""
    m = get_profile_mapping().model_copy(deep=True)
    for name in ("sizes", "language"):
        m.fields[name].roles = ["filter"]
    return m


def coverage(products: list[dict], min_coverage: float) -> list[FieldCoverage]:
    return attribute_coverage(products, min_coverage, mapping=before_alignment())


def book(language=None):
    return {"id": "b", "family": "books_stationery", "language": language}


def cake(allergens):
    return {"id": "c", "family": "cakes_bakery", "allergens": allergens, "dietary": []}


def by_field(rows: list[FieldCoverage]) -> dict[str, FieldCoverage]:
    return {r.field: r for r in rows}


def test_low_coverage_fit_field_becomes_critic_only():
    rows = by_field(coverage([book("sinhala")] + [book() for _ in range(9)], 0.30))
    lang = rows["language"]
    assert lang.attribute == "language" and lang.families == ["books_stationery"]
    assert abs(lang.coverage - 0.10) < 1e-9
    assert "filter" in lang.role_before
    assert "filter" not in lang.role_after and "critic" in lang.role_after


def test_high_coverage_fit_field_keeps_filter():
    rows = by_field(coverage([book("sinhala")] * 4 + [book()], 0.30))
    assert rows["language"].role_after == rows["language"].role_before


def test_safety_field_never_downgraded():
    rows = by_field(coverage([cake(["unknown"]) for _ in range(10)], 0.30))
    allergies = rows["allergies"]
    assert allergies.coverage == 0.0
    assert allergies.role_after == allergies.role_before
    assert "filter" in allergies.role_after


def test_unknown_counts_as_empty():
    rows = by_field(coverage([cake(["unknown"]), cake(["nuts", "unknown"]), cake([]), cake(["nuts"])], 0.3))
    assert rows["allergies"].coverage == 0.5   # ["nuts", "unknown"] and ["nuts"] are filled


def test_only_families_with_the_attribute_count():
    books = [book("sinhala")] * 4 + [book()]
    other = [{"id": "e", "family": "electronics"} for _ in range(20)]
    a = by_field(coverage(books, 0.3))["language"]
    b = by_field(coverage(books + other, 0.3))["language"]
    assert a.coverage == b.coverage == 0.8
    assert b.families == ["books_stationery"]


def test_only_filter_fields_are_listed():
    rows = by_field(coverage([book()], 0.3))
    assert "likes" not in rows and "district" not in rows
    assert all("filter" in r.role_before for r in rows.values())
