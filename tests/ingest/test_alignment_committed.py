"""The committed `profile_mapping.yaml` roles must match the alignment computed from the committed catalog."""
from __future__ import annotations

import json

import pytest

from concierge.config import PROJECT_ROOT, get_settings
from concierge.ingest.alignment import attribute_coverage
from concierge.ingest.rules_config import get_profile_mapping

ENRICHED = PROJECT_ROOT / "data" / "catalog_enriched.json"


@pytest.mark.skipif(not ENRICHED.exists(), reason="run `make ingest` first")
def test_mapping_matches_committed_coverage():
    committed = get_profile_mapping()
    # Undo the alignment: a fit field that is critic-only now was a hard filter before it.
    before = committed.model_copy(deep=True)
    restored = set()
    for name, spec in before.fields.items():
        if spec.group == "fit" and "critic" in spec.roles and spec.attribute:
            spec.roles = ["filter" if r == "critic" else r for r in spec.roles]
            restored.add(name)

    enriched = json.loads(ENRICHED.read_text(encoding="utf-8"))
    rows = attribute_coverage(enriched, get_settings().profile.min_attribute_coverage, mapping=before)

    by_field = {row.field: row for row in rows}
    assert restored <= set(by_field), "every downgraded field must have been a filter field"
    for row in rows:
        assert row.role_after == committed.fields[row.field].roles, \
            f"{row.field}: coverage {row.coverage:.0%} gives {row.role_after}, YAML has {committed.fields[row.field].roles}"
