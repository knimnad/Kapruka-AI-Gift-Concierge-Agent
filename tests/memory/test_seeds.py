"""Demo users (CLAUDE.md 2d): five invented Sri Lankan senders that cover every case the guide names."""
from __future__ import annotations

import json
import re
from datetime import date

from concierge.config import PROJECT_ROOT, get_settings
from concierge.ingest.rules_config import get_profile_mapping
from concierge.memory.semantic import UserProfile

DATA = PROJECT_ROOT / "data"
SEED = DATA / "seed_profiles.json"
TODAY = date(2026, 12, 9)


def seeds() -> dict[str, UserProfile]:
    return {k: UserProfile.model_validate(v) for k, v in json.loads(SEED.read_text("utf-8")).items()}


def test_seeds_validate_and_are_five_users():
    assert set(seeds()) == {"u001", "u002", "u003", "u004", "u005"}


def test_brief_case_wife_severe_nut_allergy_and_last_year_cake():
    u = seeds()["u001"]
    wife = u.recipients["wife"]
    assert any(f.value == "nuts" and f.severity == "severe" for f in wife.safety.allergies)
    assert wife.past_gifts and wife.past_gifts[0].product_id == "cake00ka002136"
    assert "amma" in u.recipients["mother"].aliases


def test_household_allergy_case():
    recs = seeds()["u002"].recipients.values()
    assert any(f.value == "nuts" and f.member == "son" and f.severity == "severe"
               for r in recs for f in r.safety.household_allergies)


def test_cat_owner_case():
    assert any(f.value == "cat" for r in seeds()["u003"].recipients.values() for f in r.safety.pets)


def test_diabetic_parent_case():
    assert any(f.value == "diabetic" for r in seeds()["u004"].recipients.values() for f in r.safety.health_flags)


def test_stale_kids_size_case():
    limit = get_settings().profile.stale_after_days["sizes_kids"]
    kids_sizes = [r.fit.sizes.get("kids") for r in seeds()["u005"].recipients.values()]
    assert any(s is not None and (TODAY - s.last_confirmed).days > limit for s in kids_sizes)


def test_one_recipient_has_more_taste_facts_than_the_load_all_threshold():
    threshold = get_settings().recall.recall_load_all_threshold
    fields = get_profile_mapping().taste_fields
    counts = [sum(len(getattr(r.taste, f)) for f in fields) for u in seeds().values() for r in u.recipients.values()]
    assert max(counts) > threshold


def test_every_past_gift_id_is_in_the_catalog():
    ids = {p["id"] for p in json.loads((DATA / "catalog.json").read_text("utf-8"))}
    gifts = [g for u in seeds().values() for r in u.recipients.values() for g in r.past_gifts]
    assert gifts and all(g.product_id in ids for g in gifts)


def test_every_taste_fact_has_a_valid_topic():
    m = get_profile_mapping()
    for u in seeds().values():
        for r in u.recipients.values():
            for f in m.taste_fields:
                for fact in getattr(r.taste, f):
                    assert fact.topic in m.topics, (r.relation, f, fact.value)


def test_seed_has_no_phone_or_street_address():
    text = SEED.read_text("utf-8")
    assert not re.search(r"\b0\d{9}\b|\+94", text)
    assert "road" not in text.lower() and "mawatha" not in text.lower() and "lane" not in text.lower()


def test_wife_past_cake_is_nut_free_in_the_catalog():
    """The brief: "the nut-free chocolate one" (Phase 3 design §5.4 seed fix)."""
    import json
    from concierge.config import PROJECT_ROOT
    cat = {p["id"]: p for p in json.loads((PROJECT_ROOT / "data/catalog_enriched.json").read_text("utf-8"))}
    p = cat["cake00ka002136"]
    assert "nuts" not in p["allergens"] and "nuts" not in p["may_contain_allergens"] and p["ingredients_verified"]
