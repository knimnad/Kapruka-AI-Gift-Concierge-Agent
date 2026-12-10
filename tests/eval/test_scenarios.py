"""Phase 5 scenarios: labels must point at real seeded users, recipients and known labels."""
import json
from collections import Counter

from concierge.config import PROJECT_ROOT
from concierge.ingest.rules_config import get_tag_rules
from eval.scenarios import load_scenarios

INTENTS = {"catalog_search", "faq", "logistics_check", "preference_update", "direct"}
COVERAGE = ["allergy", "severe_may_contain", "household_allergy", "pet", "diabetic", "stale_size", "alias",
            "kapruka_category", "same_as_last_year", "far_district", "low_budget", "out_of_stock", "preference_update",
            "multi_intent", "faq", "faq_web", "faq_time_sensitive", "age_restricted"]


def seeds():
    return json.loads((PROJECT_ROOT / "data" / "seed_profiles.json").read_text(encoding="utf-8"))


def test_at_least_25_scenarios_with_unique_ids():
    sc = load_scenarios()
    assert len(sc) >= 25 and len({s.id for s in sc}) == len(sc)
    assert all(s.turns and all(t.strip() for t in s.turns) for s in sc)


def test_users_and_recipients_exist_in_the_seeds():
    users = seeds()
    for s in load_scenarios():
        assert s.user_id in users, s.id
        if s.recipient:
            assert s.recipient in users[s.user_id]["recipients"], s.id


def test_coverage_tags_present():
    tags = Counter(t for s in load_scenarios() for t in s.tags)
    missing = [t for t in COVERAGE if not tags[t]]
    assert not missing, missing
    assert tags["faq_paraphrase"] >= 3
    assert len({t for t in tags if t.startswith("family:")}) >= 8


def test_expected_intents_are_known():
    for s in load_scenarios():
        assert s.expected_intents and set(s.expected_intents) <= INTENTS, s.id


def test_forbidden_allergens_are_known_labels():
    known = set(get_tag_rules().allergens)
    for s in load_scenarios():
        assert set(s.forbidden_allergens) <= known, s.id
