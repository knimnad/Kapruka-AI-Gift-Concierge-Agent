"""Recipient profiles: strict models, the field → role mapping, recipient keys and the safe store."""
from __future__ import annotations

import threading
from datetime import date

import pytest
from pydantic import BaseModel, ValidationError

from concierge.ingest.rules_config import get_profile_mapping, get_taxonomy
from concierge.memory.semantic import (Fact, ProfileStore, ProfileUnreadable, Recipient, Sender, UserProfile,
                                       recipient_key)

GROUPS = ("safety", "fit", "taste", "logistics", "occasions")


def fact(value: str, **kw) -> Fact:
    return Fact(value=value, source="seed", added_at=date(2026, 1, 1), last_confirmed=date(2026, 1, 1), **kw)


def leaf_fields() -> set[str]:
    out: set[str] = set()
    for name, field in Recipient.model_fields.items():
        if name == "updated_at":
            continue
        if name in GROUPS:
            ann = field.annotation
            assert isinstance(ann, type) and issubclass(ann, BaseModel)
            out |= set(ann.model_fields)
        else:
            out.add(name)
    return out


@pytest.fixture
def base_profile() -> UserProfile:
    return UserProfile(user=Sender(name="Kasun"), recipients={"wife": Recipient(relation="wife", name="Nimali")})


@pytest.fixture
def profile_with_sister_nadee() -> UserProfile:
    return UserProfile(user=Sender(name="Ruwan"), recipients={"sister": Recipient(relation="sister", name="Nadee")})


def test_every_profile_field_has_a_mapping_with_a_role():
    m = get_profile_mapping()
    assert leaf_fields() == set(m.fields)
    assert all(spec.roles for spec in m.fields.values())
    assert set(m.sender_fields) == set(Sender.model_fields)


def test_mapping_values_follow_the_guide():
    m = get_profile_mapping()
    assert m.fields["allergies"].attribute == "allergens"
    assert {"filter", "safety"} <= set(m.fields["allergies"].roles)
    assert m.fields["aliases"].roles == ["recall_lookup"]
    assert ("likes", "dislikes") in m.opposite_pairs
    assert ("favourite_colours", "disliked_colours") in m.opposite_pairs
    assert set(m.related_topics["cakes_bakery"]) == {"chocolates_sweets", "fruit_veg"}
    assert set(m.topics) == set(get_taxonomy().families) | {"hobby", "colour", "style", "brand", "general"}
    assert set(m.shared_food_families) == {
        "cakes_bakery", "chocolates_sweets", "food_restaurant", "grocery", "hampers_combos", "fruit_veg"}
    assert set(m.taste_fields) == {"likes", "dislikes", "interests", "favourite_brands", "style", "flavours",
                                   "flower_preferences", "notes"}
    assert {"allergies", "household_allergies", "dietary", "health_flags", "pets"} <= set(m.safety_fields)


def test_unknown_profile_key_is_rejected():
    with pytest.raises(ValidationError):
        Recipient.model_validate({"relation": "wife", "religion": "x"})


def test_health_flags_only_the_fixed_list():
    Recipient.model_validate({"relation": "father", "safety": {"health_flags": [fact("diabetic").model_dump()]}})
    with pytest.raises(ValidationError):
        Recipient.model_validate({"relation": "father", "safety": {"health_flags": [fact("asthma").model_dump()]}})


def test_recipient_key_adds_name_on_collision(profile_with_sister_nadee):
    assert recipient_key(profile_with_sister_nadee, "sister", "Ama") == "sister_ama"
    assert recipient_key(profile_with_sister_nadee, "sister", "Nadee") == "sister"
    assert recipient_key(profile_with_sister_nadee, "brother", None) == "brother"
    assert recipient_key(profile_with_sister_nadee, "Mother-in-law", None) == "mother_in_law"


def test_missing_or_corrupt_file_loads_empty(tmp_path):
    p = tmp_path / "p.json"
    assert ProfileStore(p).load() == {}
    p.write_text("{not json")
    assert ProfileStore(p).load() == {}


def test_update_after_corrupt_file_keeps_a_backup(tmp_path, base_profile):
    p = tmp_path / "p.json"
    p.write_text("{not json")
    store = ProfileStore(p)
    store.update("u1", lambda prof: prof.recipients.update(base_profile.recipients))
    assert (tmp_path / "p.json.corrupt").read_text() == "{not json"
    assert "wife" in store.get("u1").recipients


def test_one_bad_user_does_not_hide_the_others(tmp_path, base_profile):
    p = tmp_path / "p.json"
    ProfileStore(p).replace_all({"u1": base_profile})
    import json
    data = json.loads(p.read_text())
    data["u2"] = {"user": {}, "recipients": {"x": {"relation": "x", "bogus": 1}}}
    p.write_text(json.dumps(data))
    assert set(ProfileStore(p).load()) == {"u1"}


def test_parallel_updates_keep_both_facts(tmp_path, base_profile):
    store = ProfileStore(tmp_path / "p.json")
    store.replace_all({"u1": base_profile})

    def add(v: str) -> None:
        store.update("u1", lambda p: p.recipients["wife"].taste.likes.append(fact(v)))

    ts = [threading.Thread(target=add, args=(v,)) for v in ("dark chocolate", "orchids", "coffee", "jazz music")]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert {f.value for f in store.get("u1").recipients["wife"].taste.likes} == {
        "dark chocolate", "orchids", "coffee", "jazz music"}


def test_a_bad_user_is_kept_on_the_next_write_and_never_overwritten(tmp_path, base_profile):
    # final review I2: a user that fails to load must not vanish (or lose their allergies) on the next write
    import json
    p = tmp_path / "p.json"
    ProfileStore(p).replace_all({"u1": base_profile})
    data = json.loads(p.read_text())
    bad = {"user": {}, "recipients": {"x": {"relation": "x", "bogus": 1}}}
    data["u2"] = bad
    p.write_text(json.dumps(data))
    store = ProfileStore(p)
    store.update("u1", lambda prof: prof.recipients["wife"].aliases.append("nimali"))
    assert json.loads(p.read_text())["u2"] == bad
    with pytest.raises(ProfileUnreadable):
        store.update("u2", lambda prof: None)
    assert json.loads(p.read_text())["u2"] == bad
