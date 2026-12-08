"""Distill (CLAUDE.md §6): trigger check, extraction contract, and add / overwrite / skip with safety rules."""
from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from concierge.ingest.rules_config import get_profile_mapping
from concierge.llm.prompts import REGISTRY
from concierge.memory.distill import (DistillOutput, Distiller, ExtractedFact, apply_fact, extract_facts,
                                      should_distill)
from concierge.memory.fact_embeddings import FactEmbeddingCache
from concierge.memory.semantic import (Fact, Logistics, ProfileStore, Recipient, Safety, Sender, Taste,
                                       UserProfile)
from concierge.memory.short_term import ShownProduct

TODAY = date(2026, 12, 9)
OLD = date(2026, 1, 1)


def F(v: str, topic: str | None = None, **kw) -> Fact:
    return Fact(value=v, source="seed", added_at=OLD, last_confirmed=OLD, topic=topic, **kw)


class DictEmbed:
    def __init__(self, same: dict[str, str] | None = None, dim: int = 64) -> None:
        self.same, self.dirs, self.dim = same or {}, {}, dim

    def __call__(self, texts: list[str], kind: str) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            out[i, self.dirs.setdefault(self.same.get(t, t), len(self.dirs))] = 1.0
        return out


@pytest.fixture
def profile() -> UserProfile:
    wife = Recipient(relation="wife", name="Nimali", aliases=["wife", "nimali"],
                     safety=Safety(allergies=[F("nuts", severity="mild")]),
                     taste=Taste(likes=[F("roses", "flowers_plants"), F("dark chocolate", "chocolates_sweets")]),
                     logistics=Logistics(district=F("Colombo")))
    mother = Recipient(relation="mother", name="Sumana", aliases=["amma", "mother"])
    return UserProfile(user=Sender(name="Kasun"), recipients={"wife": wife, "mother": mother})


def apply(profile, fact: ExtractedFact, message: str, embed=None, shown=(), catalog_ids=frozenset()):
    return apply_fact(profile, fact, message=message, shown=list(shown), today=TODAY,
                      embed_fn=embed or DictEmbed(), catalog_ids=set(catalog_ids))


def X(recipient: str, field: str, value: str, **kw) -> ExtractedFact:
    return ExtractedFact(recipient=recipient, field=field, value=value, **kw)


@pytest.mark.parametrize("msg,intents,matched,ok", [
    ("hi", None, [], False),
    ("Thank you so much!", None, [], False),
    ("ok", ["direct"], [], False),
    ("how are you doing today my friend?", ["direct"], [], False),
    ("my wife is allergic to nuts", ["preference_update"], ["wife"], True),
    ("find a cake for my wife this sunday", ["catalog_search"], ["wife"], True),
])
def test_trigger_skips_greetings_thanks_short_and_direct_without_recipient(msg, intents, matched, ok):
    assert should_distill(msg, intents, matched)[0] is ok


def test_new_taste_fact_added_with_topic(profile):
    ch = apply(profile, X("wife", "likes", "orchids"), "she loves orchids")
    assert ch.action == "new"
    f = profile.recipients["wife"].taste.likes[-1]
    assert (f.value, f.topic, f.source) == ("orchids", "flowers_plants", "user_stated")
    assert f.topic in get_profile_mapping().topics


def test_taste_fact_without_known_topic_gets_general(profile):
    apply(profile, X("wife", "notes", "prefers handmade things", topic="nonsense"), "she prefers handmade things")
    assert profile.recipients["wife"].taste.notes[-1].topic == "general"


def test_duplicate_taste_fact_by_cosine(profile):
    emb = DictEmbed(same={"dark chocolates": "dark chocolate"})
    ch = apply(profile, X("wife", "likes", "dark chocolates"), "she likes dark chocolates", embed=emb)
    assert ch.action == "duplicate"
    assert [f.value for f in profile.recipients["wife"].taste.likes] == ["roses", "dark chocolate"]


def test_negation_moves_roses_from_likes_to_dislikes(profile):
    ch = apply(profile, X("wife", "dislikes", "roses"), "she doesn't like roses any more")
    t = profile.recipients["wife"].taste
    assert ch.action == "update"
    assert "roses" not in [f.value for f in t.likes] and [f.value for f in t.dislikes] == ["roses"]


def test_ambiguous_single_word_rejected(profile):
    assert apply(profile, X("wife", "likes", "apple"), "she likes apple").action == "rejected"
    ch = apply(profile, X("wife", "likes", "Apple gadgets (iPhone, AirPods)"), "she likes apple gadgets")
    assert ch.action == "new"


def test_structured_synonym_is_duplicate_and_refreshes_last_confirmed(profile):
    ch = apply(profile, X("wife", "allergies", "peanuts", severity="mild"), "she is allergic to peanuts")
    a = profile.recipients["wife"].safety.allergies
    assert ch.action == "duplicate" and len(a) == 1 and a[0].last_confirmed == TODAY


def test_single_value_field_is_updated(profile):
    ch = apply(profile, X("wife", "district", "Kandy"), "she moved to Kandy")
    assert (ch.action, ch.old, ch.new) == ("update", "Colombo", "Kandy")
    assert profile.recipients["wife"].logistics.district.value == "Kandy"


def test_inferred_safety_fact_rejected(profile):
    ch = apply(profile, X("mother", "allergies", "nuts"), "she loved the cake")
    assert ch.action == "rejected" and profile.recipients["mother"].safety.allergies == []


def test_severity_only_goes_up(profile):
    a = profile.recipients["wife"].safety.allergies
    assert apply(profile, X("wife", "allergies", "nuts", severity="severe"),
                 "her nut allergy is severe").action == "update"
    assert a[0].severity == "severe"
    apply(profile, X("wife", "allergies", "nuts", severity="mild"), "her nut allergy is mild now")
    assert a[0].severity == "severe"


def test_safety_fact_removed_only_on_explicit_remove(profile):
    a = profile.recipients["wife"].safety.allergies
    apply(profile, X("wife", "allergies", "dairy"), "she is also allergic to milk")  # add never removes
    assert [f.value for f in a] == ["nuts", "dairy"]
    ch = apply(profile, X("wife", "allergies", "nuts", action="remove"), "she's not allergic to nuts any more")
    assert ch.action == "removed" and [f.value for f in a] == ["dairy"]


def test_remove_without_user_statement_is_rejected(profile):
    ch = apply(profile, X("wife", "allergies", "nuts", action="remove"), "thanks for the cake ideas")
    assert ch.action == "rejected" and [f.value for f in profile.recipients["wife"].safety.allergies] == ["nuts"]


def test_new_alias_added(profile):
    ch = apply(profile, X("mother", "aliases", "Ammi"), "send it to ammi")
    assert ch.action == "new" and "ammi" in profile.recipients["mother"].aliases
    assert apply(profile, X("mother", "aliases", "amma"), "amma").action == "duplicate"


def test_new_person_creates_recipient(profile):
    ch = apply(profile, X("sister", "dietary", "vegan", name="Ama"), "my sister Ama is vegan")
    assert ch.action == "new" and ch.recipient == "sister"
    r = profile.recipients["sister"]
    assert r.name == "Ama" and [f.value for f in r.safety.dietary] == ["vegan"]
    ch2 = apply(profile, X("sister", "dietary", "vegetarian", name="Nadee"), "my other sister Nadee is vegetarian")
    assert ch2.recipient == "sister_nadee"


def test_recipient_found_by_alias(profile):
    ch = apply(profile, X("amma", "likes", "white orchids"), "amma likes white orchids")
    assert ch.recipient == "mother"


def test_past_gift_needs_shown_and_catalog_id(profile):
    shown = [ShownProduct(id="cake1", name="Opera Cake", family="cakes_bakery")]
    bad = apply(profile, X("wife", "past_gifts", "loved", product_id="zzz"), "I'll take it", shown=shown,
                catalog_ids={"cake1", "zzz"})
    assert bad.action == "rejected"
    ok = apply(profile, X("wife", "past_gifts", "unknown", product_id="cake1", key="birthday"), "I'll take the cake",
               shown=shown, catalog_ids={"cake1"})
    g = profile.recipients["wife"].past_gifts[-1]
    assert ok.action == "new" and (g.product_id, g.name, g.occasion, g.date) == ("cake1", "Opera Cake", "birthday", TODAY)


def test_household_allergy_keeps_member(profile):
    apply(profile, X("wife", "household_allergies", "nuts", member="son", severity="severe"),
          "our son is allergic to nuts")
    f = profile.recipients["wife"].safety.household_allergies[0]
    assert (f.value, f.member, f.severity) == ("nuts", "son", "severe")


def test_unknown_field_rejected(profile):
    assert apply(profile, X("wife", "religion", "x"), "x").action == "rejected"
    assert "religion" not in profile.recipients["wife"].model_dump()


def test_run_writes_profile_and_cache_atomically(tmp_path, profile):
    store = ProfileStore(tmp_path / "p.json")
    store.replace_all({"u1": profile})
    emb = DictEmbed()
    cache = FactEmbeddingCache(tmp_path / "c.json", model="m", template="{value}", embed_fn=emb)
    out = DistillOutput(facts=[X("wife", "likes", "jasmine tea")])
    d = Distiller(store, cache, embed_fn=emb, chat_json_fn=lambda *a, **k: out, today_fn=lambda: TODAY,
                  catalog_ids=set())
    changes = d.run("u1", "she really likes jasmine tea", "Noted!", [], ["preference_update"], ["wife"])
    assert [c.action for c in changes] == ["new"]
    assert "jasmine tea" in [f.value for f in ProfileStore(tmp_path / "p.json").get("u1").recipients["wife"].taste.likes]
    assert "jasmine tea" in [f.text for f in FactEmbeddingCache(tmp_path / "c.json", model="m", template="{value}",
                                                                 embed_fn=emb).facts_for("u1", "wife")]


def test_run_survives_llm_failure(tmp_path, profile):
    from concierge.llm.client import LLMJSONError
    store = ProfileStore(tmp_path / "p.json")
    store.replace_all({"u1": profile})

    def boom(*a, **k):
        raise LLMJSONError("bad", "raw", "err")
    d = Distiller(store, FactEmbeddingCache(tmp_path / "c.json", model="m", embed_fn=DictEmbed()),
                  embed_fn=DictEmbed(), chat_json_fn=boom, catalog_ids=set())
    assert d.run("u1", "my wife likes jasmine tea", "ok", [], None, ["wife"]) == []


def test_extract_facts_sends_message_answer_and_shown(profile):
    seen = {}

    def fake(messages, schema, **kw):
        seen["messages"], seen["name"] = messages, kw.get("name")
        return DistillOutput(facts=[])
    extract_facts("my wife likes tea", "Noted", profile, [ShownProduct(id="p1", name="Tea box")], chat_json_fn=fake)
    body = seen["messages"][-1]["content"]
    assert seen["name"] == "distill_facts"
    assert "my wife likes tea" in body and "p1" in body and "Nimali" in body


def test_prompt_lists_every_allowed_field():
    text = REGISTRY["kapruka-distill-facts"].text
    m = get_profile_mapping()
    from concierge.memory.distill import render_prompt
    rendered = render_prompt(text)
    for field in [*m.fields, "past_gifts"]:
        assert field in rendered
    low = rendered.lower()
    assert "one-time" in low and "never infer" in low and "dislikes" in low


def test_birth_year_and_age_group_are_saved_with_an_allergy(tmp_path, profile):
    # final review C4: birth_year / age_group sit in the safety group but live on the recipient
    store = ProfileStore(tmp_path / "p.json")
    store.replace_all({"u1": profile})
    emb = DictEmbed()
    out = DistillOutput(facts=[X("mother", "birth_year", "1958"), X("mother", "age_group", "senior"),
                               X("mother", "allergies", "nuts", severity="severe")])
    d = Distiller(store, FactEmbeddingCache(tmp_path / "c.json", model="m", embed_fn=emb), embed_fn=emb,
                  chat_json_fn=lambda *a, **k: out, today_fn=lambda: TODAY, catalog_ids=set())
    changes = d.run("u1", "amma was born in 1958, she is a senior now and has a severe nut allergy", "Noted.",
                    [], ["preference_update"], ["mother"])
    assert [c.action for c in changes] == ["new", "new", "new"]
    mother = store.get("u1").recipients["mother"]
    assert mother.birth_year == 1958 and mother.age_group == "senior"
    assert [f.value for f in mother.safety.allergies] == ["nuts"]


def test_one_failing_fact_does_not_drop_the_others(tmp_path, profile, monkeypatch):
    import concierge.memory.distill as distill
    real = distill._dispatch

    def flaky(rec, key, group, fact, value, **ctx):
        if fact.field == "likes":
            raise RuntimeError("boom")
        return real(rec, key, group, fact, value, **ctx)
    monkeypatch.setattr(distill, "_dispatch", flaky)
    store = ProfileStore(tmp_path / "p.json")
    store.replace_all({"u1": profile})
    emb = DictEmbed()
    out = DistillOutput(facts=[X("mother", "likes", "jasmine tea"), X("mother", "allergies", "dairy")])
    d = Distiller(store, FactEmbeddingCache(tmp_path / "c.json", model="m", embed_fn=emb), embed_fn=emb,
                  chat_json_fn=lambda *a, **k: out, today_fn=lambda: TODAY, catalog_ids=set())
    changes = d.run("u1", "amma likes jasmine tea and is allergic to milk", "Noted.", [], None, ["mother"])
    assert [c.action for c in changes] == ["rejected", "new"]
    assert [f.value for f in store.get("u1").recipients["mother"].safety.allergies] == ["dairy"]


def test_safety_remove_needs_a_change_cue_in_the_message(profile):
    # final review I4: a mislabelled "remove" must not delete an allergy the user just restated
    ch = apply(profile, X("wife", "allergies", "nuts", action="remove"), "Is this nut-free? My wife has a nut allergy")
    assert ch.action == "rejected"
    assert [f.value for f in profile.recipients["wife"].safety.allergies] == ["nuts"]


def test_pollen_sensitivity_is_saved_when_the_user_says_pollen(profile):
    ch = apply(profile, X("mother", "pollen_or_fragrance_sensitive", "true"), "amma gets hay fever from pollen")
    assert ch.action == "new" and profile.recipients["mother"].safety.pollen_or_fragrance_sensitive is True
    ch = apply(profile, X("wife", "pollen_or_fragrance_sensitive", "true"), "she loved the flowers")
    assert ch.action == "rejected"


def test_run_for_an_unreadable_profile_changes_nothing_and_does_not_crash(tmp_path, profile):
    import json
    p = tmp_path / "p.json"
    ProfileStore(p).replace_all({"u1": profile})
    data = json.loads(p.read_text())
    data["u2"] = {"user": {}, "recipients": {"x": {"relation": "x", "bogus": 1}}}
    p.write_text(json.dumps(data))
    emb = DictEmbed()
    out = DistillOutput(facts=[X("wife", "allergies", "nuts")])
    d = Distiller(ProfileStore(p), FactEmbeddingCache(tmp_path / "c.json", model="m", embed_fn=emb), embed_fn=emb,
                  chat_json_fn=lambda *a, **k: out, today_fn=lambda: TODAY, catalog_ids=set())
    assert d.run("u2", "my wife is allergic to nuts", "Noted.", [], None, ["wife"]) == []
    assert json.loads(p.read_text())["u2"] == data["u2"]
