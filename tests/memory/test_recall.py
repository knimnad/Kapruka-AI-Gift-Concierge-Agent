"""Hybrid Recall (CLAUDE.md §6): exact recipient lookup, topic-first taste facts, similarity fill, budgets."""
from __future__ import annotations

from datetime import date, datetime

import numpy as np
import pytest

from concierge.memory.fact_embeddings import FactEmbeddingCache
from concierge.memory.recall import Recall, detect_topics, match_recipients
from concierge.memory.semantic import (Fact, Fit, Logistics, ProfileStore, Recipient, Safety, Sender, Taste,
                                       UserProfile)
from concierge.memory.short_term import ShortTermMemory, ShownProduct, Turn

D = date(2026, 1, 1)


def F(v: str, topic: str | None = None, **kw) -> Fact:
    return Fact(value=v, source="seed", added_at=D, last_confirmed=kw.pop("confirmed", D), topic=topic, **kw)


class DictEmbed:
    """Unit vectors: texts listed in `same` share a direction; every other text gets its own new direction."""

    def __init__(self, same: dict[str, str] | None = None, dim: int = 128) -> None:
        self.same = same or {}
        self.dirs: dict[str, int] = {}
        self.dim = dim

    def __call__(self, texts: list[str], kind: str) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            key = self.same.get(t, t)
            out[i, self.dirs.setdefault(key, len(self.dirs))] = 1.0
        return out


MANY_TASTE = Taste(
    likes=[F("dark chocolate", "chocolates_sweets"), F("pink roses", "flowers_plants"), F("jazz music", "hobby"),
           F("scented candles", "home_lifestyle"), F("silver jewellery", "jewellery_watches")],
    dislikes=[F("red roses", "flowers_plants"), F("loud gadgets", "electronics"), F("very sweet desserts", "cakes_bakery")],
    interests=[F("gardening", "hobby"), F("yoga", "hobby"), F("baking at home", "hobby"), F("English novels", "books_stationery")],
    favourite_brands=[F("Lindt chocolates", "brand"), F("Casio watches", "brand")],
    style=[F("elegant and simple", "style")],
    flavours=[F("salted caramel", "chocolates_sweets")],
    notes=[F("prefers small gifts", "general")])


@pytest.fixture
def profile() -> UserProfile:
    wife = Recipient(relation="wife", name="Nimali", aliases=["wife", "my wife", "nimali"],
                     safety=Safety(allergies=[F("nuts", severity="severe")]),
                     fit=Fit(sizes={"clothing": F("M", confirmed=date(2026, 11, 1))}),
                     taste=MANY_TASTE, logistics=Logistics(district=F("Colombo")))
    mother = Recipient(relation="mother", name="Sumana", aliases=["amma", "ammi", "mother"],
                       safety=Safety(pets=[F("cat")]), taste=Taste(likes=[F("orchids", "flowers_plants")]),
                       logistics=Logistics(district=F("Kandy")))
    son = Recipient(relation="son", name="Sahan", aliases=["son", "putha"], age_group="kids",
                    safety=Safety(household_allergies=[F("dairy", member="son", severity="mild")]),
                    fit=Fit(sizes={"kids": F("7-8Y", confirmed=date(2026, 3, 1))}),
                    logistics=Logistics(district=F("Colombo")))
    return UserProfile(user=Sender(name="Kasun"), recipients={"wife": wife, "mother": mother, "son": son})


@pytest.fixture
def env(tmp_path, profile, settings):
    def make(embed=None, **recall_overrides):
        embed = embed or DictEmbed()
        store = ProfileStore(tmp_path / "p.json")
        store.replace_all({"u1": profile})
        cache = FactEmbeddingCache(tmp_path / "c.json", model="m", template="{value}", embed_fn=embed)
        cache.sync(store.load())
        s = settings.model_copy(update={"recall": settings.recall.model_copy(update=recall_overrides)})
        st = ShortTermMemory("s1", sessions_dir=tmp_path, max_turns=10)
        return Recall(store, cache, embed_fn=embed, settings=s, today_fn=lambda: date(2026, 12, 9)), st
    return make


def soft_values(res) -> dict[str, str]:
    return {f.value: f.how for f in res.recalled_soft}


def test_allergies_loaded_when_message_does_not_mention_them(env):
    recall, st = env()
    res = recall.run("u1", "find a birthday cake for my wife", st)
    assert res.recipients == ["wife"] and not res.summary_mode
    assert [a["value"] for a in res.recalled_structured["wife"]["safety"]["allergies"]] == ["nuts"]
    assert any(u.field == "allergies" and u.how == "exact" for u in res.used_facts)


def test_recipient_found_by_alias(profile):
    assert match_recipients("pink flowers for amma", profile) == ["mother"]


@pytest.mark.parametrize("msg", ["gift for my grandmother this season", "a gift for Sonali", "my grandson"])
def test_whole_word_matching(profile, msg):
    assert match_recipients(msg, profile) == []


def test_two_recipients_both_loaded(env):
    recall, st = env()
    res = recall.run("u1", "a cake for my wife and my son", st)
    assert res.recipients == ["wife", "son"]
    assert set(res.recalled_structured) == {"wife", "son"}


def test_falls_back_to_last_recipient_in_short_term(env):
    recall, st = env()
    st.add_turn(Turn(user="cake for my wife", assistant="here", recipients=["wife"], at=datetime(2026, 12, 9)))
    assert recall.run("u1", "make it cheaper", st).recipients == ["wife"]


def test_no_recipient_gives_safety_summary_of_everyone(env):
    recall, st = env()
    res = recall.run("u1", "what gifts are popular?", st)
    assert res.summary_mode and res.recipients == []
    s = res.recalled_structured
    assert set(s) == {"wife", "mother", "son"}
    assert [a["value"] for a in s["wife"]["allergies"]] == ["nuts"]
    assert [p["value"] for p in s["mother"]["pets"]] == ["cat"]
    assert [h["value"] for h in s["son"]["household_allergies"]] == ["dairy"]
    assert s["mother"]["district"] == "Kandy"


def test_topic_first_loads_dark_chocolate_below_min_score(env):
    recall, st = env()  # DictEmbed: every fact is orthogonal to the message → cosine 0 < recall_min_score
    res = recall.run("u1", "find a birthday cake for my wife", st)
    soft = soft_values(res)
    assert soft.get("dark chocolate") == "topic"  # chocolates_sweets is related to cakes_bakery
    assert soft.get("very sweet desserts") == "topic"
    assert "jazz music" not in soft


def test_small_profiles_load_all_taste_facts(env):
    recall, st = env()
    res = recall.run("u1", "flowers for amma", st)
    assert soft_values(res) == {"orchids": "all"}


def test_similarity_fill_respects_top_k_and_min_score(env):
    msg = "something with music for my wife"
    recall, st = env(DictEmbed(same={msg: "jazz music"}), recall_top_k=1, recall_min_score=0.5)
    res = recall.run("u1", msg, st)
    sim = [f for f in res.recalled_soft if f.how == "similarity"]
    assert [(f.value, round(f.score, 2)) for f in sim] == [("jazz music", 1.0)]


def test_safety_never_cut_by_budget(env):
    recall, st = env(token_budget=10)
    res = recall.run("u1", "find a birthday cake for my wife", st)
    assert [a["value"] for a in res.recalled_structured["wife"]["safety"]["allergies"]] == ["nuts"]
    assert res.recalled_soft == []


def test_short_term_uses_its_share_of_the_budget(env):
    from concierge.memory.tokens import count_tokens
    recall, st = env(token_budget=200)
    for i in range(6):
        st.add_turn(Turn(user=f"turn {i} " + "word " * 30, assistant="ok " * 10, at=datetime(2026, 12, 9)))
    res = recall.run("u1", "hello", st)
    used = sum(count_tokens(t.user) + count_tokens(t.assistant) for t in res.recalled_st)
    assert 0 < used <= 200 * recall.settings.recall.st_share


def test_last_shown_families_add_topics():
    topics = detect_topics("make it cheaper", ["flowers_plants"])
    assert {"flowers_plants", "colour"} <= topics
    assert detect_topics("a cake please", []) >= {"cakes_bakery", "chocolates_sweets", "fruit_veg"}


def test_stale_kids_size_is_flagged(env):
    recall, st = env()
    res = recall.run("u1", "a t-shirt for my son", st)
    assert [(f.recipient, f.field, f.value) for f in res.stale_facts] == [("son", "sizes", "7-8Y")]
    res2 = recall.run("u1", "a dress for my wife", st)  # adult size confirmed last month: not stale
    assert res2.stale_facts == []


def test_unknown_user_gives_empty_result(env):
    recall, st = env()
    res = recall.run("nobody", "cake for my wife", st)
    assert res.recipients == [] and res.recalled_structured == {} and res.recalled_soft == []


@pytest.mark.parametrize("use_prefix,kind", [(True, "query"), (False, "passage")])
def test_recall_query_kind_follows_use_query_prefix(env, use_prefix, kind):
    kinds: list[str] = []
    base = DictEmbed()

    def spy(texts, k):
        kinds.append(k)
        return base(texts, k)
    recall, st = env(spy, use_query_prefix=use_prefix)
    kinds.clear()
    recall.run("u1", "something with music for my wife", st)
    assert kinds == [kind]
