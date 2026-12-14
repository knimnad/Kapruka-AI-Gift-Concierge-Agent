"""TurnConstraints → Qdrant filter, and the multimodal hybrid search (design §5.8, §8 user decision 2026-12-09).

Built on a :memory: collection with fake embedders; the filters are the point of these tests, not the ranking.
"""
from __future__ import annotations

import hashlib
import uuid

import numpy as np
import pytest
from qdrant_client import QdrantClient, models

from concierge.ingest.indexer import Embedders, build_index
from concierge.ingest.taxonomy import category_prefixes
from concierge.llm.client import SparseVec
from concierge.memory.long_term import IndexOutOfDate, build_filter, search_catalog, search_faq
from concierge.memory.vector_store import CATALOG
from concierge.state import TurnConstraints

SHARED = ["cakes_bakery", "chocolates_sweets", "food_restaurant", "grocery", "hampers_combos", "fruit_veg"]


def _vec(text: str, dim: int) -> np.ndarray:
    v = np.frombuffer(hashlib.sha256(text.encode()).digest()[: dim * 4], dtype=np.uint32).astype(np.float32) + 1.0
    return v / np.linalg.norm(v)


class Calls:
    def __init__(self):
        self.text = self.image_text = self.sparse = 0


def fake_embedders(calls: Calls | None = None) -> Embedders:
    calls = calls or Calls()

    def text(texts, kind):
        calls.text += 1
        return np.stack([_vec(t, 8) for t in texts])

    def image_text(texts):
        calls.image_text += 1
        return np.stack([_vec("img" + t, 4) for t in texts])

    def sparse(texts, kind):
        calls.sparse += 1
        out = []
        for t in texts:
            idx = sorted({int(hashlib.md5(w.encode()).hexdigest(), 16) % 997 for w in t.lower().split()})
            out.append(SparseVec(indices=idx, values=[1.0] * len(idx)))
        return out

    return Embedders(text=text, image=lambda paths: np.stack([_vec(str(p), 4) for p in paths]), sparse=sparse,
                     text_dim=8, image_dim=4, text_model="fake-text", image_model="fake-clip",
                     sparse_model="fake-bm25", image_text=image_text)


def make(pid: str, family: str = "toys_kids", path=("Toys",), **kw) -> dict:
    food = family in SHARED or family == "beauty_fragrance"
    p = {"id": pid, "name": f"gift {pid}", "description": "a lovely gift", "family": family,
         "category_path": list(path), "category_prefixes": category_prefixes(list(path)),
         "allergens": ["unknown"] if food else [], "may_contain_allergens": [], "dietary": [],
         "ingredient_flags": [], "toxic_to_pets": [], "fragrant": None, "flower_types": [], "colours": [],
         "age_restricted": False, "availability": "in_stock", "price_lkr": 3000.0,
         "ingredients_verified": not food, "same_day_available": False, "image_paths": [],
         "recipient_fit": {"gender": ["any"], "age_group": ["any"], "relations": ["any"]},
         "tag_source": {"allergens": "default" if food else "not_applicable"},
         "contains_food": family in SHARED}
    p.update(kw)
    return p


PRODUCTS = [
    make("cake_nuts", "cakes_bakery", ("Cakes",), allergens=["nuts", "dairy"], ingredients_verified=True,
         tag_source={"allergens": "rules"}),
    make("cake_verified", "cakes_bakery", ("Cakes",), allergens=["gluten"], ingredients_verified=True,
         tag_source={"allergens": "rules"}),
    make("cake_unknown", "cakes_bakery", ("Cakes",)),
    make("choc_may_nuts", "chocolates_sweets", ("Chocolates",), allergens=["dairy", "unknown"],
         may_contain_allergens=["nuts"]),
    make("perfume", "beauty_fragrance", ("Perfumes",), fragrant=True),
    make("teddy", "toys_kids", ("Toys", "Soft Toys")),
    make("wine", "wine_spirits", ("Wine And Spirits",), age_restricted=True, ingredient_flags=["alcohol"],
         allergens=[], ingredients_verified=True),
    make("lilies", "flowers_plants", ("Flowers",), toxic_to_pets=["cat"], fragrant=True, flower_types=["lilies"]),
    make("roses", "flowers_plants", ("Flowers",), flower_types=["roses"], colours=["red"]),
    make("cake_sugar_free", "cakes_bakery", ("Cakes",), dietary=["sugar_free"]),
    make("watch", "jewellery_watches", ("Jewellery", "Watches"), price_lkr=50000.0),
    make("cake_sold_out", "cakes_bakery", ("Cakes",), availability="out_of_stock", allergens=["gluten"],
         ingredients_verified=True, tag_source={"allergens": "rules"}),
    make("hilton_gateau", "cakes_bakery", ("Cakes", "Hilton Cakes", "Gateaux"), allergens=["eggs"],
         ingredients_verified=True, tag_source={"allergens": "rules"}),
    make("roses_ferrero", "flowers_plants", ("Flowers",), allergens=["nuts", "unknown"], ingredients_verified=False,
         contains_food=True, tag_source={"allergens": "rules"}),
    make("milk_powder", "health_wellness", ("Pharmacy",), allergens=["dairy", "unknown"], ingredients_verified=False,
         contains_food=True, tag_source={"allergens": "rules"}),
    make("strawberry_cake", "cakes_bakery", ("Cakes",), name="Strawberry Delight Cake", allergens=["gluten"],
         ingredients=["cake flour", "strawberry"], ingredients_verified=True, tag_source={"allergens": "rules"}),
]
FAQ_PAGES = [{"url": "https://www.kapruka.com/shop/faq", "title": "FAQ",
              "markdown": "# Payments\n\nCash on delivery is available in Colombo."}]
ALL = {p["id"] for p in PRODUCTS}


@pytest.fixture(scope="module")
def client():
    c = QdrantClient(location=":memory:")
    build_index(c, PRODUCTS, FAQ_PAGES, fake_embedders())
    yield c
    c.close()


def ids(client, constraints: TurnConstraints | None = None, **kw) -> list[str]:
    hits = search_catalog("lovely gift", constraints or TurnConstraints(in_stock_only=False), top_k=50,
                          client=client, emb=kw.pop("emb", fake_embedders()), manifest={}, **kw)
    return [h.id for h in hits]


def test_named_allergen_is_excluded(client):
    got = set(ids(client, TurnConstraints(exclude_allergens=["nuts"], in_stock_only=False)))
    assert "cake_nuts" not in got
    assert {"cake_verified", "teddy", "roses"} <= got


def test_unknown_is_not_excluded_but_flagged_unverified(client):
    hits = search_catalog("lovely gift", TurnConstraints(exclude_allergens=["nuts"]), top_k=50, client=client,
                          emb=fake_embedders(), manifest={})
    by_id = {h.id: h for h in hits}
    assert "cake_unknown" in by_id
    assert by_id["cake_unknown"].ingredients_verified is False
    assert by_id["cake_verified"].ingredients_verified is True


def test_strict_allergy_excludes_may_contain(client):
    got = set(ids(client, TurnConstraints(exclude_allergens=["nuts"], exclude_allergens_strict=["nuts"])))
    assert "choc_may_nuts" not in got and "cake_nuts" not in got
    assert "cake_unknown" in got


def test_mild_allergy_keeps_may_contain(client):
    got = set(ids(client, TurnConstraints(exclude_allergens=["nuts"])))
    assert "choc_may_nuts" in got


def test_household_allergy_only_on_shared_food(client):
    got = set(ids(client, TurnConstraints(household_exclude_allergens=["nuts"])))
    assert "choc_may_nuts" not in got and "cake_nuts" not in got
    assert {"perfume", "cake_verified", "cake_unknown", "teddy"} <= got


def test_point_without_allergens_field_is_not_returned_for_allergy_search():
    c = QdrantClient(location=":memory:")
    emb = fake_embedders()
    build_index(c, PRODUCTS[:2], FAQ_PAGES, emb)
    raw_id = str(uuid.uuid5(uuid.NAMESPACE_URL, "raw"))
    c.upsert(CATALOG, [models.PointStruct(
        id=raw_id, vector={"text": _vec("raw", 8).tolist(),
                           "sparse": models.SparseVector(indices=[1], values=[1.0])},
        payload={"id": "raw", "name": "untagged", "family": "cakes_bakery", "availability": "in_stock"})])
    hits = search_catalog("lovely gift", TurnConstraints(exclude_allergens=["nuts"]), top_k=50, client=c, emb=emb,
                          manifest={})
    assert "raw" not in {h.id for h in hits}
    assert "raw" in {h.id for h in search_catalog("lovely gift", TurnConstraints(), top_k=50, client=c, emb=emb,
                                                  manifest={})}


def test_category_prefix_filter_every_level(client):
    for level in ("Cakes", "Cakes > Hilton Cakes", "Cakes > Hilton Cakes > Gateaux"):
        got = set(ids(client, TurnConstraints(kapruka_category=level, in_stock_only=False)))
        assert "hilton_gateau" in got, level
        assert "teddy" not in got
    assert set(ids(client, TurnConstraints(kapruka_category="Cakes > Hilton Cakes"))) == {"hilton_gateau"}


def test_age_restricted_hidden_unless_allowed(client):
    assert "wine" not in ids(client, TurnConstraints())
    assert "wine" in ids(client, TurnConstraints(allow_age_restricted=True))


def test_budget_and_stock_filters(client):
    got = set(ids(client, TurnConstraints(budget_max_lkr=10000)))
    assert "watch" not in got and "cake_sold_out" not in got
    assert "cake_sold_out" in ids(client, TurnConstraints(in_stock_only=False))


def test_cat_owner_excludes_lilies(client):
    got = set(ids(client, TurnConstraints(exclude_toxic_to_pets=["cat"])))
    assert "lilies" not in got and "roses" in got


def test_diabetic_requires_sugar_free(client):
    got = set(ids(client, TurnConstraints(dietary=["sugar_free"])))
    assert "cake_sugar_free" in got
    assert not {"cake_unknown", "cake_verified", "choc_may_nuts"} & got
    assert {"teddy", "roses"} <= got          # non-food products are not food, so the diet does not apply


def test_verified_first_when_allergy_constraints(client):
    hits = search_catalog("lovely gift", TurnConstraints(exclude_allergens=["nuts"]), top_k=50, client=client,
                          emb=fake_embedders(), manifest={})
    flags = [h.ingredients_verified for h in hits]
    assert flags == sorted(flags, reverse=True)
    assert True in flags and False in flags


def test_text_only_branch_switch(client):
    calls = Calls()
    hits = search_catalog("lovely gift", TurnConstraints(), top_k=50, client=client, emb=fake_embedders(calls),
                          manifest={}, branches={"text": True, "image": False, "sparse": False})
    assert hits and calls.text == 1 and calls.image_text == 0 and calls.sparse == 0
    calls2 = Calls()
    search_catalog("lovely gift", TurnConstraints(), top_k=50, client=client, emb=fake_embedders(calls2), manifest={})
    assert calls2.text == calls2.image_text == calls2.sparse == 1


def test_index_model_mismatch_raises(client):
    with pytest.raises(IndexOutOfDate, match="make ingest"):
        search_catalog("gift", TurnConstraints(), client=client, emb=fake_embedders(),
                       manifest={"text_model": "some/other-model"})


def test_missing_collection_returns_empty():
    c = QdrantClient(location=":memory:")
    assert search_catalog("gift", TurnConstraints(), client=c, emb=fake_embedders(), manifest={}) == []
    assert search_faq("returns?", client=c, emb=fake_embedders()) == []


def test_faq_search_returns_section_and_url(client):
    [hit] = search_faq("cash on delivery?", k=3, client=client, emb=fake_embedders())
    assert hit.url == "https://www.kapruka.com/shop/faq"
    assert hit.section == "Payments" and "Cash on delivery" in hit.text


def test_build_filter_never_excludes_unknown():
    f = build_filter(TurnConstraints(exclude_allergens=["nuts"], exclude_allergens_strict=["nuts"]))
    assert "unknown" not in str(f)


def test_household_allergy_blocks_food_in_any_family(client):
    # final review C3: a Ferrero box sold as flowers, milk powder sold in the pharmacy
    got = set(ids(client, TurnConstraints(household_exclude_allergens=["nuts"])))
    assert "roses_ferrero" not in got and "milk_powder" in got
    assert "milk_powder" not in set(ids(client, TurnConstraints(household_exclude_allergens=["dairy"])))
    assert "perfume" in got  # not food


def test_diabetic_diet_does_not_remove_perfume(client):
    got = set(ids(client, TurnConstraints(dietary=["sugar_free"])))
    assert "perfume" in got
    assert "roses_ferrero" not in got  # food inside a flower box is still food


def test_allergen_synonyms_are_normalised(client):
    # final review I5: the router may say "peanuts" or "milk"; the tags say nuts and dairy
    assert "cake_nuts" not in ids(client, TurnConstraints(exclude_allergens=["peanuts"]))
    assert "cake_nuts" not in ids(client, TurnConstraints(household_exclude_allergens=["milk"]))
    assert "cake_nuts" not in ids(client, TurnConstraints(exclude_allergens_strict=["Tree Nuts"]))


def test_allergy_outside_the_groups_drops_named_food_and_unverifies_the_rest(client):
    hits = {h.id: h for h in search_catalog("lovely gift", TurnConstraints(exclude_allergens=["strawberry"]),
                                            top_k=50, client=client, emb=fake_embedders(), manifest={})}
    assert "strawberry_cake" not in hits
    assert hits["cake_verified"].ingredients_verified is False  # nothing proves it has no strawberry
    assert hits["teddy"].ingredients_verified is True           # not food


def _conds(f, part):
    return [c for c in (getattr(f, part) or []) if isinstance(c, models.FieldCondition)]


def test_build_filter_excludes_disliked_colours():
    f = build_filter(TurnConstraints(exclude_colours=["black"]))
    assert any(c.key == "colours" and c.match.any == ["black"] for c in _conds(f, "must_not"))


def test_build_filter_kapruka_categories_any_of():
    f = build_filter(TurnConstraints(kapruka_categories=["Cakes > A", "Cakes > B"]))
    assert any(c.key == "category_prefixes" and c.match.any == ["Cakes > A", "Cakes > B"] for c in _conds(f, "must"))


def test_build_filter_language_excludes_only_other_languages():
    f = build_filter(TurnConstraints(language="sinhala"))
    assert any(c.key == "language" and sorted(c.match.any) == ["english", "tamil"] for c in _conds(f, "must_not"))


def test_budget_min_keeps_only_products_at_or_above_it(client):
    # "between 8,000 and 10,000" (live chat 2026-12-14): a lowest price is a real filter
    got = set(ids(client, TurnConstraints(budget_min_lkr=10000, in_stock_only=False)))
    assert got == {"watch"}


def test_exclude_ids_hides_products_already_shown(client):
    # "you showed this before, give me others": products shown earlier in the chat are left out
    got = set(ids(client, TurnConstraints(exclude_ids=["teddy", "roses"], in_stock_only=False)))
    assert "teddy" not in got and "roses" not in got and "perfume" in got
