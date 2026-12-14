"""Catalog search tool + catalog CRAG (design §5.4). Fakes only: no Qdrant model loading, no network."""
from __future__ import annotations

from qdrant_client import QdrantClient

from concierge.config import get_settings
from concierge.ingest.indexer import build_index, product_card
from concierge.memory.long_term import CatalogHit, top_text_cosine
from concierge.state import TurnConstraints
from concierge.tools.catalog_search import CatalogSearchTool, relaxations, sibling_prefixes

from ..ingest.test_indexer import FAQ_PAGES, fake_embedders, product

SAFETY = ["exclude_allergens", "exclude_allergens_strict", "household_exclude_allergens", "exclude_may_contain",
          "dietary", "exclude_ingredients", "exclude_toxic_to_pets", "exclude_fragrant", "exclude_flower_types",
          "exclude_families", "allow_age_restricted", "in_stock_only"]
PREFIXES = {"Cakes", "Cakes > Kapruka Cakes", "Cakes > Kapruka Cakes > Loaf Cakes", "Cakes > Kapruka Cakes > Gateaux",
            "Cakes > Kapruka Cakes > Cup Cakes", "Cakes > Hilton Cakes", "Cakes > Hilton Cakes > Gateaux", "Flowers"}


def hits(n: int) -> list[CatalogHit]:
    return [CatalogHit(id=f"p{i}", score=0.5, ingredients_verified=True, payload={}) for i in range(n)]


class Recorder:
    def __init__(self, answer):
        self.answer, self.calls = answer, []

    def __call__(self, text, c, top_k=None):
        self.calls.append(c)
        return self.answer(c)


def tool(search_fn, cosine=0.8, clock=None) -> CatalogSearchTool:
    return CatalogSearchTool(search_fn=search_fn, cosine_fn=lambda t, c: cosine, all_prefixes=PREFIXES,
                             families_of=lambda p: ["cakes_bakery"], **({"clock": clock} if clock else {}))


def test_weak_when_few_hits_or_low_cosine():
    t = tool(Recorder(lambda c: hits(3)))
    s = get_settings().crag
    assert t.is_weak(hits(s.catalog_min_results - 1), 0.9)
    assert t.is_weak(hits(5), s.catalog_min_score - 0.01)
    assert t.is_weak(hits(5), None)
    assert not t.is_weak(hits(5), s.catalog_min_score + 0.01)


def test_crag_stops_at_first_strong_step():
    rec = Recorder(lambda c: hits(5) if c.budget_max_lkr and c.budget_max_lkr > 5000 else hits(1))
    r = tool(rec).search_with_crag("chocolate cake", TurnConstraints(budget_max_lkr=5000, colours=["red"]))
    assert r.crag_triggered and r.relaxations == ["budget"] and not r.weak and len(r.hits) == 5


def test_crag_never_relaxes_safety():
    orig = TurnConstraints(exclude_allergens=["nuts"], exclude_allergens_strict=["nuts"], household_exclude_allergens=["eggs"],
                           exclude_may_contain=True, dietary=["vegetarian"], exclude_ingredients=["alcohol"],
                           exclude_toxic_to_pets=["cat"], exclude_fragrant=True, exclude_flower_types=["lily"],
                           exclude_families=["wine_spirits"], allow_age_restricted=False, in_stock_only=True,
                           budget_max_lkr=3000, kapruka_category="Cakes > Kapruka Cakes > Loaf Cakes", colours=["red"])
    rec = Recorder(lambda c: hits(1))
    r = tool(rec).search_with_crag("cake", orig)
    assert r.weak and r.crag_triggered and r.relaxations == ["budget", "siblings", "parent", "family", "colours"]
    assert len(rec.calls) == 6
    for c in rec.calls:
        for f in SAFETY:
            assert getattr(c, f) == getattr(orig, f), f


def test_relaxation_steps_shape():
    c = TurnConstraints(budget_max_lkr=1000, kapruka_category="Cakes > Kapruka Cakes > Loaf Cakes", colours=["red"],
                        product_types=["loaf_cake"])
    steps = dict(relaxations(c, ["budget", "category", "colours"], PREFIXES, lambda p: ["cakes_bakery"]))
    assert steps["budget"].budget_max_lkr == 1000 * (1 + get_settings().crag.budget_relax_pct / 100)
    assert steps["siblings"].kapruka_category is None
    assert set(steps["siblings"].kapruka_categories) == {"Cakes > Kapruka Cakes > Loaf Cakes",  # widen, keep the original
                                                         "Cakes > Kapruka Cakes > Gateaux", "Cakes > Kapruka Cakes > Cup Cakes"}
    assert steps["parent"].kapruka_category == "Cakes > Kapruka Cakes"
    assert steps["family"].kapruka_category is None and steps["family"].families == ["cakes_bakery"]
    assert steps["colours"].colours == [] and steps["colours"].product_types == []
    # steps build on each other: the colour step keeps the relaxed budget and family
    assert steps["colours"].budget_max_lkr == steps["budget"].budget_max_lkr and steps["colours"].families == ["cakes_bakery"]


def test_no_budget_no_category_skips_those_steps():
    steps = [name for name, _ in relaxations(TurnConstraints(colours=["red"]), ["budget", "category", "colours"], PREFIXES, lambda p: [])]
    assert steps == ["colours"]


def test_siblings_from_catalog_prefixes():
    assert set(sibling_prefixes("Cakes > Kapruka Cakes > Loaf Cakes", PREFIXES)) == {
        "Cakes > Kapruka Cakes > Gateaux", "Cakes > Kapruka Cakes > Cup Cakes"}
    assert set(sibling_prefixes("Cakes", PREFIXES)) == {"Flowers"}


def test_zero_hits_after_all_steps_is_honest():
    r = tool(Recorder(lambda c: [])).search_with_crag("unicorn", TurnConstraints(budget_max_lkr=100))
    assert r.hits == [] and r.weak and r.crag_triggered


def test_strong_first_search_no_crag():
    r = tool(Recorder(lambda c: hits(5))).search_with_crag("cake", TurnConstraints())
    assert not r.crag_triggered and not r.weak and r.relaxations == []


def test_search_error_is_reported_not_raised():
    def boom(text, c, top_k=None):
        raise RuntimeError("qdrant down")
    r = tool(boom).search_with_crag("cake", TurnConstraints())
    assert r.error and r.hits == []


def test_result_cache_hits_within_ttl():
    now = [0.0]
    rec = Recorder(lambda c: hits(5))
    t = tool(rec, clock=lambda: now[0])
    t.search("cake", TurnConstraints(), 5)
    t.search("cake", TurnConstraints(), 5)
    assert len(rec.calls) == 1
    now[0] = get_settings().catalog_search.result_cache_ttl_s + 1
    t.search("cake", TurnConstraints(), 5)
    assert len(rec.calls) == 2


def test_top_text_cosine_uses_the_filter():
    c = QdrantClient(location=":memory:")
    emb = fake_embedders()
    a = product("a1", name="Chocolate cake")
    b = product("b1", name="Rose bouquet", family="flowers_plants")
    build_index(c, [a, b], FAQ_PAGES, emb)
    card_b = product_card(b)
    best = top_text_cosine(card_b, TurnConstraints(), client=c, emb=emb)
    filtered = top_text_cosine(card_b, TurnConstraints(families=["cakes_bakery"]), client=c, emb=emb)
    assert best is not None and best > filtered
    assert top_text_cosine("x", TurnConstraints(families=["nothing"]), client=c, emb=emb) is None


def test_crag_records_hits_before_the_retry():
    rec = Recorder(lambda c: hits(5) if c.budget_max_lkr and c.budget_max_lkr > 5000 else hits(1))
    r = tool(rec).search_with_crag("chocolate cake", TurnConstraints(budget_max_lkr=5000))
    assert r.crag_triggered and r.hits_before_crag == 1 and len(r.hits) == 5
    strong = tool(Recorder(lambda c: hits(5))).search_with_crag("cake", TurnConstraints())
    assert strong.hits_before_crag is None


def test_budget_step_widens_a_price_range_both_ways():
    pct = get_settings().crag.budget_relax_pct
    c = TurnConstraints(budget_min_lkr=8000, budget_max_lkr=10000)
    step = dict(relaxations(c, ["budget"], PREFIXES, lambda p: []))["budget"]
    assert step.budget_max_lkr == 10000 * (1 + pct / 100) and step.budget_min_lkr == 8000 * (1 - pct / 100)


def test_a_larger_top_k_is_used_when_more_products_are_asked_for():
    seen = []

    def search(text, c, top_k=None):
        seen.append(top_k)
        return hits(8)

    tool(search).search_with_crag("speakers", TurnConstraints(), top_k=8)
    assert seen == [max(8, get_settings().catalog_search.top_k)]
