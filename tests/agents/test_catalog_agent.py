"""Catalog agent: search + "same as last year". Fakes only."""
from __future__ import annotations

import ast
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from concierge.agents.catalog_agent import CatalogAgent
from concierge.agents.types import AgentState
from concierge.config import PROJECT_ROOT
from concierge.memory.long_term import CatalogHit
from concierge.memory.recall import RecallResult
from concierge.memory.semantic import UserProfile
from concierge.state import RouteDecision, TurnConstraints
from concierge.tools.catalog_search import CatalogSearchTool

NOW = datetime(2026, 12, 9, 9, tzinfo=ZoneInfo("Asia/Colombo"))
CATALOG = {
    "safe1": {"id": "safe1", "name": "Simple Joy Chocolate Cake", "product_type": "cake", "allergens": ["gluten"],
              "availability": "in_stock", "price_lkr": 5000, "ingredients_verified": True},
    "nut1": {"id": "nut1", "name": "Opera Chocolate Cake", "product_type": "cake", "allergens": ["nuts", "dairy"],
             "availability": "in_stock", "price_lkr": 5000, "ingredients_verified": True},
    "gone1": {"id": "gone1", "name": "Old Cake", "product_type": "cake", "allergens": ["gluten"],
              "availability": "out_of_stock", "price_lkr": 5000, "ingredients_verified": True},
    "dear1": {"id": "dear1", "name": "Big Cake", "product_type": "cake", "allergens": ["gluten"],
              "availability": "in_stock", "price_lkr": 50000, "ingredients_verified": True},
}


def fake_get_product(pid: str, c: TurnConstraints | None):
    p = CATALOG.get(pid)
    if p is None or c is None:
        return p
    if set(p["allergens"]) & set(c.exclude_allergens) or p["availability"] == "out_of_stock":
        return None
    if c.budget_max_lkr is not None and p["price_lkr"] > c.budget_max_lkr:
        return None
    return p


class Search:
    def __init__(self):
        self.texts = []

    def __call__(self, text, c, top_k=None):
        self.texts.append(text)
        return [CatalogHit(id=f"r{i}", score=0.5, ingredients_verified=True, payload={"name": f"R{i}"}) for i in range(5)]


def agent(search: Search) -> CatalogAgent:
    tool = CatalogSearchTool(search_fn=search, cosine_fn=lambda t, c: 0.9, all_prefixes=set(), families_of=lambda p: [])
    return CatalogAgent(tool, get_product=fake_get_product)


def state(past_id: str, constraints: dict | None = None, repeat: bool = True) -> AgentState:
    profile = UserProfile.model_validate({"recipients": {"wife": {"relation": "wife", "past_gifts": [
        {"product_id": "safe1", "name": "Simple Joy Chocolate Cake", "occasion": "anniversary", "date": "2025-06-01"},
        {"product_id": past_id, "name": CATALOG.get(past_id, {}).get("name", "Lost Cake"), "occasion": "birthday",
         "date": "2025-12-13", "outcome": "loved"}]}}})
    route = RouteDecision.model_validate({"intents": ["catalog_search"], "confidence": 0.9, "params": {
        "recipient": "wife", "occasion": "birthday", "search_text": "chocolate cake", "repeat_past_gift": repeat}})
    return AgentState(user_id="u", session_id="s", message="same as last year", now=NOW, profile=profile,
                      recall=RecallResult(recipients=["wife"]), route=route,
                      constraints=TurnConstraints(**(constraints or {})))


def test_available_past_gift_comes_first():
    s = Search()
    r = agent(s).run(state("safe1"))
    assert r.past_gift.status == "available" and r.hits[0].id == "safe1"
    assert len({h.id for h in r.hits}) == len(r.hits)


def test_nut_cake_for_nut_allergy_is_unsafe_and_similar_searched():
    s = Search()
    r = agent(s).run(state("nut1", {"exclude_allergens": ["nuts"], "exclude_allergens_strict": ["nuts"]}))
    assert r.past_gift.status == "unsafe" and "nuts" in r.past_gift.detail
    assert any("Opera Chocolate Cake" in t for t in s.texts)
    assert all(h.id != "nut1" for h in r.hits)


def test_out_of_stock_past_gift():
    r = agent(Search()).run(state("gone1"))
    assert r.past_gift.status == "out_of_stock"


def test_over_budget_past_gift():
    r = agent(Search()).run(state("dear1", {"budget_max_lkr": 10000}))
    assert r.past_gift.status == "over_budget"


def test_missing_past_gift():
    r = agent(Search()).run(state("lost1"))
    assert r.past_gift.status == "not_in_catalog"


def test_plain_search_without_repeat():
    s = Search()
    r = agent(s).run(state("safe1", repeat=False))
    assert r.past_gift is None and s.texts == ["chocolate cake"] and len(r.hits) == 5


def test_catalog_path_never_imports_web_search():
    for rel in ["src/concierge/agents/catalog_agent.py", "src/concierge/tools/catalog_search.py"]:
        tree = ast.parse(Path(PROJECT_ROOT / rel).read_text(encoding="utf-8"))
        names = [n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)] + \
                [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
        assert not any("web_search" in (m or "") or "tavily" in (m or "") for m in names), rel


def test_past_gift_with_untagged_allergen_is_unsafe():
    """Final review I2: an allergy the tags do not cover ("strawberry") must also block last year's gift."""
    CATALOG["straw1"] = {"id": "straw1", "name": "Strawberry Gateau", "product_type": "cake", "allergens": ["gluten"],
                         "availability": "in_stock", "price_lkr": 5000, "ingredients_verified": True,
                         "contains_food": True, "tag_source": {"allergens": "rules"}}
    try:
        s = Search()
        r = agent(s).run(state("straw1", {"exclude_allergens": ["strawberry"]}))
        assert r.past_gift.status == "unsafe" and "strawberry" in r.past_gift.detail
        assert all(h.id != "straw1" for h in r.hits)
    finally:
        del CATALOG["straw1"]


def test_products_from_this_chat_are_loaded_by_id_without_a_search():
    search = Search()
    r = agent(search).load_shown(["nut1", "safe1"], state("safe1", repeat=False))
    assert [h.id for h in r.hits] == ["nut1", "safe1"] and r.from_chat and search.texts == []
    assert r.hits[0].payload["price_lkr"] == 5000 and r.hits[0].ingredients_verified


def test_a_product_gone_from_the_catalog_is_skipped_and_none_left_is_an_error():
    a = agent(Search())
    assert [h.id for h in a.load_shown(["ghost", "safe1"], state("safe1", repeat=False)).hits] == ["safe1"]
    r = a.load_shown(["ghost"], state("safe1", repeat=False))
    assert r.hits == [] and r.error


def test_search_size_follows_how_many_products_were_asked_for():
    seen = []

    def search(text, c, top_k=None):
        seen.append(top_k)
        return [CatalogHit(id=f"r{i}", score=0.5, ingredients_verified=True, payload={"name": f"R{i}"}) for i in range(8)]

    tool = CatalogSearchTool(search_fn=search, cosine_fn=lambda t, c: 0.9, all_prefixes=set(), families_of=lambda p: [])
    s = state("safe1", repeat=False)
    s.route.params.count = 10
    CatalogAgent(tool, get_product=fake_get_product).run(s)
    assert seen and seen[0] >= 6  # capped at synthesiser.max_products_asked, never fewer than asked up to the cap


def test_branded_products_come_first_when_the_user_asks_for_a_brand():
    def search(text, c, top_k=None):
        names = ["Bluetooth speaker", "JBL Go speaker", "Power bank", "Philips trimmer"]
        return [CatalogHit(id=f"r{i}", score=0.5, ingredients_verified=True,
                           payload={"name": n, "brand": "Kapruka", "seller": "Kapruka"}) for i, n in enumerate(names)]

    tool = CatalogSearchTool(search_fn=search, cosine_fn=lambda t, c: 0.9, all_prefixes=set(), families_of=lambda p: [])
    s = state("safe1", repeat=False)
    s.route.params.prefer_brands = True
    got = [h.id for h in CatalogAgent(tool, get_product=fake_get_product).run(s).hits]
    assert got == ["r1", "r3", "r0", "r2"]  # branded first, search order kept inside each group
    s.route.params.prefer_brands = False
    assert [h.id for h in CatalogAgent(tool, get_product=fake_get_product).run(s).hits] == ["r0", "r1", "r2", "r3"]
