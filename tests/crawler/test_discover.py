import asyncio

import pytest

from concierge.crawler.discover import (
    CategoryNode,
    build_tree,
    discover,
    leaves,
    load_tree,
    nodes_in_scope,
    parse_sitemap,
    save_tree,
)

from .conftest import BASE, fx
from .fakes import fake_fetcher

SITEMAPS = {
    "root": f"{BASE}/scripts/sitemap_category_root.jsp?domain=lk",
    "sub": f"{BASE}/scripts/sitemap_category_sub.jsp?domain=lk",
    "subsub": f"{BASE}/scripts/sitemap_category_sub_sub.jsp?domain=lk",
    "feed": f"{BASE}/scripts/sitemap_productfeed.jsp?domain=lk",
    "feed_pc": f"{BASE}/scripts/sitemap_productfeed.jsp?type=pc&domain=lk",
}


@pytest.fixture
def tree():
    urls = parse_sitemap(fx("root_lk.xml")) + parse_sitemap(fx("sub_lk.xml")) + parse_sitemap(fx("subsub_lk.xml"))
    return build_tree(urls)


def test_build_tree_levels_and_parents(tree):
    n = tree["cakes/kapruka_cakes/birthday"]
    assert n.level == 3 and n.parent == "cakes/kapruka_cakes" and n.name == "Birthday"
    assert n.url == f"{BASE}/lk/online/cakes/price/kapruka_cakes/lanka/birthday"
    assert "cakes/kapruka_cakes/birthday" in tree["cakes/kapruka_cakes"].children
    assert "cakes/kapruka_cakes" in tree["cakes"].children
    assert tree["cakes"].level == 1 and tree["cakes"].parent is None
    assert all(node.name_source == "slug" for node in tree.values())


def test_space_and_underscore_l1_are_one_node(tree):
    assert "home_lifestyle" in tree and "home lifestyle" not in tree
    assert tree["home_lifestyle"].children
    assert all(c.startswith("home_lifestyle/") for c in tree["home_lifestyle"].children)
    assert tree["home_lifestyle"].url == f"{BASE}/lk/online/home%20lifestyle"  # the real sitemap URL


def test_slug_names():
    t = build_tree([f"{BASE}/lk/online/books/price/home_-and-_garden", f"{BASE}/lk/online/cakes/price/kapruka_cakes/lanka/mini_%2f_bento_cakes"])
    assert t["books/home_-and-_garden"].name == "Home & Garden"
    assert t["cakes/kapruka_cakes/mini_%2f_bento_cakes"].name == "Mini / Bento Cakes"
    assert t["books"].url == f"{BASE}/lk/online/books"  # parent made from its child's URL


def test_build_tree_ignores_non_category_urls():
    t = build_tree([f"{BASE}/lk/buyonline/x/kid/y", f"{BASE}/online/cakes", f"{BASE}/lk/online/cakes"])
    assert list(t) == ["cakes"]


def test_parse_sitemap_index_and_urlset():
    index = parse_sitemap(fx("sitemap_index.xml"))
    assert SITEMAPS["root"] in index and SITEMAPS["feed_pc"] in index  # &amp; decoded
    assert all("/lk/buyonline/" in u for u in parse_sitemap(fx("productfeed_lk.xml")))


def test_parse_sitemap_bad_xml_returns_empty():
    assert parse_sitemap("<html>not a sitemap") == []


def test_nodes_in_scope_and_leaves(tree, scope):
    in_scope = nodes_in_scope(tree, scope)
    assert {n.id.split("/")[0] for n in in_scope} <= set(scope.include_l1)
    assert "cakes" in {n.id for n in in_scope} and "curd" not in {n.id for n in in_scope}
    cake_leaves = leaves(tree, "cakes")
    assert cake_leaves and all(not n.children for n in cake_leaves)
    assert "cakes/kapruka_cakes/birthday" in {n.id for n in cake_leaves}


def test_save_and_load_tree(tmp_path, tree):
    p = tmp_path / "taxonomy_raw.json"
    save_tree(tree, p)
    again = load_tree(p)
    assert again == tree and isinstance(again["cakes"], CategoryNode)


def test_discover_end_to_end_with_fixtures(scope):
    robots = "User-agent: *\nDisallow: /lk/online/flowers\nSitemap: https://www.kapruka.com/sitemap.xml\n"
    pages = {
        f"{BASE}/robots.txt": robots,
        f"{BASE}/sitemap.xml": fx("sitemap_index.xml"),
        SITEMAPS["root"]: fx("root_lk.xml").replace(
            "</urlset>", f"<url><loc>{BASE}/lk/online/flowers</loc></url></urlset>"
        ),
        SITEMAPS["sub"]: fx("sub_lk.xml"),
        SITEMAPS["subsub"]: fx("subsub_lk.xml"),
        SITEMAPS["feed"]: fx("productfeed_lk.xml"),
        SITEMAPS["feed_pc"]: fx("productfeed_lk.xml"),
    }
    f = fake_fetcher(pages, scope)
    result = asyncio.run(discover(f, scope))
    assert "cakes/kapruka_cakes/birthday" in result.tree
    assert "flowers" not in result.tree  # robots.txt says no
    assert result.product_feed_urls and len(result.product_feed_urls) == len(set(result.product_feed_urls))
    assert result.robots.allowed(f"{BASE}/lk/online/cakes")
    assert not any("domain=au" in c or "realestate" in c for c in f.transport.calls)  # only the /lk/ sitemaps


def test_slash_in_slug_uses_the_working_url():
    # live 2026-12-08: the sitemap lists 27 category URLs with "%2f". Decoded to "/" they answer 404,
    # kept as "%2f" they answer 400; the site's own menu writes "-and-" instead, which answers 200.
    base = f"{BASE}/lk/online/electronics/price/home_appliances/lanka/"
    tree = build_tree([base + "vacuum_cleaners%2f_floor_care", f"{BASE}/lk/online/cakes/price/kc/lanka/cupcake_%2F_jars",
                       f"{BASE}/lk/online/home lifestyle"])
    node = tree["electronics/home_appliances/vacuum_cleaners%2f_floor_care"]
    assert node.url == base + "vacuum_cleaners-and-_floor_care"
    assert node.name == "Vacuum Cleaners / Floor Care"
    assert tree["cakes/kc/cupcake_%2f_jars"].url == f"{BASE}/lk/online/cakes/price/kc/lanka/cupcake_-and-_jars"
    assert tree["home_lifestyle"].url == f"{BASE}/lk/online/home%20lifestyle"
