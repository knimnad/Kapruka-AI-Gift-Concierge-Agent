import asyncio

from concierge.crawler.faq_crawler import FAQ_SEED_URLS, crawl_faq, faq_links, merge_faq, section_of

from .conftest import BASE, fx
from .fakes import fake_fetcher


def test_faq_links():
    links = faq_links(fx("faq_index.html"))
    assert f"{BASE}/shop/cake-faqs/" in links and f"{BASE}/faq/kids-toys" in links
    assert f"{BASE}/shop/kapruka-books-faq/" in links  # broken href repaired
    assert len(links) == len(set(links))
    assert all(u.startswith(f"{BASE}/") for u in links)  # no blog.kapruka.com, no broken hrefs


def test_broken_characters_replaced(scope):
    page = "<html><head><title>x</title></head><body><h1>Help Center � FAQs</h1><p>A � B</p></body></html>"
    out = asyncio.run(crawl_faq(fake_fetcher({u: page for u in FAQ_SEED_URLS}, scope)))
    assert out[0]["title"] == "Help Center - FAQs" and "�" not in out[0]["markdown"]


def test_sections():
    assert section_of(f"{BASE}/shop/cake-faqs/") == "faq"
    assert section_of(f"{BASE}/shop/returns-refunds-and-other-policies-of-kapruka") == "returns"
    assert section_of(f"{BASE}/contactUs/officeLocations.jsp") == "offices"
    assert section_of(f"{BASE}/contactUs/orderStatus.jsp") == "tracking"
    assert section_of(f"{BASE}/online/samedaydelivery") == "delivery"


def test_crawl_faq(scope):
    pages = {u: "<html><body><h1>Page</h1><p>Text for %s</p></body></html>" % u for u in FAQ_SEED_URLS}
    pages[f"{BASE}/shop/faq"] = fx("faq_index.html")
    pages[f"{BASE}/shop/cake-faqs/"] = fx("faq_cake.html")
    pages[f"{BASE}/contactUs/orderStatus.jsp"] = 404  # not retried (a 500 would be)
    f = fake_fetcher(pages, scope)
    out = asyncio.run(crawl_faq(f))
    by_url = {p["url"]: p for p in out}
    assert by_url[f"{BASE}/shop/cake-faqs/"]["section"] == "faq"
    assert by_url[f"{BASE}/shop/cake-faqs/"]["title"].startswith("Kapruka")
    assert "### Where can I buy cakes online" in by_url[f"{BASE}/shop/cake-faqs/"]["markdown"]
    assert f"{BASE}/contactUs/orderStatus.jsp" not in by_url        # failed page skipped, crawl goes on
    assert set(by_url[f"{BASE}/online/samedaydelivery"]) == {"url", "title", "section", "markdown", "scraped_at"}
    assert len(f.transport.calls) == len(set(f.transport.calls))   # each page once


def test_merge_faq_keeps_pages_that_failed_this_time():
    # review 2026-12-08: a re-run with one 429 must not erase a good page (and the delivery facts in it)
    old = [{"url": "a", "markdown": "old a"}, {"url": "cake", "markdown": "same-day before 11 AM"}]
    new = [{"url": "a", "markdown": "new a"}, {"url": "b", "markdown": "new b"}]
    merged = merge_faq(old, new)
    assert [(p["url"], p["markdown"]) for p in merged] == [
        ("a", "new a"), ("b", "new b"), ("cake", "same-day before 11 AM")]
    assert merge_faq([], new) == new
