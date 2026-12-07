import pytest

from concierge.crawler.robots import RobotsRules

UA = "Mozilla/5.0 (compatible; KaprukaGiftConciergeStudentBot/0.1)"

# Excerpt with the same rule shapes as the live https://www.kapruka.com/robots.txt (2026-12-07).
ROBOTS = """\
# As a condition of accessing this website, you agree to abide by the following content signals
User-agent: *
Content-Signal: search=yes, ai-input=yes, ai-train=no
Allow: /
Disallow: /searchLocal/
Disallow: /*?*subcat=
Disallow: /srilanka_online_shopping.jsp?d=d*
Disallow: /checkout/*.jsp$

User-agent: BadBot
Disallow: /

Sitemap: https://www.kapruka.com/sitemap.xml
"""


@pytest.fixture
def rules():
    return RobotsRules.parse(ROBOTS, UA)


@pytest.mark.parametrize(
    "path,ok",
    [
        ("/lk/buyonline/amari-cake/kid/cakeahc00104", True),
        ("/lk/online/cakes", True),
        ("/lk/online/cakes?a=1&subcat=7", False),
        ("/searchLocal/anything", False),
        ("/srilanka_online_shopping.jsp?d=d5", False),
        ("/srilanka_online_shopping.jsp?d=x", True),
        ("/checkout/pay.jsp", False),
        ("/checkout/pay.jsp?x=1", True),  # `$` anchors the end
    ],
)
def test_robots_wildcards(rules, path, ok):
    assert rules.allowed("https://www.kapruka.com" + path) is ok


def test_robots_content_signal_and_sitemaps(rules):
    assert rules.content_signal["ai-input"] == "yes" and rules.content_signal["ai-train"] == "no"
    assert rules.sitemaps == ["https://www.kapruka.com/sitemap.xml"]


def test_specific_agent_group_wins():
    r = RobotsRules.parse(ROBOTS, "BadBot/1.0")
    assert r.allowed("https://www.kapruka.com/lk/online/cakes") is False


def test_longest_match_and_allow_wins_tie():
    r = RobotsRules.parse("User-agent: *\nDisallow: /lk/\nAllow: /lk/online/\nDisallow: /x\nAllow: /x\n", UA)
    assert r.allowed("https://www.kapruka.com/lk/online/cakes") is True
    assert r.allowed("https://www.kapruka.com/lk/other") is False
    assert r.allowed("https://www.kapruka.com/x") is True


def test_empty_robots_allows_everything():
    assert RobotsRules.parse("", UA).allowed("https://www.kapruka.com/anything") is True
