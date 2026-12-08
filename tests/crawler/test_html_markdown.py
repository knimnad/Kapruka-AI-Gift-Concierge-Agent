from concierge.crawler.html_markdown import html_to_markdown

from .conftest import BASE, fx


def test_faq_page_to_markdown():
    md = html_to_markdown(fx("faq_cake.html"), f"{BASE}/shop/cake-faqs/")
    assert md.startswith("# ") or "\n# " in md
    assert "### Where can I buy cakes online in Sri Lanka?" in md
    assert "same day" in md.lower()
    assert "<script" not in md and "function(" not in md and "{" not in md.split("\n", 1)[0]
    assert "\n\n\n" not in md


def test_markdown_elements():
    html = """<html><body><nav><a href="/x">Menu link</a></nav>
    <div class="top-menu"><a href="/y">Also menu</a></div>
    <h2>Payments</h2><p>We take <strong>cash</strong> and <a href="/shop/pay">cards</a>.</p>
    <ul><li>Visa</li><li>Master</li></ul>
    <table><tr><th>Area</th><th>Days</th></tr><tr><td>Colombo</td><td>1</td></tr></table>
    <script>var x = 1;</script><footer>Footer text</footer></body></html>"""
    md = html_to_markdown(html, f"{BASE}/shop/faq")
    assert "## Payments" in md
    assert "We take **cash** and [cards](https://www.kapruka.com/shop/pay)." in md
    assert "- Visa\n- Master" in md
    assert "| Area | Days |" in md and "| Colombo | 1 |" in md
    for gone in ("Menu link", "Also menu", "var x", "Footer text"):
        assert gone not in md
