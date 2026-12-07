"""Save small, trimmed copies of real Kapruka pages as offline test fixtures.

Run by hand, once (or when the site changes):  .venv\\Scripts\\python scripts/capture_fixtures.py
A dev helper, not the crawler: plain urllib, the project user agent, 1 s between requests.
Each file is trimmed to the parts the parsers read, so fixtures stay small (< 40 KB).
"""
from __future__ import annotations

import re
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tests" / "fixtures" / "kapruka"
UA = "Mozilla/5.0 (compatible; KaprukaGiftConciergeStudentBot/0.1)"
BASE = "https://www.kapruka.com"
MAX_BYTES = 40_000
VOID_TAGS = {"input", "img", "meta", "br", "hr", "link", "source"}


def get(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as r:
        body = r.read().decode("utf-8", errors="replace")
    time.sleep(1.0)
    return body


# ---------- trimming helpers ----------

def element_at(html: str, start: int) -> str:
    """The element that starts at `start` (a '<tag' position), up to its balanced closing tag."""
    m = re.match(r"<([a-zA-Z0-9]+)", html[start:])
    if not m:
        return ""
    tag = m.group(1).lower()
    if tag in VOID_TAGS:
        end = html.find(">", start)
        return html[start : end + 1]
    depth = 0
    for t in re.finditer(rf"<(/?){tag}\b[^>]*>", html[start:], flags=re.I):
        depth += -1 if t.group(1) else 1
        if depth == 0:
            return html[start : start + t.end()]
    return html[start:]


def element_by(html: str, pattern: str) -> str:
    """First element whose opening tag matches the regex `pattern`."""
    m = re.search(pattern, html, flags=re.I)
    return element_at(html, m.start()) if m else ""


def enclosing(html: str, tag: str, inner_pattern: str) -> str:
    """Innermost `<tag>` that contains the first match of `inner_pattern`."""
    m = re.search(inner_pattern, html, flags=re.I)
    if not m:
        return ""
    for open_m in reversed(list(re.finditer(rf"<{tag}\b", html[: m.start()], flags=re.I))):
        el = element_at(html, open_m.start())
        if open_m.start() + len(el) > m.end():
            return el
    return ""


def head_bits(html: str) -> str:
    title = re.search(r"<title>.*?</title>", html, flags=re.S | re.I)
    metas = re.findall(r"<meta[^>]+(?:property|name)=\"(?:og:|product:|description)[^>]*>", html, flags=re.I)
    return (title.group(0) if title else "") + "\n" + "\n".join(metas)


def ld_json(html: str) -> list[str]:
    return re.findall(r"<script[^>]*application/ld\+json[^>]*>.*?</script>", html, flags=re.S | re.I)


def clean(html: str) -> str:
    html = re.sub(r"<!--.*?-->", "", html, flags=re.S)
    return re.sub(r"\n\s*\n+", "\n", html)


def page(head: str, body_parts: list[str]) -> str:
    return clean(f"<!DOCTYPE html>\n<html><head>\n{head}\n</head><body>\n" + "\n".join(p for p in body_parts if p) + "\n</body></html>\n")


def trim_product(html: str) -> str:
    body = [
        element_by(html, r"<ol[^>]*BreadcrumbList"),
        element_by(html, r"<div[^>]*id=\"sync1\""),  # image gallery
        element_by(html, r"<div[^>]*class=\"blockDelivery\"[^>]*>\s*<span[^>]*>\s*Weight"),
        enclosing(html, "div", r"<h1"),
        element_by(html, r"<div[^>]*class=\"product-infoRebrand"),
        element_by(html, r"<input[^>]*id=\"va_confirmAgeRestricted\""),
        element_by(html, r"<div[^>]*id=\"Tab1\""),
        element_by(html, r"<div[^>]*id=\"Tab2\""),
        element_by(html, r"<div[^>]*id=\"Tab3\""),
    ]
    # Age-restricted products (liquor) run an age pop-up script: keep it, the parser reads it.
    age = [m.group(0) for m in re.finditer(r"<script\b[^>]*>(?:(?!</script>).)*age_verification(?:(?!</script>).)*</script>", html, flags=re.S | re.I)]
    return page(head_bits(html), body + ld_json(html) + age)


def trim_listing(html: str, menu_link: str) -> str:
    cards = []
    for m in list(re.finditer(r"<div class=\"catalogueV2Repeater", html))[:3]:
        card = element_at(html, m.start())
        after = html[m.start() + len(card) : m.start() + len(card) + 3000]
        ld = re.search(r"<script[^>]*application/ld\+json[^>]*>.*?</script>", after, flags=re.S)
        cards.append(card + (ld.group(0) if ld else ""))
    body = [
        element_by(html, r"<ol[^>]*BreadcrumbList"),
        enclosing(html, "ul", re.escape(menu_link)),
        element_by(html, r"<input[^>]*id=\"va_confirmAgeRestricted\""),
        "<div class=\"CatalogueV2Design\">" + "\n".join(cards) + "</div>",
    ]
    return page(head_bits(html), body)


def trim_generic(html: str) -> str:
    """FAQ / policy pages: drop scripts, styles, svg, header and footer; keep the rest."""
    for tag in ("script", "style", "svg", "noscript", "header", "footer"):
        html = re.sub(rf"<{tag}\b.*?</{tag}>", "", html, flags=re.S | re.I)
    body = re.search(r"<body[^>]*>(.*)</body>", html, flags=re.S | re.I)
    text = clean(body.group(1) if body else html)
    h1 = re.search(r"<h1\b", text, flags=re.I)
    if h1 and len(text) > MAX_BYTES:
        text = text[h1.start() :]  # drop the site menus above the page title
    if len(text) > MAX_BYTES:  # cut at the last section heading that fits
        cuts = [m.start() for m in re.finditer(r"<h2\b", text, flags=re.I) if m.start() < MAX_BYTES - 2000]
        if cuts:
            text = text[: cuts[-1]]
    return page(head_bits(html), [text])


def trim_sitemap(xml: str, keep: int = 40, must: tuple[str, ...] = ()) -> str:
    tag = "sitemap" if "<sitemapindex" in xml else "url"
    entries = re.findall(rf"<{tag}>.*?</{tag}>", xml, flags=re.S)
    chosen = entries[:keep] + [e for e in entries[keep:] if any(s in e for s in must)]
    head = xml[: xml.find(f"<{tag}>")] if f"<{tag}>" in xml else xml
    close = "</sitemapindex>" if tag == "sitemap" else "</urlset>"
    return clean(head + "\n".join(chosen) + "\n" + close + "\n")


def save(name: str, text: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(text, encoding="utf-8")
    size = len(text.encode("utf-8"))
    flag = "" if size <= MAX_BYTES else "  <-- over 40 KB"
    print(f"{name:32} {size:>7} bytes{flag}")


def main() -> int:
    must = ("/cakes", "home lifestyle", "home_lifestyle", "personalized gifts", "personalized_gifts", "/liquor")
    save("robots.txt", get(f"{BASE}/robots.txt"))
    save("sitemap_index.xml", trim_sitemap(get(f"{BASE}/sitemap.xml")))
    save("root_lk.xml", trim_sitemap(get(f"{BASE}/scripts/sitemap_category_root.jsp?domain=lk"), 10, must))
    save("sub_lk.xml", trim_sitemap(get(f"{BASE}/scripts/sitemap_category_sub.jsp?domain=lk"), 10, ("/cakes/", "home_lifestyle/")))
    save("subsub_lk.xml", trim_sitemap(get(f"{BASE}/scripts/sitemap_category_sub_sub.jsp?domain=lk"), 10, ("/cakes/price/kapruka_cakes/",)))
    save("productfeed_lk.xml", trim_sitemap(get(f"{BASE}/scripts/sitemap_productfeed.jsp?domain=lk"), 20))

    listing = get(f"{BASE}/lk/online/cakes/price/kapruka_cakes")
    save("listing_kapruka_cakes.html", trim_listing(listing, "/lk/online/cakes/price/kapruka_cakes/lanka/"))
    save("product_amari_cake.html", trim_product(get(f"{BASE}/lk/buyonline/amari-double-devilled-chocolat/kid/cakeahc00104")))

    # Liquor listing pages hide products behind an age pop-up, so the crawler takes liquor
    # products from the product-feed sitemap; the product page itself is public.
    save("product_liquor.html", trim_product(get(f"{BASE}/lk/buyonline/old-keg-whisky-750ml/kid/ef_pc_liqu0v713pod00053")))

    save("faq_index.html", trim_generic(get(f"{BASE}/shop/faq")))
    save("faq_cake.html", trim_generic(get(f"{BASE}/shop/cake-faqs/")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
