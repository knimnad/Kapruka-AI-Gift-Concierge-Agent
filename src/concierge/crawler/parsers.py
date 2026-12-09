"""Parse Kapruka listing and product pages (HTML strings) into plain data. No network here.

Structured sources come first (CLAUDE.md §7 Phase 1): meta tags → ld+json → page HTML.
Nothing is guessed: a field the page does not show is None / [] / {}.
Built on the stdlib `html.parser` (BeautifulSoup is not on the allowed dependency list).
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from html.parser import HTMLParser
from typing import Any, Callable, Iterator
from urllib.parse import urljoin, urlsplit

from pydantic import BaseModel

SITE = "https://www.kapruka.com"
_VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"}
_NO_TEXT = {"script", "style", "noscript", "svg"}
_PRODUCT_RE = re.compile(r"^/(?:lk/)?buyonline/([^/]+)/kid/([^/?#]+)/?$", re.I)
_PRICE_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")


# ---------- a tiny DOM ----------

class Node:
    __slots__ = ("tag", "attrs", "children", "parent")

    def __init__(self, tag: str, attrs: dict[str, str], parent: "Node | None"):
        self.tag, self.attrs, self.children, self.parent = tag, attrs, [], parent

    @property
    def classes(self) -> set[str]:
        return set(self.attrs.get("class", "").split())

    def iter(self) -> Iterator["Node"]:
        for c in self.children:
            if isinstance(c, Node):
                yield c
                yield from c.iter()

    def find_all(self, tag: str | None = None, *, cls: str | None = None, id: str | None = None,
                 pred: Callable[["Node"], bool] | None = None) -> list["Node"]:
        return [
            n for n in self.iter()
            if (tag is None or n.tag == tag)
            and (cls is None or cls in n.classes)
            and (id is None or n.attrs.get("id") == id)
            and (pred is None or pred(n))
        ]

    def find(self, *a: Any, **kw: Any) -> "Node | None":
        found = self.find_all(*a, **kw)
        return found[0] if found else None

    def raw_text(self) -> str:
        """Text including script content (for ld+json)."""
        return "".join(c if isinstance(c, str) else c.raw_text() for c in self.children)

    def text(self, skip: Callable[["Node"], bool] | None = None) -> str:
        parts: list[str] = []

        def walk(node: Node) -> None:
            for c in node.children:
                if isinstance(c, str):
                    parts.append(c)
                elif c.tag not in _NO_TEXT and not (skip and skip(c)):
                    if c.tag in {"br", "p", "li", "div", "tr"}:
                        parts.append(" ")
                    walk(c)

        walk(self)
        return " ".join("".join(parts).split())

    def has_ancestor(self, pred: Callable[["Node"], bool]) -> bool:
        p = self.parent
        while p is not None:
            if pred(p):
                return True
            p = p.parent
        return False


class _TreeBuilder(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.root = Node("#root", {}, None)
        self.cur = self.root

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        node = Node(tag, {k: (v or "") for k, v in attrs}, self.cur)
        self.cur.children.append(node)
        if tag not in _VOID:
            self.cur = node

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.cur.children.append(Node(tag, {k: (v or "") for k, v in attrs}, self.cur))

    def handle_endtag(self, tag: str) -> None:
        n: Node | None = self.cur
        while n is not None and n.tag != tag:
            n = n.parent
        if n is not None and n.parent is not None:  # close it (and anything left open inside it)
            self.cur = n.parent

    def handle_data(self, data: str) -> None:
        self.cur.children.append(data)


def parse_html(html: str) -> Node:
    b = _TreeBuilder()
    b.feed(html)
    b.close()
    return b.root


# ---------- small helpers ----------

def parse_price(text: str | None) -> float | None:
    """'RS.7,690' → 7690.0, 'Rs 1,250.50' → 1250.5. No number (or 0) → None."""
    if not text:
        return None
    m = _PRICE_RE.search(text)
    if not m:
        return None
    value = float(m.group(0).replace(",", ""))
    return value if value > 0 else None


def canonical_product_url(url: str) -> str | None:
    """Any Kapruka product URL → https://www.kapruka.com/lk/buyonline/<slug>/kid/<id lowercased>."""
    parts = urlsplit(urljoin(SITE, url.strip()))
    if parts.netloc and parts.netloc not in {"www.kapruka.com", "kapruka.com"}:
        return None
    m = _PRODUCT_RE.match(parts.path)
    if not m:
        return None
    return f"{SITE}/lk/buyonline/{m.group(1).lower()}/kid/{m.group(2).lower()}"


def _clean(text: str | None) -> str | None:
    if text is None:
        return None
    text = " ".join(text.split())
    return text or None


def _meta(doc: Node) -> dict[str, str]:
    out: dict[str, str] = {}
    for m in doc.find_all("meta"):
        key = m.attrs.get("property") or m.attrs.get("name")
        if key and key not in out:
            out[key] = m.attrs.get("content", "").strip()
    return out


def _ld_json(doc: Node) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for s in doc.find_all("script", pred=lambda n: "ld+json" in n.attrs.get("type", "")):
        try:
            data = json.loads(s.raw_text())
        except ValueError:
            continue  # one broken block must not hide the others
        stack = data if isinstance(data, list) else [data]
        for d in stack:
            if isinstance(d, dict):
                items.append(d)
                items.extend(x for x in d.get("@graph", []) if isinstance(x, dict))
    return items


def _ld_of_type(items: list[dict[str, Any]], typ: str) -> dict[str, Any] | None:
    for d in items:
        t = d.get("@type")
        if t == typ or (isinstance(t, list) and typ in t):
            return d
    return None


def _first_offer(product_ld: dict[str, Any] | None) -> dict[str, Any]:
    offers = (product_ld or {}).get("offers")
    if isinstance(offers, list):
        offers = offers[0] if offers else None
    return offers if isinstance(offers, dict) else {}


def _availability(meta_value: str, ld_value: str, doc: Node) -> str:
    v = meta_value.lower().strip()
    if v in {"in stock", "instock", "in_stock"}:
        return "in_stock"
    if v in {"out of stock", "outofstock", "out_of_stock", "sold out"}:
        return "out_of_stock"
    ld = ld_value.rsplit("/", 1)[-1].lower()
    if ld in {"instock", "limitedavailability", "onlineonly"}:
        return "in_stock"
    if ld in {"outofstock", "soldout", "discontinued"}:
        return "out_of_stock"
    if any(isinstance(c, str) and c.strip().lower() == "sold out" for n in doc.iter() for c in n.children):
        return "out_of_stock"
    return "unknown"


# ---------- product page ----------

def _breadcrumb(doc: Node) -> tuple[list[str], str | None]:
    """Breadcrumb names without 'Home'. A /partner/ crumb is the seller, not a category."""
    ol = doc.find("ol", pred=lambda n: "BreadcrumbList" in n.attrs.get("itemtype", ""))
    if ol is None:
        return [], None
    path: list[str] = []
    seller = None
    for li in ol.find_all("li"):
        name_el = li.find(pred=lambda n: n.attrs.get("itemprop") == "name")
        name = _clean(name_el.text()) if name_el else None
        if not name or name.lower() == "home":
            continue
        link = li.find("a")
        href = link.attrs.get("href", "") if link else ""
        if "/partner/" in href:
            seller = name
        else:
            path.append(name)
    return path, seller


def _description_and_bullets(doc: Node) -> tuple[str | None, list[str]]:
    tab = doc.find(id="Tab1")
    box = tab.find(cls="detailDescription") if tab else None
    if box is None:
        return None, []
    bullets = [t for t in (_clean(li.text()) for li in box.find_all("li")) if t]
    text = _clean(box.text(skip=lambda n: n.tag in {"ul", "ol"}))
    return text, bullets


def _specs(doc: Node) -> dict[str, str]:
    specs: dict[str, str] = {}
    tab = doc.find(id="Tab2")
    if tab is not None:
        for p in tab.find_all("p"):
            strong = p.find("strong") or p.find("b")
            if strong is None:
                continue
            key = (_clean(strong.text()) or "").rstrip(":").strip()
            full = _clean(p.text()) or ""
            label = _clean(strong.text()) or ""
            value = _clean(full[len(label):] if full.startswith(label) else full)
            if key and value and key not in specs:
                specs[key] = value
    for item in doc.find_all(cls="info-item"):
        label, value = item.find(cls="info-label"), item.find(cls="info-value")
        k, v = _clean(label.text()) if label else None, _clean(value.text()) if value else None
        if k and v and k not in specs:
            specs[k] = v
    return specs


_BULLET_LABEL = re.compile(r"^\s*([A-Za-z][A-Za-z &/()'-]{0,29}?)\s*:\s*(.*)$")


def specs_from_bullets(bullets: list[str]) -> dict[str, str]:
    """Labelled "Key: Value" bullet lines (CLAUDE.md Phase 1 step 4: "any labelled Key: Value lines").

    A key is at most 4 words and 30 characters, with no comma (so a sentence that merely contains a colon
    is not a spec). The first value for a key wins, keys compared without case."""
    out: dict[str, str] = {}
    for line in bullets:
        m = _BULLET_LABEL.match(line or "")
        if not m:
            continue
        key, value = " ".join(m.group(1).split()), " ".join(m.group(2).split())
        if not value or len(key.split()) > 4 or key.lower() in {k.lower() for k in out}:
            continue
        out[key] = value
    return out


def merge_specs(specs: dict[str, str], bullets: list[str]) -> tuple[dict[str, str], list[str]]:
    """The specs table wins; labelled bullets fill keys it does not have (compared without case).

    Returns the merged specs and the keys that came from bullets (enrichment never verifies ingredients
    from a bullet line: it is shop copy and often partial, e.g. "... and more")."""
    merged = dict(specs)
    have = {k.lower() for k in merged}
    added: list[str] = []
    for k, v in specs_from_bullets(bullets).items():
        if k.lower() not in have:
            merged[k] = v
            have.add(k.lower())
            added.append(k)
    return merged, added


def _weight(doc: Node, meta: dict[str, str]) -> str | None:
    for block in doc.find_all(cls="blockDelivery"):
        m = re.search(r"Weight:\s*(.+?\))", block.text())
        if m:
            return _clean(m.group(1))
    m = re.search(r"Weight:\s*([\d.]+\s*Lbs\s*\([^)]*\))", meta.get("og:description", ""), flags=re.I)
    return _clean(m.group(1)) if m else None


def _qa(doc: Node, faq_ld: dict[str, Any] | None) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for q in (faq_ld or {}).get("mainEntity", []) or []:
        if not isinstance(q, dict):
            continue
        answer = q.get("acceptedAnswer") or {}
        qt, at = _clean(q.get("name")), _clean(answer.get("text") if isinstance(answer, dict) else None)
        if qt and at:
            out.append({"q": qt, "a": at})
    if out:
        return out
    tab = doc.find(id="Tab3")
    if tab is None:
        return []
    buttons = tab.find_all("button", cls="accordion")
    panels = tab.find_all(cls="panel")
    for b, p in zip(buttons, panels):
        qt, at = _clean(b.text()), _clean(p.text())
        if qt and at:
            out.append({"q": qt, "a": at})
    return out


def _images(doc: Node, meta: dict[str, str], product_ld: dict[str, Any] | None) -> tuple[list[str], str | None]:
    urls: list[str] = []
    alt = None
    gallery = doc.find(id="sync1")
    if gallery is not None:
        for img in gallery.find_all("img"):
            urls += [img.attrs.get("src", ""), img.attrs.get("data-src", "")]
            alt = alt or _clean(img.attrs.get("alt"))
    urls.append(meta.get("og:image", ""))
    ld_img = (product_ld or {}).get("image")
    urls += ld_img if isinstance(ld_img, list) else [ld_img or ""]
    seen: dict[str, None] = {}
    for u in urls:
        u = (u or "").strip()
        if u.startswith("http") and "pending_" not in u and "/width=64," not in u:
            seen.setdefault(u, None)
    return list(seen), alt


def _original_price(doc: Node, amount: float | None) -> float | None:
    if amount is None:
        return None
    for n in doc.iter():
        if n.tag in {"del", "s", "strike"} or any("market" in c.lower() or "oldprice" in c.lower() for c in n.classes):
            value = parse_price(n.text())
            if value and value > amount:
                return value
    return None


def parse_product(html: str, url: str) -> dict[str, Any]:
    doc = parse_html(html)
    meta = _meta(doc)
    lds = _ld_json(doc)
    product_ld = _ld_of_type(lds, "Product")
    offer = _first_offer(product_ld)

    canonical = canonical_product_url(url) or url
    m = _PRODUCT_RE.match(urlsplit(canonical).path)
    pid = m.group(2).lower() if m else None
    sku = meta.get("product:retailer_item_id") or (product_ld or {}).get("sku") or pid
    h1 = doc.find("h1")
    name = _clean(h1.text()) if h1 else None
    name = name or _clean((product_ld or {}).get("name")) or _clean(meta.get("og:title"))

    amount = parse_price(meta.get("product:price:amount")) or parse_price(str(offer.get("price") or ""))
    currency = (meta.get("product:price:currency") or offer.get("priceCurrency") or "").upper() or None
    price = {"amount": amount, "currency": currency} if amount is not None else None
    original = _original_price(doc, amount)

    brand = meta.get("product:brand") or (product_ld or {}).get("brand")
    if isinstance(brand, dict):
        brand = brand.get("name")
    path, partner = _breadcrumb(doc)
    seller = partner
    if seller is None and isinstance(offer.get("seller"), dict):
        seller = _clean(offer["seller"].get("name"))
    description, bullets = _description_and_bullets(doc)
    specs = _specs(doc)
    weight = _weight(doc, meta)
    if weight:
        specs.setdefault("Weight", weight)
    rating_ld = (product_ld or {}).get("aggregateRating") or {}
    images, alt = _images(doc, meta, product_ld)
    age_input = doc.find("input", id="va_confirmAgeRestricted")

    return {
        "id": pid,
        "sku": sku.upper() if sku else None,
        "name": name,
        "url": canonical,
        "category_path": path,
        "category": path[0] if len(path) > 0 else None,
        "subcategory": path[1] if len(path) > 1 else None,
        "sub_subcategory": path[2] if len(path) > 2 else None,
        "brand": _clean(brand) if isinstance(brand, str) else None,
        "seller": seller,
        "google_product_category_id": meta.get("product:google_product_category") or None,
        "item_group": meta.get("product:item_group_id") or None,
        "price": price,
        "price_lkr": amount if currency == "LKR" else None,
        "original_price": original,
        "discount_pct": round((original - amount) / original * 100, 1) if original and amount else None,
        "availability": _availability(meta.get("product:availability", ""), str(offer.get("availability") or ""), doc),
        "description": description or _clean((product_ld or {}).get("description")),
        "bullets": bullets,
        "specs": specs,
        "qa": _qa(doc, _ld_of_type(lds, "FAQPage")),
        "rating": _to_float(rating_ld.get("ratingValue")),
        "review_count": _to_int(rating_ld.get("reviewCount")),
        "image_url": images[0] if images else None,
        "image_urls": images,
        "image_alt": alt,
        "weight": weight,
        "age_restricted": "age_verification()" in html or (age_input is not None and age_input.attrs.get("value", "").lower() == "true"),
        "scraped_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def _to_float(v: Any) -> float | None:
    try:
        return float(v) if v not in (None, "") else None
    except (TypeError, ValueError):
        return None


def _to_int(v: Any) -> int | None:
    f = _to_float(v)
    return int(f) if f is not None else None


# ---------- listing page ----------

class ListingCard(BaseModel):
    url: str
    product_id: str
    name: str | None
    price_lkr: float | None
    image_url: str | None


class ListingPage(BaseModel):
    cards: list[ListingCard]
    menu_names: dict[str, str]
    breadcrumb: list[str]
    product_links: list[str] = []   # product links outside the cards (e.g. behind an age pop-up)


def parse_listing(html: str, page_url: str) -> ListingPage:
    doc = parse_html(html)
    cards: list[ListingCard] = []
    seen: set[str] = set()
    for box in doc.find_all("div", cls="catalogueV2Repeater"):
        link = box.find("a", pred=lambda n: "buyonline/" in n.attrs.get("href", ""))
        url = canonical_product_url(link.attrs["href"]) if link else None
        if not url or url in seen:
            continue
        seen.add(url)
        heading = box.find(cls="catalogueV2heading")
        price = box.find(cls="catalogueV2converted")
        img = box.find("img")
        cards.append(ListingCard(
            url=url,
            product_id=url.rsplit("/", 1)[-1],
            name=_clean(heading.text()) if heading else None,
            price_lkr=parse_price(price.text()) if price else None,
            image_url=(img.attrs.get("src") or img.attrs.get("data-src") or None) if img else None,
        ))

    links: list[str] = []
    for a in doc.find_all("a", pred=lambda n: "buyonline/" in n.attrs.get("href", "")):
        url = canonical_product_url(urljoin(page_url, a.attrs["href"]))
        if url and url not in seen:
            seen.add(url)
            links.append(url)

    def in_breadcrumb(n: Node) -> bool:
        return "BreadcrumbList" in n.attrs.get("itemtype", "")

    menu: dict[str, str] = {}
    for a in doc.find_all("a", pred=lambda n: "/lk/online/" in n.attrs.get("href", "")):
        if a.has_ancestor(in_breadcrumb):
            continue
        href = urljoin(page_url, a.attrs["href"]).split("?", 1)[0].split("#", 1)[0].rstrip("/")
        text = _clean(a.text())
        if text and href not in menu:
            menu[href] = text

    crumbs: list[str] = []
    ol = doc.find("ol", pred=in_breadcrumb)
    if ol is not None:
        for el in ol.find_all(pred=lambda n: n.attrs.get("itemprop") == "name"):
            t = _clean(el.text())
            if t and t.lower() != "home":
                crumbs.append(t)
    return ListingPage(cards=cards, menu_names=menu, breadcrumb=crumbs, product_links=links)
