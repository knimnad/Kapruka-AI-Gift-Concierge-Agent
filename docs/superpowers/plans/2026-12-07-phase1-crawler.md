# Phase 1 — Playwright Crawler Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Crawl the real Kapruka `/lk/` site (the user's "big set" of categories) into `data/taxonomy_raw.json`, `data/catalog.json` (LKR prices, breadcrumb, specs, Q&A, listing memberships, local images, vision-LLM image reads), `data/faq_pages.json`, `data/delivery_rules.json` and `data/crawl_report.json`, with resume after a stop.

**Architecture:** Pure parsing functions (`robots.py`, `discover.py`, `parsers.py`) work on HTML/XML strings and are tested offline against trimmed real snapshots. One `PoliteFetcher` (Playwright browser + Playwright `APIRequestContext`) is the only thing that touches the network; it enforces robots.txt, the delay, retries and timeouts. Each stage (`discover → listings → products → images → vision → faq → report`) reads the previous stage's file and appends to its own JSONL checkpoint, so any stage can stop and resume; `run.py` chains them.

**Tech Stack:** Python 3.11, Playwright (async Chromium + APIRequestContext), Pillow, pydantic, loguru, stdlib `html.parser` / `xml.etree` / `json`. Vision: Ollama through the `openai` SDK (`{OLLAMA_HOST}/v1`, OpenAI-compatible). No BeautifulSoup, no requests, no markdownify (not on the allowed list).

**Spec:** `CLAUDE.md` §7 "Phase 1 — Playwright crawler" (lines 346–429), §5 folder structure, §1 hard rules. Roadmap: `docs/superpowers/plans/2026-12-06-00-roadmap.md`.

## What the live site showed (2026-12-07 check)

- `robots.txt`: `Content-Signal: search=yes, ai-input=yes, ai-train=no` (our RAG use is allowed, training is not). Disallow rules use wildcards (`/*?*subcat=`, `/srilanka_online_shopping.jsp?d=d*`), so stdlib `urllib.robotparser` (no wildcard support) is **not** enough.
- Sitemaps: `https://www.kapruka.com/sitemap.xml` → `sitemap_category_root.xml?domain=lk` (65 L1), `..._sub.xml?domain=lk` (484 L2), `..._sub_sub.xml?domain=lk` (1,163 L3), product feeds (`productfeed...domain=lk` 8,777 URLs; `type=pc` 18,091).
- Category URLs: L1 `/lk/online/<l1>`, L2 `/lk/online/<l1>/price/<l2>`, L3 `/lk/online/<l1>/price/<l2>/lanka/<l3>`. Two L1 root URLs contain a **space** (`home lifestyle`, `personalized gifts`) while their sub URLs use `_` (`home_lifestyle/price/...`).
- Listing pages are server-rendered: product cards are `div.catalogueV2Repeater > a[href*="/lk/buyonline/"]` with `data-dfid`, `img[alt]`, `.catalogueV2heading`, `.catalogueV2converted` ("RS.7,690") plus one ld+json `Product` per card. **At most 30 cards per page, no pagination, scrolling loads nothing more** (checked with Playwright). The sub-category menu links (`a[href*="/lk/online/"]`) carry the real names ("Eggless Cakes").
- Product pages (`/lk/buyonline/<slug>/kid/<id>`): meta `product:price:currency = LKR`, `product:price:amount`, `product:brand`, `product:availability`, `product:retailer_item_id`, `product:item_group_id`, `product:google_product_category`, `og:image`; ld+json `Product` (+ `AggregateRating`), `FAQPage` (Q&A); microdata `BreadcrumbList` (`itemprop="name"`); `<h1>` name; `#Tab1 .detailDescription` description; `#Tab2 .detailDescription p > strong` "Key: Value" specs; `.info-item .info-label/.info-value`; `Weight: 2.22 Lbs (1.0 KG)`; `#va_confirmAgeRestricted` (liquor).
- FAQ: `/shop/faq` is an index linking ~22 topic pages (`/shop/cake-faqs/`, `/faq/kids-toys`, …) plus `/shop/returns-refunds-and-other-policies-of-kapruka`, `/contactUs/officeLocations.jsp`, `/contactUs/orderStatus.jsp`, `/online/samedaydelivery`.

## Scope (user decision 2026-12-07)

Big set, 21 L1 categories: `cakes, flowers, chocolates, fruitbaskets, combogifts, giftset, softtoy, toys, perfumes, cosmetics, jewellery, personalized_gifts, baby, food, liquor, clothing, fashion, electronics, books, home_lifestyle, giftvouchers`. **Cap 40 per leaf** (in practice ≤30, the page maximum). These L1s have 967 listing pages, which could give ~15k+ unique products, far above the spec target of 2,000–5,000. User decision (2026-12-07): **about 2,000 products**. So two more caps: `max_products_per_l1: 100` and `max_products_total: 2000`, filled **round-robin across leaves** so every leaf is represented. Tell the user these numbers; they can change them in `config/crawl_scope.yaml`.

Rough run time (1 s polite delay): listings ~1 h, products ~1.5–2 h, images ~40 min, vision ~1.5–3 h (benchmarked in Task 8). Every stage resumes.

## Global Constraints

- No agent frameworks (LangChain, LangGraph, CrewAI, LlamaIndex, AutoGen, Semantic Kernel). Plain Python.
- New dependencies in this phase: `playwright`, `pillow` only (both on the allowed list). Anything else → ask the user first.
- User agent, exactly: `Mozilla/5.0 (compatible; KaprukaGiftConciergeStudentBot/0.1)`.
- Delay between requests to `www.kapruka.com`: `delay_s: 1.0` (+ random jitter 0–1 s). Image CDN (`static2.kapruka.com`): `image_delay_s: 0.5`.
- Follow robots.txt for every URL, including wildcard rules. Never fetch a disallowed URL.
- Only `https://www.kapruka.com/lk/...` category/product pages (LKR prices). Canonical product URL = `https://www.kapruka.com/lk/buyonline/<slug>/kid/<id lowercased>`.
- Real data only: parsers extract, never guess. A missing field is `null` / `[]`, never invented.
- Keys only from `.env` via `get_settings()`; never logged or written to any output file.
- Images and `data/raw/` stay local (gitignored). Committed outputs: `taxonomy_raw.json`, `catalog.json`, `faq_pages.json`, `delivery_rules.json`, `crawl_report.json`, `image_reads.json`.
- Unit tests never touch the network (`make test`); live checks use `@pytest.mark.live`.
- Each task ends green on `make test`; commit with the `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>` trailer.

## Review Focus

1. **A product page with missing parts** (no breadcrumb, no specs tab, no rating, sold out, no ld+json) → the record still saves with `null`/`[]` for those fields; the crawl does not stop. *Test: Task 4 `test_parse_product_minimal_page`.*
2. **The crawl stops half-way (Ctrl+C, crash, laptop sleep)** → re-running skips finished URLs and never writes a product twice. *Tests: Task 5 `test_listings_resume_skips_done`, Task 6 `test_products_resume_and_no_duplicates`.*
3. **The same product under two URLs** (`/buyonline/...` vs `/lk/buyonline/...`, `KID` vs `kid` id case, tracking query) → one catalog record, memberships merged. *Test: Task 4 `test_canonical_product_url`, Task 6 `test_products_resume_and_no_duplicates`.*
4. **Ollama is not running or the model is not pulled** → the vision stage logs one clear message, marks reads `pending`, and every other stage still finishes. *Test: Task 8 `test_vision_unavailable_marks_pending`.*
5. **Odd price text** ("RS.7,690", "Rs 1,250.50", empty, USD on a non-/lk/ page) → numeric `amount` + the page's currency; `price_lkr` only when the currency is LKR. *Test: Task 4 `test_parse_price_variants`.*

---

### Task 1: Dependencies, crawl scope config, robots rules

**Files:**
- Modify: `pyproject.toml` (add `"playwright>=1.45"`, `"pillow>=10"` to `dependencies`), `.gitignore` (add `data/crawl_state/`), `Makefile` (`install` also runs `$(PY) -m playwright install chromium`)
- Create: `config/crawl_scope.yaml`, `src/concierge/crawler/scope.py`, `src/concierge/crawler/robots.py`
- Test: `tests/crawler/__init__.py`, `tests/crawler/test_scope.py`, `tests/crawler/test_robots.py`

**Interfaces:**
- Produces:
  - `CrawlScope` (pydantic, `extra="forbid"`, frozen): `base_url: str`, `user_agent: str`, `delay_s: float`, `jitter_s: float`, `image_delay_s: float`, `timeout_s: float`, `max_retries: int`, `include_l1: list[str]`, `skip_l1: list[str]`, `leaf_cap: int`, `max_products_per_l1: int`, `max_products_total: int`, `images_per_product: int`, `image_max_px: int`, `image_min_px: int`, `raw_snapshots_per_group: int`, `vision: VisionScope` (`enabled: bool`, `read_extra_images: bool`, `timeout_s: float`)
  - `load_scope(path: Path = PROJECT_ROOT / "config/crawl_scope.yaml") -> CrawlScope`
  - `normalize_l1(slug: str) -> str` — `"home lifestyle"`/`"home%20lifestyle"` → `"home_lifestyle"`, lowercase.
  - `RobotsRules.parse(text: str, user_agent: str) -> RobotsRules`; `.allowed(url: str) -> bool`; `.sitemaps: list[str]`; `.content_signal: dict[str, str]`

- [ ] **Step 1: Write failing tests**

```python
# test_scope.py
def test_scope_loads_user_choice():
    s = load_scope()
    assert s.leaf_cap == 40 and s.max_products_per_l1 == 100 and s.max_products_total == 2000
    assert len(s.include_l1) == 21 and "liquor" in s.include_l1 and "home_lifestyle" in s.include_l1
    assert s.user_agent == "Mozilla/5.0 (compatible; KaprukaGiftConciergeStudentBot/0.1)"
    assert not set(s.include_l1) & set(s.skip_l1)

def test_scope_rejects_overlap(tmp_path):  # an L1 both included and skipped -> ValueError
    ...

def test_normalize_l1():
    assert normalize_l1("home lifestyle") == normalize_l1("home%20lifestyle") == "home_lifestyle"
    assert normalize_l1("Personalized Gifts") == "personalized_gifts"

# test_robots.py  (use the real robots.txt saved as tests/fixtures/kapruka/robots.txt in Task 2;
# in this task inline a short excerpt with the same rules)
@pytest.mark.parametrize("path,ok", [
    ("/lk/buyonline/amari-cake/kid/cakeahc00104", True),
    ("/lk/online/cakes", True),
    ("/lk/online/cakes?a=1&subcat=7", False),       # /*?*subcat=
    ("/searchLocal/anything", False),
    ("/srilanka_online_shopping.jsp?d=d5", False),  # trailing * wildcard
    ("/srilanka_online_shopping.jsp?d=x", True),
])
def test_robots_wildcards(rules, path, ok):
    assert rules.allowed("https://www.kapruka.com" + path) is ok

def test_robots_content_signal_and_sitemaps(rules):
    assert rules.content_signal["ai-input"] == "yes" and rules.content_signal["ai-train"] == "no"
    assert "https://www.kapruka.com/sitemap.xml" in rules.sitemaps
```

- [ ] **Step 2: Run** `.venv\Scripts\python -m pytest tests/crawler -v` → FAIL (modules missing).
- [ ] **Step 3: Implement.** `config/crawl_scope.yaml` with the values above (`base_url: https://www.kapruka.com`, `delay_s: 1.0`, `jitter_s: 1.0`, `image_delay_s: 0.5`, `timeout_s: 45`, `max_retries: 3`, `images_per_product: 3`, `image_max_px: 512`, `image_min_px: 100`, `raw_snapshots_per_group: 2`, `vision: {enabled: true, read_extra_images: false, timeout_s: 120}`, `skip_l1` = the spec's default skip list mapped to Kapruka slugs: `services, intimate_essentials, automobile, pharmacy, realestate`, plus a comment listing the remaining L1s not chosen). Robots: group selection = the group for our UA token if any, else `*`; rule matching = longest match wins, `Allow` beats `Disallow` on equal length, `*` → `.*`, trailing `$` anchors; match against path + `?query`.
- [ ] **Step 4: Run** the tests → PASS. `make install` succeeds and `.venv\Scripts\python -m playwright --version` prints a version.
- [ ] **Step 5: Commit** `feat(crawler): crawl scope config and wildcard-aware robots.txt rules`

---

### Task 2: Real fixtures + discover (sitemaps → category tree)

**Files:**
- Create: `scripts/capture_fixtures.py`, `tests/fixtures/kapruka/` (`robots.txt`, `sitemap_index.xml`, `root_lk.xml`, `sub_lk.xml`, `subsub_lk.xml`, `productfeed_lk.xml`, `listing_kapruka_cakes.html`, `product_amari_cake.html`, `product_liquor.html`, `faq_index.html`, `faq_cake.html`), `src/concierge/crawler/discover.py`
- Test: `tests/crawler/test_discover.py`

**Interfaces:**
- Consumes: `RobotsRules`, `normalize_l1`, `CrawlScope` (Task 1).
- Produces:
  - `CategoryNode` (pydantic): `id: str` (path of slugs joined by `/`, e.g. `cakes/kapruka_cakes/eggless_cakes`), `name: str`, `name_source: Literal["slug","menu","breadcrumb"]`, `url: str`, `level: Literal[1,2,3]`, `parent: str | None`, `children: list[str]`
  - `parse_sitemap(xml: str) -> list[str]` (works for `<sitemapindex>` and `<urlset>`, namespaced or not)
  - `build_tree(category_urls: list[str]) -> dict[str, CategoryNode]` — missing parents are created; `name` from slug (`kapruka_cakes` → `Kapruka Cakes`, `home_-and-_garden` → `Home & Garden`).
  - `nodes_in_scope(tree, scope) -> list[CategoryNode]` (all levels under `include_l1`)
  - `leaves(tree, l1: str) -> list[CategoryNode]` (nodes with no children)
  - `async discover(fetcher, scope) -> DiscoverResult` (`tree`, `product_feed_urls: list[str]`) and `save_tree(tree, path=DATA/"taxonomy_raw.json")` / `load_tree(path) -> dict[str, CategoryNode]`

- [ ] **Step 1: Write `scripts/capture_fixtures.py`** (run once, by hand; plain `urllib.request` with the project UA and 1 s sleeps — a dev script, not the crawler). It fetches the URLs above and **trims** each file before saving: sitemaps → first 40 `<url>`/`<sitemap>` entries (keep every `cakes`, `home lifestyle`, `home_lifestyle`, `personalized gifts` entry); HTML → `<head>` meta + ld+json, the breadcrumb `<ol>`, `<h1>`, `#Tab1`–`#Tab3`, `.product-infoRebrand`, the weight block, `#va_confirmAgeRestricted`, the sub-category menu `<ul>`, and the first 3 `.catalogueV2Repeater` cards (with their ld+json). Each fixture < 40 KB. Run it: `.venv\Scripts\python scripts/capture_fixtures.py`.
- [ ] **Step 2: Write failing tests**

```python
def test_build_tree_levels_and_parents(tree):
    n = tree["cakes/kapruka_cakes/eggless_cakes"]
    assert n.level == 3 and n.parent == "cakes/kapruka_cakes" and n.name == "Eggless Cakes"
    assert "cakes/kapruka_cakes/eggless_cakes" in tree["cakes/kapruka_cakes"].children
    assert tree["cakes"].level == 1 and tree["cakes"].parent is None

def test_space_and_underscore_l1_are_one_node(tree):
    assert "home_lifestyle" in tree and "home lifestyle" not in tree
    assert all(c.startswith("home_lifestyle/") for c in tree["home_lifestyle"].children)

def test_slug_names():
    assert build_tree(["https://www.kapruka.com/lk/online/books/price/home_-and-_garden"])["books/home_-and-_garden"].name == "Home & Garden"

def test_parse_sitemap_index_and_urlset():
    assert any("sitemap_category_root" in u for u in parse_sitemap(fx("sitemap_index.xml")))
    assert all("/lk/buyonline/" in u for u in parse_sitemap(fx("productfeed_lk.xml")))

def test_nodes_in_scope_excludes_other_l1(tree, scope):
    assert {n.id.split("/")[0] for n in nodes_in_scope(tree, scope)} <= set(scope.include_l1)

def test_discover_skips_robots_disallowed(fake_fetcher, scope):  # fake fetcher serves the fixtures
    ...  # a category URL with ?subcat= in the sitemap does not appear in the tree
```

- [ ] **Step 3: Run** → FAIL. **Step 4: Implement** `discover.py` (`discover` fetches robots → sitemap index → the three `domain=lk` category sitemaps + `productfeed...domain=lk` feeds, using `fetcher.fetch_text`). URL → slugs: strip `/lk/online/`, URL-decode, split on `/price/` and `/lanka/`, `normalize_l1` the first slug. **Step 5: Run** → PASS.
- [ ] **Step 6: Commit** `feat(crawler): real Kapruka fixtures and sitemap discovery into a category tree`

---

### Task 3: PoliteFetcher (the only network code)

**Files:**
- Create: `src/concierge/crawler/fetch.py`
- Test: `tests/crawler/test_fetch.py`, `tests/crawler/fakes.py`

**Interfaces:**
- Consumes: `CrawlScope`, `RobotsRules`.
- Produces:
  - `class FetchError(Exception)` (`url`, `status: int | None`, `reason: str`); `class Disallowed(FetchError)`
  - `class PoliteFetcher` — `async __aenter__/__aexit__` (starts Playwright, one Chromium browser, one page, one `APIRequestContext`, all with the scope UA); `async fetch_text(url) -> str`, `async fetch_bytes(url) -> bytes`, `async render_html(url, *, wait_selector: str | None = None) -> str`; `stats: FetchStats` (`attempted`, `succeeded`, `failed`, `retries`, `by_status: dict[int,int]`).
  - Constructor: `PoliteFetcher(scope, robots: RobotsRules | None = None, *, transport: Transport | None = None, sleep=asyncio.sleep, clock=time.monotonic, rng=random.random)`. `Transport` is a Protocol with the three async methods (raw, no politeness); the default is the Playwright transport; tests pass `FakeTransport`.
  - `tests/crawler/fakes.py`: `FakeTransport(pages: dict[str, str | bytes | Exception | int])` — an `int` value means "HTTP status error"; records `calls: list[str]`. `FakeFetcher = lambda pages, scope: PoliteFetcher(scope, robots, transport=FakeTransport(pages), sleep=no_sleep)`.

- [ ] **Step 1: Failing tests**

```python
async def test_waits_delay_between_requests_same_host(...):
    # two fetch_text calls; recorded sleeps sum >= scope.delay_s (jitter rng=lambda: 0)
async def test_image_host_uses_image_delay(...):
async def test_retries_transient_then_succeeds(...):   # 503, 503, "ok" -> "ok", stats.retries == 2, backoff 1s then 2s
async def test_no_retry_on_404(...):                   # raises FetchError(status=404) after 1 call
async def test_disallowed_url_never_reaches_transport(...):  # raises Disallowed, transport.calls == []
async def test_gives_up_after_max_retries(...):        # 4 calls total for max_retries=3, then FetchError
```

  (use `pytest`'s built-in `asyncio` via `asyncio.run` inside sync tests — no new pytest plugin.)
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** Retry on status 429/5xx, timeouts and connection errors; backoff `2**attempt` s (honour `Retry-After` when given). Per-host last-request time; wait `delay - elapsed + jitter`. Playwright transport: `render_html` = `page.goto(url, wait_until="domcontentloaded", timeout)`, optional `wait_for_selector`, then `page.content()`; block `image`, `font`, `media` resources with `page.route` (speed). `fetch_text/bytes` via `APIRequestContext.get`; status ≥ 400 → error.
- [ ] **Step 4: Run** → PASS. Add `tests/crawler/test_fetch_live.py` (`@pytest.mark.live`): fetch `robots.txt` and render one listing page; assert ≥ 1 card.
- [ ] **Step 5: Commit** `feat(crawler): polite Playwright fetcher with robots, delay, retries and timeouts`

---

### Task 4: Parsers (listing card, product page, price, canonical URL)

**Files:**
- Create: `src/concierge/crawler/parsers.py`
- Test: `tests/crawler/test_parsers.py`

**Interfaces:**
- Produces:
  - `canonical_product_url(url: str) -> str | None` (None if not a product URL)
  - `parse_price(text: str | None) -> float | None`
  - `ListingCard` (pydantic): `url`, `product_id`, `name`, `price_lkr: float | None`, `image_url: str | None`
  - `ListingPage`: `cards: list[ListingCard]`, `menu_names: dict[str, str]` (category URL → anchor text), `breadcrumb: list[str]`
  - `parse_listing(html: str, page_url: str) -> ListingPage`
  - `parse_product(html: str, url: str) -> dict` — returns exactly the `catalog.json` keys from the spec (§7 Phase 1) that come from the page, plus `age_restricted: bool | None` and `weight: str | None`. Not filled here (later stages): `listing_memberships`, `image_paths`, `image_status`, `image_read`.
  - Helpers (private): a small `html.parser.HTMLParser` subclass that builds a light element tree with `find_all(tag, cls=..., attrs=...)` and `text()`; ld+json extraction (tolerant `json.loads`, skip broken blocks).

- [ ] **Step 1: Failing tests** (fixtures from Task 2)

```python
def test_parse_product_amari(product):  # product = parse_product(fx("product_amari_cake.html"), URL)
    assert product["id"] == "cakeahc00104" and product["sku"] == "CAKEAHC00104"
    assert product["name"] == "Amari Double Devilled Chocolate Cake"
    assert product["price"] == {"amount": 10290.0, "currency": "LKR"} and product["price_lkr"] == 10290.0
    assert product["brand"] == "Amari" and product["availability"] == "in_stock"
    assert product["google_product_category_id"] == "1876"
    assert product["category_path"][:2] == ["Cakes", "Amari Colombo"]
    assert product["category"] == "Cakes" and product["subcategory"] == "Amari Colombo"
    assert product["specs"]["Key Ingredients"] == "Cake Flour, Sugar"
    assert product["specs"]["Cake Base"] == "Chocolate Base"
    assert product["weight"] == "2.22 Lbs (1.0 KG)"
    assert len(product["qa"]) >= 5 and product["qa"][0]["q"].endswith("?")
    assert product["image_url"].startswith("https://static2.kapruka.com/")
    assert product["description"] and "Home" not in product["category_path"]

def test_parse_product_minimal_page():   # Review Focus 1: <html><head><title>x</title></head><body><h1>X</h1></body></html>
    p = parse_product(MINIMAL, URL)
    assert p["name"] == "X" and p["category_path"] == [] and p["specs"] == {} and p["qa"] == []
    assert p["price"] is None and p["rating"] is None and p["availability"] == "unknown"

@pytest.mark.parametrize("text,amount", [("RS.7,690", 7690.0), ("Rs 1,250.50", 1250.5), ("10290", 10290.0), ("", None), (None, None), ("call us", None)])
def test_parse_price_variants(text, amount): assert parse_price(text) == amount

def test_usd_page_keeps_currency_and_no_lkr():  # meta currency USD -> price_lkr None
def test_liquor_age_restricted(): assert parse_product(fx("product_liquor.html"), URL2)["age_restricted"] is True

def test_canonical_product_url():
    a = canonical_product_url("https://www.kapruka.com/buyonline/amari-x/kid/cakeAHC00104?ref=abc")
    assert a == canonical_product_url("https://www.kapruka.com/lk/buyonline/amari-x/kid/cakeahc00104")
    assert a == "https://www.kapruka.com/lk/buyonline/amari-x/kid/cakeahc00104"
    assert canonical_product_url("https://www.kapruka.com/lk/online/cakes") is None

def test_parse_listing(listing):
    assert len(listing.cards) == 3 and listing.cards[0].price_lkr == 7690.0
    assert listing.cards[0].url.startswith("https://www.kapruka.com/lk/buyonline/")
    assert listing.menu_names["https://www.kapruka.com/lk/online/cakes/price/kapruka_cakes/lanka/eggless_cakes"] == "Eggless Cakes"
```

- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** Source priority (spec: structured first): meta tags → ld+json `Product` → page HTML. `availability`: `"in stock"`/`InStock` → `in_stock`, `"out of stock"`/`OutOfStock`/"Sold Out" text → `out_of_stock`, else `unknown`. `id` = the `kid` id lowercased; `sku` = `product:retailer_item_id` upper-cased (fallback: id upper). `category_path` = breadcrumb names minus "Home". Specs = `#Tab2 p > strong "Key:"` pairs + `.info-item` label/value pairs (first value wins). `qa` from ld+json `FAQPage`, fallback `#Tab3` accordion. `rating`/`review_count` from `AggregateRating`. `image_urls` = og:image + ld+json images + `additionalImages` URLs, de-duplicated, order kept. `image_alt` = main `img[alt]` if present. `original_price`/`discount_pct` only when the page shows a market price. `scraped_at` = UTC ISO-8601.
- [ ] **Step 4: Run** → PASS. **Step 5: Commit** `feat(crawler): stdlib parsers for Kapruka listing and product pages`

---

### Task 5: Listing crawler + product selection

**Files:**
- Create: `src/concierge/crawler/listing_crawler.py`, `src/concierge/crawler/store.py`
- Test: `tests/crawler/test_store.py`, `tests/crawler/test_listing_crawler.py`

**Interfaces:**
- Consumes: `PoliteFetcher.render_html`, `parse_listing`, `nodes_in_scope`, `leaves`, `CategoryNode`, `CrawlScope`.
- Produces:
  - `store.JsonlCheckpoint(path)` — `.done_keys() -> set[str]`, `.append(record: dict, key: str)` (writes one line + flush + fsync), `.records() -> Iterator[dict]` (skips a broken last line from a crash); `store.write_json_atomic(path, obj)` (temp file + `os.replace`). `DATA_DIR = PROJECT_ROOT / "data"`, `STATE_DIR = DATA_DIR / "crawl_state"`.
  - `async crawl_listings(fetcher, tree, scope, ckpt: JsonlCheckpoint) -> None` — one record per listing page: `{"listing_id", "url", "listing_name", "cards": [ListingCard...], "menu_names": {...}, "error": str|None}`. Listing name = `" > ".join(names of node and ancestors)`, e.g. `"Cakes > Kapruka Cakes > Eggless Cakes"`.
  - `apply_menu_names(tree, records) -> dict[str, CategoryNode]` — sets `name` + `name_source="menu"` for nodes whose URL appears in any page's `menu_names`.
  - `memberships(records) -> dict[str, list[str]]` — canonical product URL → sorted unique listing names.
  - `select_products(records, tree, scope) -> list[str]` — canonical URLs, capped, round-robin.

- [ ] **Step 1: Failing tests**

```python
def test_checkpoint_resume_and_broken_last_line(tmp_path): ...
def test_listings_resume_skips_done(...):        # Review Focus 2: 2nd run -> transport.calls only for new pages
def test_listing_error_recorded_not_raised(...): # 500 on one page -> record with error, others continue
def test_memberships_merge_across_listings(...): # same product in 2 listings -> both names
def test_select_caps_and_round_robin():
    # 1 L1, leaves A (50 cards) and B (5 cards), leaf_cap=40, max_per_l1=20
    # -> 20 URLs, B's 5 all included (round-robin), A contributes 15
def test_select_respects_total_cap(): ...       # max_products_total
def test_select_dedupes_product_in_two_leaves(): ...
```

- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** Crawl every in-scope node (L1, L2, L3 — the parent pages add membership names like "Cakes > Top Sellers"), wait selector `div.catalogueV2Repeater`, scroll once to the bottom (lazy-load safety; the page has no "load more"). Selection: leaves only, first `leaf_cap` cards per leaf in page order, then round-robin across that L1's leaves until `max_products_per_l1`, L1s in `include_l1` order, stop at `max_products_total`.
- [ ] **Step 4: Run** → PASS. **Step 5: Commit** `feat(crawler): listing crawler with memberships, round-robin selection and resume`

---

### Task 6: Product crawler + catalog.json

**Files:**
- Create: `src/concierge/crawler/product_crawler.py`
- Test: `tests/crawler/test_product_crawler.py`

**Interfaces:**
- Consumes: `PoliteFetcher.render_html`, `parse_product`, `canonical_product_url`, `JsonlCheckpoint`, `write_json_atomic`, `memberships`.
- Produces:
  - `async crawl_products(fetcher, urls: list[str], scope, ckpt) -> None` — checkpoint key = canonical URL; record = parsed product or `{"url", "error"}`. Saves the raw HTML of the first `raw_snapshots_per_group` products per `item_group` to `data/raw/{id}.html`.
  - `build_catalog(product_records, memberships, image_records, image_reads) -> list[dict]` — de-dup by `sku` then URL (first wins; memberships merged), attaches `listing_memberships`, `image_paths`, `image_status`, `image_read` (image parts may be empty → `[]`, `"missing"`, `null`). Sorted by `id`.
  - `write_catalog(catalog, path=DATA_DIR/"catalog.json")`

- [ ] **Step 1: Failing tests**: `test_products_resume_and_no_duplicates` (Review Focus 2 + 3: URL variants of one product + a re-run → one record, transport called once per canonical URL); `test_failed_product_recorded`; `test_build_catalog_attaches_memberships_and_defaults`; `test_raw_snapshot_limit_per_group`.
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement** (wait selector `h1`). **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat(crawler): product crawler and catalog builder with SKU/URL de-duplication`

---

### Task 7: Image download, resize, de-duplicate

**Files:**
- Create: `src/concierge/crawler/images.py`
- Test: `tests/crawler/test_images.py`

**Interfaces:**
- Consumes: `PoliteFetcher.fetch_bytes`, `JsonlCheckpoint`, `CrawlScope` (`images_per_product`, `image_max_px`, `image_min_px`).
- Produces:
  - `process_image(data: bytes, max_px: int, min_px: int) -> tuple[bytes, str] | None` — returns `(jpeg_bytes, sha256_hex of the jpeg)`; `None` if not decodable or smaller than `min_px` on either side.
  - `async download_images(fetcher, catalog_records, scope, ckpt, images_dir=DATA_DIR/"images") -> None` — record per product: `{"id", "image_paths": [...], "image_hashes": [...], "image_status": "ok|missing|failed"}`; files `data/images/{id}_{n}.jpg`; a hash already saved → reuse that path, no new file.

- [ ] **Step 1: Failing tests** (make images with Pillow in the test): RGBA PNG 1000×800 → JPEG max side 512, aspect kept; 80×80 → `None`; garbage bytes → `None`; two products with the same picture → one file, both paths point to it; product with no `image_urls` → `missing`; all downloads 404 → `failed`; resume skips done ids.
- [ ] **Step 2–4:** Run → FAIL, implement (`Image.thumbnail`, `convert("RGB")`, `quality=88`), run → PASS.
- [ ] **Step 5: Commit** `feat(crawler): image download with resize, size filter and hash de-duplication`

---

### Task 8: Vision image reader (Ollama) + speed benchmark

**Files:**
- Create: `src/concierge/crawler/image_reader.py`, `scripts/bench_vision.py`
- Modify: `src/concierge/llm/prompts.py` (register `kapruka-image-read` v1)
- Test: `tests/crawler/test_image_reader.py`, `tests/crawler/test_image_reader_live.py` (`live`)

**Interfaces:**
- Consumes: `get_settings().env` (`vision_provider`, `vision_model`, `ollama_host`, `gemini_api_key`), `JsonlCheckpoint`/`write_json_atomic`, `tests/fakes.FakeSDK` pattern.
- Produces:
  - `ImageRead` (pydantic): `caption: str`, `visible_items: list[str]`, `colours: list[str]`, `possible_allergens: list[str]`, `text_on_product: str | None`, `style: list[str]`, `confidence: float` (0–1, clamped)
  - `class VisionUnavailable(Exception)`
  - `VisionReader(settings, sdk_client=None)` — `.check() -> None` (raises `VisionUnavailable` with a plain message, e.g. "Ollama is not running at http://localhost:11434" or "model qwen2.5vl:3b is not pulled: run `ollama pull qwen2.5vl:3b`"); `.read(jpeg: bytes) -> ImageRead | None` (JSON mode, pydantic validate, one retry with the error, then `None`). Ollama path: `openai.OpenAI(base_url=f"{ollama_host}/v1", api_key="ollama")`; Gemini path: the Gemini OpenAI-compatible base URL with `GEMINI_API_KEY`. Image sent as `data:image/jpeg;base64,...`. Traced with `@tracing.observe(name="image_read", as_type="generation")`.
  - `ImageReadCache(path=DATA_DIR/"image_reads.json")` — `get(sha) -> dict | None`, `put(sha, read: ImageRead | None, model: str, seconds: float)`, `save()` (atomic, every 20 puts and at the end). Entry: `{"read": {...} | null, "model", "seconds", "status": "ok|invalid"}`.
  - `read_images(reader, image_records, cache, scope) -> VisionStats` (`read`, `cached`, `invalid`, `pending`, `avg_seconds`) — main image only unless `read_extra_images`.
  - The prompt text (exact, register in `prompts.py`): "You look at one product photo from Kapruka, a Sri Lankan gift shop. Describe ONLY what you can see. Do not guess hidden ingredients. If you are not sure about a list, return []. Return JSON with keys: caption (one sentence), visible_items, colours, possible_allergens (only allergens you can clearly see, e.g. nuts on top), text_on_product (or null), style, confidence (0 to 1)."

- [ ] **Step 1: Failing tests**: valid JSON → `ImageRead`; invalid then valid → retry used once; invalid twice → `None` + cache status `invalid`; same hash twice → SDK called once (cache); `test_vision_unavailable_marks_pending` (Review Focus 4: `check()` raises → `read_images` returns `pending == n`, no exception, one warning); confidence 1.7 → 1.0.
- [ ] **Step 2–4:** Run → FAIL, implement, run → PASS.
- [ ] **Step 5: Benchmark (needs Ollama).** When the user's Ollama install is done: `ollama pull qwen2.5vl:3b` (ask the user first: ~3 GB). Then `.venv\Scripts\python scripts/bench_vision.py --n 20` on 20 already-downloaded images (or 20 product images fetched for the test) → prints seconds/image, % valid JSON, and "estimated total for N images: X h". Show the user. If > 6 s/image, try `moondream` and/or set `include_families_first` order (spec: food, flowers, hampers, toys first). Record the choice in `.env` (`VISION_MODEL`) and in README Assumptions.
- [ ] **Step 6: Commit** `feat(crawler): vision image reader with hash cache, retry and Ollama/Gemini support`

---

### Task 9: FAQ / policy crawler + delivery rules

**Files:**
- Create: `src/concierge/crawler/faq_crawler.py`, `src/concierge/crawler/html_markdown.py`, `src/concierge/crawler/delivery_rules.py`
- Test: `tests/crawler/test_html_markdown.py`, `tests/crawler/test_faq_crawler.py`, `tests/crawler/test_delivery_rules.py`

**Interfaces:**
- Consumes: `PoliteFetcher.render_html`, `write_json_atomic`.
- Produces:
  - `html_to_markdown(html: str, base_url: str) -> str` — drops `script, style, nav, header, footer, form, noscript, svg` and elements whose class contains `menu`/`breadcrumb`; `h1–h4` → `#`…, `p`, `li` → `- `, `a` → `[text](absolute url)`, `strong/b` → `**`, tables → `| a | b |` rows; collapses blank lines.
  - `FAQ_SEED_URLS: list[str]` = `/shop/faq`, `/shop/returns-refunds-and-other-policies-of-kapruka`, `/contactUs/officeLocations.jsp`, `/contactUs/orderStatus.jsp`, `/online/samedaydelivery`.
  - `faq_links(index_html) -> list[str]` — links under `/shop/` or `/faq/` whose path contains `faq` (absolute, de-duplicated, broken `href`s like `www.kapruka.com/...%20target=` repaired or dropped).
  - `async crawl_faq(fetcher) -> list[dict]` → `data/faq_pages.json` entries `{"url", "title", "section", "markdown", "scraped_at"}`; `section` = `faq | returns | offices | tracking | delivery` from the URL.
  - `DISTRICTS: tuple[str, ...]` (the 25 Sri Lankan districts, official spelling).
  - `build_delivery_rules(faq_pages) -> dict` → `data/delivery_rules.json`: `{"districts": [{"district", "deliverable": bool, "same_day": bool | None, "notes": str | None, "source": url | "assumption"}], "general": [{"rule", "source"}], "built_at"}`. Only facts found in the crawled pages get a URL source; everything else `"source": "assumption"` with a short note (CLAUDE.md: assumptions are marked).

- [ ] **Step 1: Failing tests**: markdown from `faq_cake.html` fixture has a `#` heading and at least one question line, no `<script>` text, no menu links; `faq_links(fx("faq_index.html"))` contains `https://www.kapruka.com/shop/cake-faqs/` and has no duplicates; delivery rules: 25 districts, unique; a page saying "same day delivery … Colombo" sets Colombo `same_day=True` with that page's URL; a district never mentioned → `source == "assumption"`.
- [ ] **Step 2–4:** Run → FAIL, implement, run → PASS.
- [ ] **Step 5: Commit** `feat(crawler): FAQ/policy crawler to Markdown and delivery_rules.json`

---

### Task 10: `run.py` CLI, crawl report, Makefile

**Files:**
- Create: `src/concierge/crawler/run.py`, `src/concierge/crawler/report.py`
- Modify: `Makefile` (`crawl:` → `$(PY) -m concierge.crawler.run --stage all`; add `crawl-sample:` → `--stage all --sample 30`)
- Test: `tests/crawler/test_report.py`, `tests/crawler/test_run.py`

**Interfaces:**
- Consumes: everything above.
- Produces:
  - CLI: `python -m concierge.crawler.run --stage {discover,listings,products,images,vision,faq,catalog,report,all} [--sample N] [--fresh]`. `--sample N` limits selected products to N (for a quick end-to-end check); `--fresh` deletes `data/crawl_state/` after a yes/no prompt. Each stage logs start, progress every 50 items (done / total, ETA) and end.
  - `build_report(tree, listing_records, product_records, image_records, vision_stats, faq_pages, fetch_stats, started_at, finished_at) -> dict` → `data/crawl_report.json` with: `category_tree` (nodes per level, in-scope nodes), `pages` (`attempted`, `succeeded`, `failed`, `success_rate`) for listings / products / images / faq, `products_per_l1`, `field_completeness` (overall **and per L1**, % non-empty for `category_path`, `specs`, `brand`, `price_lkr`, `description`, `qa`, `rating`, `image_paths`, `image_read`), `image_read` (`model`, `avg_seconds`, `invalid`, `pending`), `errors` (first 20 + count by type), `total_seconds`.

- [ ] **Step 1: Failing tests**: report percentages on a 3-product toy catalog (e.g. specs 2/3 → 66.7); per-L1 split; `run --stage catalog` on fixture checkpoints writes a valid `catalog.json` whose every record has all spec keys; `--sample 2` selects 2.
- [ ] **Step 2–4:** Run → FAIL, implement, run → PASS.
- [ ] **Step 5: Live sample run** `make crawl-sample` (≈ 30 products, ~10 min). Check by eye: 3 random records against the live pages (name, LKR price, breadcrumb, specs). Fix parser gaps found, re-run.
- [ ] **Step 6: Commit** `feat(crawler): run CLI with resumable stages and crawl_report.json`

---

### Task 11: Full crawl, notebook 01, README

**Files:**
- Create: `notebooks/01_crawler.ipynb` (built by a scratchpad builder script, same style as notebook 00)
- Modify: `README.md` (Phase 1 status, `make crawl` / `crawl-sample`, scope, run times, Assumptions: vision model, caps, delivery assumptions), `docs/superpowers/plans/2026-12-06-00-roadmap.md` (Phase 1 done + numbers), `tests/test_notebooks_clean.py` (covers notebook 01 automatically if it globs; otherwise add it)
- Commit data: `data/taxonomy_raw.json`, `data/catalog.json`, `data/faq_pages.json`, `data/delivery_rules.json`, `data/crawl_report.json`, `data/image_reads.json`

**Interfaces:**
- Consumes: the data files; `load_tree`, `load_scope`.
- Notebook 01 is **offline** (reads the data files; no crawling, so `make check` stays fast): 1) scope and robots Content-Signal; 2) category tree size per level + the `Cakes > Kapruka Cakes` subtree with siblings; 3) products per L1 table; 4) field completeness per L1 table (from `crawl_report.json`); 5) one full sample product record; 6) 5 image reads next to their captions (image file shown only if present locally — images are not in git); 7) FAQ pages count + one Markdown excerpt; 8) delivery rules: how many districts have a real source vs assumption; 9) run times and success rates. Asserts: catalog has 1,800–2,000 products, every record has a non-null `name` and `url`, ≥ 90 % have `price_lkr`.

- [ ] **Step 1: Full crawl** `make crawl` in the user's terminal (long; tell the user it can be stopped and re-run). If a stage stops, re-run the same command.
- [ ] **Step 2:** Read `crawl_report.json`. If a field is < 50 % filled in an L1 where the site clearly shows it: open that L1's snapshots in `data/raw/`, fix the parser, add a test using a trimmed copy of that snapshot, then re-crawl only that L1's products (`run --stage products --redo-l1 <l1>` drops their checkpoint lines first; add this flag in this step) then `run --stage catalog` and `run --stage report`.
- [ ] **Step 3:** Build and run notebook 01 → `make check` passes (tests + notebooks 00 and 01).
- [ ] **Step 4:** README + roadmap updates. `git status` must not show `data/images/`, `data/raw/` or `data/crawl_state/`.
- [ ] **Step 5: Commit** `feat(crawler): full Kapruka crawl outputs, notebook 01 and crawl report` and push.
- [ ] **Step 6:** Short summary to the user in very simple English (products, categories, completeness, time, vision model) and stop for approval before Phase 2.
