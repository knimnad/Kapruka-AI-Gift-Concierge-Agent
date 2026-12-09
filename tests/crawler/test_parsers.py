import pytest

from concierge.crawler.parsers import (
    canonical_product_url,
    parse_listing,
    parse_price,
    parse_product,
    specs_from_bullets,
)

from .conftest import BASE, fx

CAKE_URL = f"{BASE}/lk/buyonline/amari-double-devilled-chocolat/kid/cakeahc00104"
LIQUOR_URL = f"{BASE}/lk/buyonline/old-keg-whisky-750ml/kid/ef_pc_liqu0v713pod00053"
LISTING_URL = f"{BASE}/lk/online/cakes/price/kapruka_cakes"

CATALOG_KEYS = {
    "id", "sku", "name", "url", "category_path", "category", "subcategory", "sub_subcategory",
    "brand", "seller", "google_product_category_id", "item_group", "price", "price_lkr",
    "original_price", "discount_pct", "availability", "description", "bullets", "specs", "qa",
    "rating", "review_count", "image_url", "image_urls", "image_alt", "weight", "age_restricted",
    "scraped_at",
}


@pytest.fixture(scope="module")
def cake():
    return parse_product(fx("product_amari_cake.html"), CAKE_URL)


@pytest.fixture(scope="module")
def liquor():
    return parse_product(fx("product_liquor.html"), LIQUOR_URL)


def test_parse_product_amari(cake):
    assert set(cake) == CATALOG_KEYS
    assert cake["id"] == "cakeahc00104" and cake["sku"] == "CAKEAHC00104"
    assert cake["url"] == CAKE_URL
    assert cake["name"] == "Amari Double Devilled Chocolate Cake"
    assert cake["price"] == {"amount": 10290.0, "currency": "LKR"} and cake["price_lkr"] == 10290.0
    assert cake["brand"] == "Amari" and cake["availability"] == "in_stock"
    assert cake["google_product_category_id"] == "1876" and cake["item_group"] == "cakes"
    assert cake["category_path"] == ["Cakes", "Amari Colombo", "General"]
    assert (cake["category"], cake["subcategory"], cake["sub_subcategory"]) == ("Cakes", "Amari Colombo", "General")
    assert cake["specs"]["Key Ingredients"] == "Cake Flour, Sugar"
    assert cake["specs"]["Cake Base"] == "Chocolate Base"
    assert cake["specs"]["Serving Size"] == "Approx 6 People - 1kg"
    assert cake["weight"] == "2.22 Lbs (1.0 KG)" and cake["specs"]["Weight"] == "2.22 Lbs (1.0 KG)"
    assert cake["rating"] == 4.7 and cake["review_count"] == 46
    assert len(cake["qa"]) == 7
    assert cake["qa"][0]["q"] == "Can I include a personalized message with the cake delivery?"
    assert cake["qa"][0]["a"].startswith("Yes, Kapruka allows")
    assert cake["description"].startswith("Enjoy same-day") and "chocolate enthusiasts" in cake["description"]
    assert "Two rich chocolate sponge layers with a bold double-devil chocolate coating" in cake["bullets"]
    assert not any(b in cake["description"] for b in cake["bullets"][1:3])  # bullets are not repeated
    assert cake["age_restricted"] is False
    assert cake["seller"] is None
    assert cake["scraped_at"].endswith("+00:00")


def test_product_images(cake):
    assert cake["image_url"] == cake["image_urls"][0]
    assert all(u.startswith("https://static2.kapruka.com/") for u in cake["image_urls"])
    assert not any("pending_" in u for u in cake["image_urls"])  # placeholders skipped
    assert len(cake["image_urls"]) == len(set(cake["image_urls"]))
    assert cake["image_alt"] == "Amari Double Devilled Chocolate Cake"


def test_liquor_page(liquor):
    assert liquor["age_restricted"] is True
    assert liquor["availability"] == "out_of_stock"  # meta is empty, ld+json says OutOfStock
    assert liquor["category_path"] == ["Liquor", "Local Liquor"]  # the partner crumb is the seller
    assert liquor["seller"] == "Wine-World-PVT-Ltd"
    assert liquor["sku"] == "EF_PC_LIQU0V713POD00053" and liquor["price_lkr"] == 7500.0
    # Partner photos are served through Kapruka's CDN; the gallery (3 photos) comes first.
    assert liquor["image_url"].startswith("https://static2.kapruka.com/")
    assert liquor["image_url"].endswith("liqu0v713p00053_1.jpg")
    assert sum("liqu0v713p00053_" in u for u in liquor["image_urls"]) == 4  # 3 gallery + og:image


def test_parse_product_minimal_page():
    p = parse_product("<html><head><title>x</title></head><body><h1> X </h1></body></html>", CAKE_URL)
    assert set(p) == CATALOG_KEYS
    assert p["name"] == "X" and p["id"] == "cakeahc00104" and p["sku"] == "CAKEAHC00104"
    assert p["category_path"] == [] and p["category"] is None and p["specs"] == {} and p["qa"] == []
    assert p["price"] is None and p["price_lkr"] is None and p["rating"] is None
    assert p["availability"] == "unknown" and p["image_url"] is None and p["image_urls"] == []
    assert p["description"] is None and p["bullets"] == [] and p["weight"] is None


def test_broken_ld_json_is_skipped():
    html = fx("product_amari_cake.html").replace('"@type":"FAQPage"', '"@type":"FAQPage",,,', 1)
    p = parse_product(html, CAKE_URL)
    assert p["name"] == "Amari Double Devilled Chocolate Cake" and p["price_lkr"] == 10290.0


@pytest.mark.parametrize(
    "text,amount",
    [("RS.7,690", 7690.0), ("Rs 1,250.50", 1250.5), ("10290", 10290.0), ("LKR 3,000.00", 3000.0),
     ("", None), (None, None), ("call us", None), ("0", None)],
)
def test_parse_price_variants(text, amount):
    assert parse_price(text) == amount


def test_usd_page_keeps_currency_and_no_lkr():
    html = fx("product_amari_cake.html").replace('content="LKR"', 'content="USD"').replace(
        'content="10290"', 'content="31.50"'
    ).replace('"priceCurrency": "LKR"', '"priceCurrency": "USD"').replace('"price": "10290"', '"price": "31.50"')
    p = parse_product(html, CAKE_URL)
    assert p["price"] == {"amount": 31.5, "currency": "USD"} and p["price_lkr"] is None


def test_market_price_gives_discount():
    html = fx("product_amari_cake.html").replace(
        "<h1>", '<div class="marketPrice"><del>RS.12,000</del></div><h1>', 1
    )
    p = parse_product(html, CAKE_URL)
    assert p["original_price"] == 12000.0 and p["discount_pct"] == 14.2


def test_canonical_product_url():
    a = canonical_product_url("https://www.kapruka.com/buyonline/amari-x/kid/cakeAHC00104?ref=abc")
    assert a == canonical_product_url("https://www.kapruka.com/lk/buyonline/amari-x/kid/cakeahc00104")
    assert a == "https://www.kapruka.com/lk/buyonline/amari-x/kid/cakeahc00104"
    assert canonical_product_url("https://www.kapruka.com/lk/buyonline/amari-x/kid/cakeahc00104/") == a
    assert canonical_product_url("https://www.kapruka.com/lk/online/cakes") is None
    assert canonical_product_url("https://evil.example/lk/buyonline/x/kid/y") is None


def test_parse_listing():
    page = parse_listing(fx("listing_kapruka_cakes.html"), LISTING_URL)
    assert len(page.cards) == 3
    c = page.cards[0]
    assert c.url == f"{BASE}/lk/buyonline/christmas-winter-wonderland-vi/kid/cake00ka002008"
    assert c.product_id == "cake00ka002008"
    assert c.name == "Christmas Winter Wonderland Village Ribbon Cake" and c.price_lkr == 7690.0
    assert c.image_url.startswith("https://static2.kapruka.com/")
    menu = page.menu_names
    assert menu[f"{BASE}/lk/online/cakes/price/kapruka_cakes/lanka/birthday"] == "Birthday"
    assert menu[f"{BASE}/lk/online/cakes/price/kapruka_cakes/lanka/love_and_romance"] == "Love And Romance"
    assert page.breadcrumb == ["cakes", "kapruka cakes"]


def test_parse_listing_keeps_product_links_outside_cards():
    html = ('<html><body><div class="catalogueV2Repeater"><a href="/lk/buyonline/c/kid/cake1">C</a></div>'
            '<a href="/lk/buyonline/old-keg/kid/ef_pc_liqu0v713pod00053">Old Keg</a>'
            '<a href="/lk/buyonline/c/kid/cake1">again</a><a href="/lk/online/liquor">menu</a></body></html>')
    page = parse_listing(html, LISTING_URL)
    assert [c.product_id for c in page.cards] == ["cake1"]
    assert page.product_links == [f"{BASE}/lk/buyonline/old-keg/kid/ef_pc_liqu0v713pod00053"]


def test_parse_listing_empty_page():
    page = parse_listing("<html><body><p>Please confirm your age</p></body></html>", LISTING_URL)
    assert page.cards == [] and page.menu_names == {}


def test_specs_from_labelled_bullets():
    bullets = ["Net weight: 80g chocolate bar", "Material:Made from durable ABS+PP", "Smooth milk chocolate",
               "Ingredients: Sugar, cocoa butter, milk powder", "Size:  16x16 inches",
               "Perfect for birthdays, anniversaries and every other day: yes", "Time: 10:30 am",
               "Note:", "material: duplicate"]
    assert specs_from_bullets(bullets) == {
        "Net weight": "80g chocolate bar",
        "Material": "Made from durable ABS+PP",
        "Ingredients": "Sugar, cocoa butter, milk powder",
        "Size": "16x16 inches",
        "Time": "10:30 am",
    }  # sentences with a colon (long "key") and empty values are not specs; first key wins (any case)
