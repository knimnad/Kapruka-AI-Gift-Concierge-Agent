from concierge.crawler.delivery_rules import DISTRICTS, PROVINCE, build_delivery_rules

URL = "https://www.kapruka.com/shop/cake-faqs/"


def page(md: str, url: str = URL) -> dict:
    return {"url": url, "title": "t", "section": "faq", "markdown": md, "scraped_at": "x"}


def test_districts():
    assert len(DISTRICTS) == 25 and len(set(DISTRICTS)) == 25
    assert {"Colombo", "Nuwara Eliya", "Mullaitivu", "Monaragala", "Kegalle"} <= set(DISTRICTS)
    assert set(PROVINCE) == set(DISTRICTS)


def test_rules_from_pages():
    md = ("Kapruka offers islandwide cake delivery across Sri Lanka with same day service in Colombo.\n"
          "To qualify for same day delivery, orders must be placed before the daily cutoff time, which "
          "typically falls between 11 AM and 2 PM on weekdays.\n"
          "Same day delivery is not available in Jaffna.")
    rules = build_delivery_rules([page(md)])
    d = {x["district"]: x for x in rules["districts"]}
    assert len(d) == 25
    assert d["Colombo"]["same_day_available"] is True and d["Colombo"]["source"] == URL
    assert "same day" in d["Colombo"]["notes"].lower()
    assert d["Colombo"]["order_cutoff_hour"] == 11
    assert d["Jaffna"]["same_day_available"] is False and d["Jaffna"]["source"] == URL
    k = d["Kegalle"]
    assert k["source"] == "assumption" and k["same_day_available"] is False and k["deliverable"] is True
    assert "same_day_available" in k["assumed"] and k["province"] == "Sabaragamuwa"
    assert k["standard_delivery_days"] >= 2
    assert any("islandwide" in g["rule"].lower() and g["source"] == URL for g in rules["general"])
    assert any("cutoff" in g["rule"].lower() for g in rules["general"])


def test_no_pages_all_assumptions():
    rules = build_delivery_rules([])
    assert all(x["source"] == "assumption" for x in rules["districts"])
    assert rules["general"] == []
