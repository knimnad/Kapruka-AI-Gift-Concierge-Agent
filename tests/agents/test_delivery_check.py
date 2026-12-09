"""delivery_check: deterministic delivery feasibility (CLAUDE.md Phase 3 Logistics, design §5.5)."""
from __future__ import annotations

from datetime import date, datetime
from zoneinfo import ZoneInfo

from concierge.tools.delivery_check import delivery_check, load_delivery_rules, normalise_district

TZ = ZoneInfo("Asia/Colombo")
RULES = {
    "Colombo": {"district": "Colombo", "deliverable": True, "same_day_available": True, "standard_delivery_days": 1,
                "perishables_allowed": True, "order_cutoff_hour": 11, "source": "https://www.kapruka.com/x",
                "assumed": ["standard_delivery_days"]},
    "Kalutara": {"district": "Kalutara", "deliverable": True, "same_day_available": False, "standard_delivery_days": 2,
                 "perishables_allowed": True, "order_cutoff_hour": 14, "source": "assumption", "assumed": []},
    "Jaffna": {"district": "Jaffna", "deliverable": True, "same_day_available": False, "standard_delivery_days": 3,
               "perishables_allowed": False, "order_cutoff_hour": 14, "source": "assumption", "assumed": []},
}
DAY = date(2026, 12, 9)


def at(hour: int) -> datetime:
    return datetime(2026, 12, 9, hour, 0, tzinfo=TZ)


def test_colombo_same_day_before_cutoff():
    r = delivery_check("Colombo", perishable=True, target_date=DAY, now=at(10), rules=RULES)
    assert r.feasible and r.same_day and r.earliest_date == DAY
    assert r.source == "https://www.kapruka.com/x" and r.assumed == ["standard_delivery_days"]


def test_colombo_after_cutoff_is_tomorrow():
    r = delivery_check("Colombo", perishable=True, target_date=DAY, now=at(12), rules=RULES)
    assert not r.feasible and r.earliest_date == date(2026, 12, 10) and not r.same_day


def test_two_day_district_cutoff_adds_a_day():
    assert delivery_check("Kalutara", perishable=False, target_date=None, now=at(10), rules=RULES).earliest_date == date(2026, 12, 11)
    assert delivery_check("Kalutara", perishable=False, target_date=None, now=at(15), rules=RULES).earliest_date == date(2026, 12, 12)


def test_jaffna_perishable_not_allowed():
    r = delivery_check("Jaffna", perishable=True, target_date=date(2026, 12, 20), now=at(9), rules=RULES)
    assert not r.feasible and "perishable" in r.reason.lower()


def test_jaffna_tomorrow_too_soon():
    r = delivery_check("Jaffna", perishable=False, target_date=date(2026, 12, 10), now=at(9), rules=RULES)
    assert not r.feasible and r.earliest_date == date(2026, 12, 12)


def test_unknown_district():
    r = delivery_check("Negombo", perishable=False, target_date=None, now=at(9), rules=RULES)
    assert not r.feasible and r.reason == "unknown district" and r.district is None


def test_no_target_date_is_feasible():
    r = delivery_check("Kalutara", perishable=True, target_date=None, now=at(9), rules=RULES)
    assert r.feasible and r.earliest_date == date(2026, 12, 11)


def test_naive_now_is_read_as_colombo_time():
    r = delivery_check("Colombo", perishable=True, target_date=DAY, now=datetime(2026, 12, 9, 10), rules=RULES)
    assert r.same_day


def test_utc_now_converted_to_colombo():
    # 05:00 UTC is 10:30 in Colombo, before the 11:00 cut-off
    r = delivery_check("Colombo", perishable=True, target_date=DAY, now=datetime(2026, 12, 9, 5, 0, tzinfo=ZoneInfo("UTC")), rules=RULES)
    assert r.same_day


def test_normalise_district():
    assert normalise_district("Colombo 07", RULES) == "Colombo"
    assert normalise_district("jaffna town", RULES) == "Jaffna"
    assert normalise_district("Negombo", RULES) is None
    assert normalise_district(None, RULES) is None


def test_normalise_district_spelling_variants():
    rules = load_delivery_rules()
    cases = {"Moneragala": "Monaragala", "send it to trinco": "Trincomalee", "Nuwara-Eliya": "Nuwara Eliya",
             "nuwaraeliya": "Nuwara Eliya", "Mullativu": "Mullaitivu", "Kilinochi": "Kilinochchi",
             "Rathnapura": "Ratnapura", "Kegalla": "Kegalle", "Batticoloa": "Batticaloa",
             "Polonaruwa": "Polonnaruwa", "Anuradapura": "Anuradhapura", "Kurunagala": "Kurunegala",
             "Hambanthota": "Hambantota", "Badula": "Badulla"}
    for text, district in cases.items():
        assert normalise_district(text, rules) == district, text
    assert normalise_district("Trinity College", rules) is None  # 'trinco' must be a whole word
    assert normalise_district("Moneragala", RULES) is None  # an alias only maps to a district the rules hold


def test_real_rules_cover_25_districts():
    assert len(load_delivery_rules()) == 25
