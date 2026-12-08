"""Delivery rules for the 25 Sri Lankan districts → data/delivery_rules.json (the Logistics agent's data).

Facts found on Kapruka's crawled help pages are used with the page URL as `source`. Everything
else is a clearly marked assumption (`"source": "assumption"`, and each assumed field is listed in
`assumed`), as CLAUDE.md requires. The README and report list the assumptions.
"""
from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from concierge.crawler.store import DATA_DIR, write_json_atomic

RULES_PATH = DATA_DIR / "delivery_rules.json"

PROVINCE: dict[str, str] = {
    "Colombo": "Western", "Gampaha": "Western", "Kalutara": "Western",
    "Kandy": "Central", "Matale": "Central", "Nuwara Eliya": "Central",
    "Galle": "Southern", "Matara": "Southern", "Hambantota": "Southern",
    "Jaffna": "Northern", "Kilinochchi": "Northern", "Mannar": "Northern", "Vavuniya": "Northern",
    "Mullaitivu": "Northern",
    "Batticaloa": "Eastern", "Ampara": "Eastern", "Trincomalee": "Eastern",
    "Kurunegala": "North Western", "Puttalam": "North Western",
    "Anuradhapura": "North Central", "Polonnaruwa": "North Central",
    "Badulla": "Uva", "Monaragala": "Uva",
    "Ratnapura": "Sabaragamuwa", "Kegalle": "Sabaragamuwa",
}
DISTRICTS: tuple[str, ...] = tuple(PROVINCE)

# Assumptions (no district-level numbers on Kapruka's pages): days for standard delivery by distance
# from Colombo, and a 2 PM order cutoff (the latest time the cake FAQ gives for same-day orders).
ASSUMED_DAYS = {"Colombo": 1, "Gampaha": 1, "Kalutara": 2}
ASSUMED_DAYS_BY_PROVINCE = {"Western": 2, "Central": 2, "Southern": 2, "North Western": 2, "Sabaragamuwa": 2,
                            "North Central": 3, "Uva": 3, "Northern": 3, "Eastern": 3}
ASSUMED_CUTOFF_HOUR = 14

_SAME_DAY = re.compile(r"same[\s-]?day", re.I)
_NEGATION = re.compile(r"\b(not|no|unavailable|cannot|can't|isn't)\b", re.I)
_DELIVER = re.compile(r"deliver", re.I)
_ISLANDWIDE = re.compile(r"island[\s-]?wide|all over sri lanka|across sri lanka|anywhere in sri lanka|"
                         r"throughout sri lanka|all 25 districts", re.I)
_PERISHABLE = re.compile(r"\b(cakes?|flowers?|fresh)\b", re.I)
_CUTOFF = re.compile(r"cut[\s-]?off", re.I)
_TIME = re.compile(r"\b(\d{1,2})(?::\d{2})?\s*(am|pm)\b", re.I)
_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")


def _sentences(markdown: str) -> list[str]:
    text = _LINK.sub(r"\1", markdown).replace("**", "")
    out: list[str] = []
    for line in text.splitlines():
        line = line.lstrip("#- ").strip()
        out += [s.strip() for s in re.split(r"(?<=[.!?])\s+", line) if s.strip()]
    return out


def _hours(sentence: str) -> list[int]:
    hours = []
    for h, ampm in _TIME.findall(sentence):
        h = int(h) % 12 + (12 if ampm.lower() == "pm" else 0)
        hours.append(h)
    return hours


def build_delivery_rules(faq_pages: list[dict[str, Any]]) -> dict[str, Any]:
    general: list[dict[str, str]] = []
    islandwide: dict[str, str] | None = None
    perishables_source: str | None = None
    cutoff: tuple[int, str] | None = None
    facts: dict[str, list[tuple[str, str, str]]] = {d: [] for d in DISTRICTS}  # district → (kind, sentence, url)

    def add_general(rule: str, url: str) -> None:
        if all(g["rule"] != rule for g in general):
            general.append({"rule": rule, "source": url})

    for page in faq_pages:
        url = page["url"]
        for s in _sentences(page.get("markdown") or ""):
            if _ISLANDWIDE.search(s) and _DELIVER.search(s) and not _NEGATION.search(s):
                islandwide = islandwide or {"rule": s, "source": url}
                add_general(s, url)
                if _PERISHABLE.search(s) and perishables_source is None:
                    perishables_source = url
            if _CUTOFF.search(s) and (hours := _hours(s)):
                add_general(s, url)
                if cutoff is None or min(hours) < cutoff[0]:
                    cutoff = (min(hours), url)
            same_day = bool(_SAME_DAY.search(s))
            for d in DISTRICTS:
                if not re.search(rf"\b{re.escape(d)}\b", s, re.I):
                    continue
                if same_day:
                    facts[d].append(("same_day_no" if _NEGATION.search(s) else "same_day_yes", s, url))
                    add_general(s, url)
                elif _DELIVER.search(s):
                    facts[d].append(("deliver_no" if _NEGATION.search(s) else "deliver_yes", s, url))

    districts = []
    for d in DISTRICTS:
        kinds = {k for k, _, _ in facts[d]}
        assumed: list[str] = []
        same_day = "same_day_yes" in kinds and "same_day_no" not in kinds
        if not kinds & {"same_day_yes", "same_day_no"}:
            assumed.append("same_day_available")  # not mentioned: assume no same-day delivery
        if "deliver_no" in kinds:
            deliverable = False
        else:
            deliverable = True
            if not (islandwide or "deliver_yes" in kinds):
                assumed.append("deliverable")
        if same_day and cutoff:
            cutoff_hour = cutoff[0]
        else:
            cutoff_hour = ASSUMED_CUTOFF_HOUR
            assumed.append("order_cutoff_hour")
        days = ASSUMED_DAYS.get(d, ASSUMED_DAYS_BY_PROVINCE[PROVINCE[d]])
        assumed.append("standard_delivery_days")
        if perishables_source is None:
            assumed.append("perishables_allowed")
        notes = [s for _, s, _ in facts[d]][:2]
        if islandwide and not notes:
            notes = [f"Islandwide delivery (general rule): {islandwide['rule']}"]
        districts.append({
            "district": d,
            "province": PROVINCE[d],
            "deliverable": deliverable,
            "same_day_available": same_day,
            "standard_delivery_days": days,
            "perishables_allowed": True,
            "order_cutoff_hour": cutoff_hour,
            "notes": " ".join(notes) or "No district-specific information on Kapruka's help pages; values are assumptions.",
            "source": facts[d][0][2] if facts[d] else "assumption",
            "assumed": assumed,
        })
    return {"districts": districts, "general": general,
            "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}


def write_delivery_rules(rules: dict[str, Any], path: Path = RULES_PATH) -> None:
    write_json_atomic(path, rules)
