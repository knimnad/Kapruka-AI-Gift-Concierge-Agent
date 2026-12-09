"""Deterministic delivery check over data/delivery_rules.json (CLAUDE.md Phase 3 Logistics, design §5.5). No LLM."""
from __future__ import annotations

import json
import re
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from loguru import logger

from concierge import tracing
from concierge.agents.types import DeliveryResult
from concierge.config import PROJECT_ROOT

DELIVERY_RULES_PATH = PROJECT_ROOT / "data" / "delivery_rules.json"
COLOMBO = ZoneInfo("Asia/Colombo")


def load_delivery_rules(path: Path = DELIVERY_RULES_PATH) -> dict[str, dict]:
    """District name → its rule. Empty dict if the file cannot be read (the check then says 'unknown district')."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("could not read {}: {}", path, exc)
        return {}
    return {d["district"]: d for d in data.get("districts", [])}


# Common spellings and short names people use → the district name in delivery_rules.json.
DISTRICT_ALIASES: dict[str, str] = {
    "moneragala": "Monaragala", "trinco": "Trincomalee", "nuwaraeliya": "Nuwara Eliya",
    "mullativu": "Mullaitivu", "mullaithivu": "Mullaitivu", "kilinochi": "Kilinochchi",
    "rathnapura": "Ratnapura", "kegalla": "Kegalle", "batticoloa": "Batticaloa", "polonaruwa": "Polonnaruwa",
    "anuradapura": "Anuradhapura", "kurunagala": "Kurunegala", "hambanthota": "Hambantota", "badula": "Badulla",
    "vavuna": "Vavuniya", "puttalama": "Puttalam",
}


def _has_word(phrase: str, text: str) -> bool:
    return re.search(rf"(?<![a-z]){re.escape(phrase)}(?![a-z])", text) is not None


def normalise_district(text: str | None, rules: dict) -> str | None:
    """The district whose name (or a known spelling of it) appears in the text as whole words, case ignored.

    "Colombo 07" → "Colombo", "Moneragala" → "Monaragala", "trinco" → "Trincomalee", "Nuwara-Eliya" → "Nuwara Eliya".
    """
    if not text:
        return None
    low = " ".join(text.lower().replace("-", " ").split())
    for name in sorted(rules, key=len, reverse=True):
        if _has_word(name.lower(), low):
            return name
    for alias, name in DISTRICT_ALIASES.items():
        if name in rules and _has_word(alias, low):
            return name
    return None


def _local(now: datetime) -> datetime:
    return now.replace(tzinfo=COLOMBO) if now.tzinfo is None else now.astimezone(COLOMBO)


def earliest_date(rule: dict, now: datetime) -> tuple[date, bool]:
    """(earliest delivery date, same day?) by the design §5.5 rule."""
    local = _local(now)
    today = local.date()
    before_cutoff = local.hour < int(rule.get("order_cutoff_hour", 14))
    if rule.get("same_day_available") and before_cutoff:
        return today, True
    days = int(rule.get("standard_delivery_days", 3))
    if not before_cutoff and not rule.get("same_day_available"):
        days += 1
    return today + timedelta(days=days), False


@tracing.observe(name="delivery_check")
def delivery_check(district: str | None, *, perishable: bool, target_date: date | None, now: datetime,
                   rules: dict | None = None) -> DeliveryResult:
    rules = load_delivery_rules() if rules is None else rules
    name = normalise_district(district, rules)
    if name is None:
        return DeliveryResult(district=None, feasible=False, earliest_date=None, reason="unknown district")
    rule = rules[name]
    common = {"district": name, "source": rule.get("source"), "assumed": list(rule.get("assumed", []))}
    if not rule.get("deliverable", True):
        return DeliveryResult(**common, feasible=False, earliest_date=None, reason=f"Kapruka does not deliver to {name}")
    earliest, same_day = earliest_date(rule, now)
    if perishable and not rule.get("perishables_allowed", True):
        return DeliveryResult(**common, feasible=False, earliest_date=earliest, same_day=same_day,
                              reason=f"perishable items (cakes, flowers, fresh food) cannot be delivered to {name}")
    if target_date is not None and earliest > target_date:
        return DeliveryResult(**common, feasible=False, earliest_date=earliest, same_day=same_day,
                              reason=f"the earliest delivery to {name} is {earliest.isoformat()}, after {target_date.isoformat()}")
    when = "today (same day)" if same_day else earliest.isoformat()
    return DeliveryResult(**common, feasible=True, earliest_date=earliest, same_day=same_day,
                          reason=f"can be delivered to {name} by {when}")
