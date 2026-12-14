"""Turn constraints: the router's constraints merged with the recalled profile.

Safety fields come from every recipient named this turn (a union, strictest severity wins, youngest age group).
Fit fields (budget, gender, colours, families, language) come from the main recipient only, and only when
`profile_mapping.yaml` gives that field the `filter` role. Nothing is written to disk.
"""
from __future__ import annotations

from datetime import date

from concierge import tracing
from concierge.ingest.rules_config import get_profile_mapping, get_tag_rules, normalise
from concierge.memory.recall import RecallResult, match_recipients
from concierge.memory.semantic import Recipient, UserProfile
from concierge.memory.short_term import Turn
from concierge.state import RouteDecision, TurnConstraints
from concierge.tools.delivery_check import load_delivery_rules, normalise_district

AGE_ORDER = ["baby", "kids", "teen", "adult", "senior"]
CHILD_AGES = {"baby", "kids", "teen"}
LANGUAGE_NAMES = {"si": "sinhala", "ta": "tamil", "en": "english"}


def _norm(text: str) -> str:
    return " ".join(text.lower().replace("_", " ").split())


def _find_key(name: str, profile: UserProfile) -> str | None:
    want = _norm(name)
    for key, rec in profile.recipients.items():
        names = {key, rec.relation, *(rec.aliases or []), *([rec.name] if rec.name else [])}
        if want in {_norm(n) for n in names if n}:
            return key
    return None


def resolve_recipients(route: RouteDecision, recall: RecallResult, profile: UserProfile | None,
                       message: str | None = None) -> list[str]:
    """Router's recipient (through keys, relations, names, aliases) first, then Recall's matches. Unknown names dropped.

    When the router names someone who is not in the profile ("my brother"), Recall's fallback to the previous
    turn's recipient does not apply: only recipients named in this message itself are kept.
    """
    if profile is None:
        return []
    out: list[str] = []
    others = [k for k in recall.recipients if k in profile.recipients]
    if route.params.recipient:
        key = _find_key(route.params.recipient, profile)
        if key:
            out.append(key)
        elif message is not None:
            named = set(match_recipients(message, profile))
            others = [k for k in others if k in named]
    out.extend(k for k in others if k not in out)
    return out


def drop_guessed_recipient(route: RouteDecision, message: str, turns: list[Turn], profile: UserProfile | None,
                           rules: dict | None = None) -> bool:
    """Drop a saved recipient the router only guessed; True when dropped.

    Live 2026-12-14: after "a gift to my cousin, she is in Anuradhapura", "I want to gift her a doll" came back as
    recipient "wife", district "Colombo" (the wife's saved district). A saved recipient is kept only when this
    message or the turn before names them. When dropped, their saved district goes too (unless typed now), and the
    latest district the customer typed in this chat is used instead.
    """
    if profile is None or not route.params.recipient:
        return False
    key = _find_key(route.params.recipient, profile)
    if key is None or key in match_recipients(message, profile):
        return False
    last = turns[-1] if turns else None
    if last is not None and (key in last.recipients or key in match_recipients(last.user, profile)):
        return False
    rules = load_delivery_rules() if rules is None else rules
    rec = profile.recipients[key]
    saved = rec.logistics.district.value if rec.logistics.district else None
    route.params.recipient = None
    if route.params.district and route.params.district == saved and normalise_district(message, rules) != saved:
        route.params.district = None
    fill_chat_district(route, turns, rules)
    return True


def fill_chat_district(route: RouteDecision, turns: list[Turn], rules: dict | None = None) -> None:
    """No saved recipient and no district: use the latest district the customer typed in this chat, so a gift for
    an unsaved cousin "in Anuradhapura" is checked for Anuradhapura, not the sender's own district."""
    if route.params.recipient or route.params.district:
        return
    rules = load_delivery_rules() if rules is None else rules
    for t in reversed(turns):
        found = normalise_district(t.user, rules)
        if found:
            route.params.district = found
            return


def _age_group(rec: Recipient) -> str | None:
    if rec.age_group:
        return rec.age_group
    if rec.birth_year:
        age = date.today().year - rec.birth_year
        return "baby" if age < 3 else "kids" if age < 13 else "teen" if age < 18 else "adult" if age < 60 else "senior"
    return None


def _add(values: list[str], *new: str) -> None:
    for v in new:
        v = v.strip().lower()
        if v and v not in values:
            values.append(v)


def _filter_role(field: str) -> bool:
    spec = get_profile_mapping().fields.get(field)
    return bool(spec and "filter" in spec.roles)


def _apply_safety(c: TurnConstraints, rec: Recipient) -> None:
    s = rec.safety
    for f in s.allergies:
        _add(c.exclude_allergens, f.value)
        if f.severity in (None, "severe", "unknown"):
            _add(c.exclude_allergens_strict, f.value)
    for f in s.household_allergies:
        _add(c.household_exclude_allergens, f.value)
    _add(c.dietary, *(f.value for f in s.dietary))
    for f in s.avoid_ingredients:
        _add(c.exclude_ingredients, f.value)
        if f.value.strip().lower() == "alcohol":
            _add(c.exclude_families, "wine_spirits")
    for f in s.health_flags:
        flag = f.value.strip().lower()
        if flag == "diabetic":
            _add(c.dietary, "sugar_free")
        elif flag == "pregnant":
            _add(c.exclude_ingredients, "alcohol")
            _add(c.exclude_families, "wine_spirits")
    if s.pollen_or_fragrance_sensitive:
        c.exclude_fragrant = True
        _add(c.exclude_families, "flowers_plants")
    _add(c.exclude_toxic_to_pets, *(f.value for f in s.pets))


def _apply_fit(c: TurnConstraints, rec: Recipient, occasion: str | None) -> None:
    fit = rec.fit
    if c.gender is None and rec.gender in ("female", "male") and _filter_role("gender"):
        c.gender = rec.gender
    if _filter_role("disliked_colours"):
        _add(c.exclude_colours, *(f.value for f in fit.disliked_colours))
    if _filter_role("avoid_families"):
        _add(c.exclude_families, *(f.value for f in fit.avoid_families))
    if c.budget_max_lkr is None and _filter_role("budget_lkr"):
        budget = (fit.budget_lkr.get(occasion) if occasion else None) or fit.budget_lkr.get("default")
        if budget and budget.max is not None:
            c.budget_max_lkr = budget.max
    if c.language is None and fit.language and _filter_role("language"):
        c.language = LANGUAGE_NAMES.get(fit.language)
    # sizes: critic-only after the alignment (profile_mapping.yaml), so never a filter here


def _strict_message_allergies(c: TurnConstraints, stated: list[str], recipients: list[Recipient]) -> None:
    """An allergy stated in the message has no severity, so it counts as strict (may-contain excluded too), unless
    the profile records that allergen as mild for these recipients."""
    rules = get_tag_rules()
    mild = {normalise(f.value, rules) for r in recipients for f in r.safety.allergies if f.severity == "mild"}
    for a in stated:
        if normalise(a, rules) not in mild:
            _add(c.exclude_allergens_strict, a)


@tracing.observe(name="build_constraints")
def build_constraints(route: RouteDecision, recall: RecallResult, profile: UserProfile | None,
                      message: str | None = None) -> TurnConstraints:
    c = route.params.constraints.model_copy(deep=True)
    stated = list(c.exclude_allergens)
    keys = resolve_recipients(route, recall, profile, message)
    recipients = [profile.recipients[k] for k in keys] if profile is not None else []
    _strict_message_allergies(c, stated, recipients)
    if route.params.exclude_shown:
        c.exclude_ids = list(dict.fromkeys(p.id for t in recall.recalled_st for p in t.shown_products))
    if not recipients:
        return c
    for rec in recipients:
        _apply_safety(c, rec)
    ages = [a for a in (_age_group(r) for r in recipients) if a]
    if ages:
        youngest = min(ages, key=AGE_ORDER.index)
        if c.age_group is None or AGE_ORDER.index(youngest) < AGE_ORDER.index(c.age_group):
            c.age_group = youngest
        if any(a in CHILD_AGES for a in ages):
            c.allow_age_restricted = False
    _apply_fit(c, recipients[0], route.params.occasion or c.occasion)
    return c
