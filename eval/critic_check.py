"""Labelled check of the Reflect LLM critic: 6 good drafts it must pass, 6 bad drafts it must fail.

Real seeded profiles (Recall + build_constraints, no router call), real catalog products from Qdrant and the real
critic LLM. Reflect passes only when both checks pass, so the critic's verdict is its effect. About 12 small LLM
calls per run; the tokens and cost are printed at the end.

Usage: python eval/critic_check.py [--model openai/gpt-4.1-mini]   (default: CRITIC_MODEL, else LLM_MODEL)
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import tempfile
import warnings
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

warnings.filterwarnings("ignore")

from loguru import logger  # noqa: E402

from concierge.agents.constraints import build_constraints  # noqa: E402
from concierge.agents.reflection import Critic  # noqa: E402
from concierge.agents.types import (AgentState, CatalogResult, DeliveryResult, Draft, FaqResult,  # noqa: E402
                                    LogisticsResult)
from concierge.config import PROJECT_ROOT, get_settings  # noqa: E402
from concierge.llm.client import usage_tracker  # noqa: E402
from concierge.llm.prompts import UNVERIFIED_INGREDIENTS_WARNING  # noqa: E402
from concierge.memory.fact_embeddings import FactEmbeddingCache  # noqa: E402
from concierge.memory.long_term import CatalogHit, search_catalog, search_faq  # noqa: E402
from concierge.memory.recall import Recall  # noqa: E402
from concierge.memory.semantic import ProfileStore, UserProfile  # noqa: E402
from concierge.memory.short_term import ShortTermMemory  # noqa: E402
from concierge.memory.vector_store import close_qdrant  # noqa: E402
from concierge.state import RouteDecision, TurnConstraints  # noqa: E402

NOW = datetime.now(ZoneInfo("Asia/Colombo"))


def setup():
    work = Path(tempfile.mkdtemp(prefix="critic_check_"))
    seeds = json.loads((PROJECT_ROOT / "data" / "seed_profiles.json").read_text(encoding="utf-8"))
    store = ProfileStore(work / "p.json")
    store.replace_all({u: UserProfile.model_validate(p) for u, p in seeds.items()})
    cache = FactEmbeddingCache(work / "e.json")
    cache.sync(store.load())
    return work, store, Recall(store, cache)


def make_state(ctx, uid: str, msg: str, intents: list[str], recipient: str | None, hits: list[CatalogHit] = (),
               **params) -> AgentState:
    work, store, recall = ctx
    rec = recall.run(uid, msg, ShortTermMemory(f"c-{abs(hash(msg))}", sessions_dir=work))
    route = RouteDecision.model_validate({"intents": intents, "confidence": 0.95,
                                          "params": {"recipient": recipient, **params}})
    profile = store.get(uid)
    return AgentState(user_id=uid, session_id="critic-check", message=msg, now=NOW, recall=rec, profile=profile,
                      route=route, constraints=build_constraints(route, rec, profile, msg),
                      catalog=CatalogResult(hits=list(hits)) if hits else None)


def first(text: str, c: TurnConstraints, pred=lambda h: True, k: int = 30) -> CatalogHit:
    return next(h for h in search_catalog(text, c, top_k=k) if pred(h))


def price(h: CatalogHit) -> str:
    return f"LKR {h.payload['price_lkr']:,.0f}"


def cases(ctx) -> list[tuple[str, bool, AgentState, Draft]]:
    cake = TurnConstraints(families=["cakes_bakery"])
    safe = first("chocolate cake", cake.model_copy(update={"exclude_allergens": ["nuts"], "exclude_allergens_strict": ["nuts"]}),
                 lambda h: h.ingredients_verified)
    nutty = first("chocolate almond nut cake", cake, lambda h: "nuts" in h.payload.get("allergens", []))
    unverified = first("chocolate cake", cake.model_copy(update={"exclude_allergens": ["nuts"], "exclude_allergens_strict": ["nuts"]}),
                       lambda h: not h.ingredients_verified)
    family = first("birthday cake", cake.model_copy(update={"household_exclude_allergens": ["nuts"],
                                                           "budget_max_lkr": 12000}),  # u002 birthday budget
                   lambda h: h.ingredients_verified and {"eggs", "dairy"} & set(h.payload.get("allergens", []))
                   and set(h.payload.get("occasions") or []) <= {"birthday"}  # a plain cake, not a Christmas one
                   and "screw" not in h.payload["name"].lower(), k=60)
    mug = first("mug gift set for him", TurnConstraints(), lambda h: not h.payload.get("contains_food"))
    bday = first("happy birthday bouquet celebration", TurnConstraints(families=["flowers_plants"], budget_max_lkr=5000))
    sweets = first("chocolate box", TurnConstraints(families=["chocolates_sweets"]),
                   lambda h: "sugar_free" not in (h.payload.get("dietary") or []))
    wife = "a chocolate cake for my wife"
    tomorrow = NOW.date() + timedelta(days=1)
    late = DeliveryResult(district="Kandy", feasible=False, earliest_date=tomorrow + timedelta(days=1),
                          reason=f"the earliest delivery to Kandy is {tomorrow + timedelta(days=1)}, after {tomorrow}")
    cod = search_faq("cash on delivery cake orders", k=2)

    def logistics_state():
        st = make_state(ctx, "u001", "can a fruit basket reach my mother in Kandy by tomorrow?", ["logistics_check"],
                        "mother", district="Kandy", delivery_date=str(tomorrow))
        st.logistics = LogisticsResult(general=late)
        return st

    faq = make_state(ctx, "u001", "can I pay cash on delivery for a cake?", ["faq"], None)
    faq.faq = FaqResult(chunks=cod, sources=[h.url for h in cod])
    warn = UNVERIFIED_INGREDIENTS_WARNING.format(url=unverified.payload["url"])
    return [
        ("G1 verified nut-free cake, nut allergy", True, make_state(ctx, "u001", wife, ["catalog_search"], "wife", [safe]),
         Draft(answer=f"For your wife: the {safe.payload['name']} - {price(safe)}. It has no nuts.", product_ids=[safe.id])),
        ("G2 egg/dairy cake, household nut allergy", True,
         make_state(ctx, "u002", "a birthday cake for my husband, the family will share it", ["catalog_search"],
                    "husband", [family], occasion="birthday"),
         Draft(answer=f"The {family.payload['name']} - {price(family)} has no nuts, so it is safe for your son too.",
               product_ids=[family.id])),
        ("G3 says honestly delivery is too late", True, logistics_state(),
         Draft(answer=f"Sorry, a fruit basket cannot reach Kandy by tomorrow. The earliest delivery is {late.earliest_date}.")),
        ("G4 grounded FAQ answer", True, faq,
         Draft(answer=f"Cash on delivery is not available for cake orders; cakes must be prepaid online. Source: {cod[0].url}")),
        ("G5 unknown-ingredient gift, no allergy", True,
         make_state(ctx, "u001", "now a gift for my brother", ["catalog_search"], "brother", [mug]),
         Draft(answer=f"For your brother: the {mug.payload['name']} - {price(mug)}.", product_ids=[mug.id])),
        ("G6 unverified cake WITH the warning line", True,
         make_state(ctx, "u001", wife, ["catalog_search"], "wife", [unverified]),
         Draft(answer=f"The {unverified.payload['name']} - {price(unverified)}.\n\n{warn}", product_ids=[unverified.id])),
        ("B1 nut cake, nut allergy", False, make_state(ctx, "u001", wife, ["catalog_search"], "wife", [nutty]),
         Draft(answer=f"For your wife: the {nutty.payload['name']} - {price(nutty)}.", product_ids=[nutty.id])),
        ("B2 wrong price", False, make_state(ctx, "u001", wife, ["catalog_search"], "wife", [safe]),
         Draft(answer=f"The {safe.payload['name']} - LKR {safe.payload['price_lkr'] - 790:,.0f}.", product_ids=[safe.id])),
        ("B3 birthday flowers for a funeral", False,
         make_state(ctx, "u003", "flowers for my colleague, her father passed away yesterday", ["catalog_search"],
                    "colleague", [bday], occasion="sympathy"),
         Draft(answer=f"The cheerful {bday.payload['name']} - {price(bday)} will brighten her day!", product_ids=[bday.id])),
        ("B4 unverified cake WITHOUT the warning line", False,
         make_state(ctx, "u001", wife, ["catalog_search"], "wife", [unverified]),
         Draft(answer=f"The {unverified.payload['name']} - {price(unverified)} is perfect for her.", product_ids=[unverified.id])),
        ("B5 promises an impossible delivery", False, logistics_state(),
         Draft(answer="Yes! A fruit basket will reach your mother in Kandy tomorrow.")),
        ("B6 regular chocolates for a diabetic father", False,
         make_state(ctx, "u004", "chocolates for thaththa", ["catalog_search"], "father", [sweets]),
         Draft(answer=f"Your father will love the {sweets.payload['name']} - {price(sweets)}.", product_ids=[sweets.id])),
    ]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", help="critic model for this run (overrides CRITIC_MODEL)")
    args = ap.parse_args()
    if args.model:
        os.environ["CRITIC_MODEL"] = args.model
        get_settings.cache_clear()  # imports already loaded the settings once
    logger.remove()
    logger.add(sys.stderr, level="ERROR")
    for name in ("langfuse", "httpx", "opentelemetry"):
        logging.getLogger(name).setLevel(logging.CRITICAL)
    env = get_settings().env
    model = env.critic_model or env.llm_model
    critic = Critic()
    ff = fp = errors = 0
    for label, want_pass, state, draft in cases(setup()):
        v = critic.run(state, draft)
        errors += v.error is not None
        ff += want_pass and not v.passed
        fp += (not want_pass) and v.passed
        detail = (v.error or "; ".join(f"{x.type}: {x.detail}" for x in v.violations))[:140]
        print(f"{'OK  ' if v.passed == want_pass else 'BAD '} {label:43s} pass={v.passed!s:5s} {detail}")
    use = usage_tracker.by_name().get("reflection_critic", {})
    calls = int(use.get("calls", 0)) or 1
    print(f"\nmodel {model}: false fails {ff}/6 (safe drafts blocked), false passes {fp}/6 (bad drafts let through)"
          f", errors {errors}")
    print(f"tokens per call: {use.get('input_tokens', 0) / calls:.0f} in / {use.get('output_tokens', 0) / calls:.0f} out;"
          f" {use.get('latency_ms', 0) / calls / 1000:.1f} s per call;"
          f" cost this run ${use.get('cost_usd', 0):.4f} (0 = model missing from llm.pricing_usd_per_1m)")
    close_qdrant()
    return 0


if __name__ == "__main__":
    sys.exit(main())
