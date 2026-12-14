"""Long-term memory (LT-RAG): Qdrant catalog and FAQ retrieval (CLAUDE.md 2b, design §5.8).

`build_filter` is the one place search safety lives. Rules (design §5.8 and the user decision of 2026-12-09):
- a named allergen is excluded; for strict (severe or unstated-severity) allergies, `may_contain` is excluded too;
- household allergies apply to shared food only (a nested `must_not` on the `contains_food` payload flag, which
  enrichment sets for food families and for food inside any other family: a Ferrero box sold as flowers);
- allergen names are normalised ("peanuts" → nuts, "milk" → dairy); an allergy outside the allergen groups
  ("strawberry") drops products that name it and marks every remaining food product unverified;
- products tagged `unknown` are NOT excluded: they come back with `ingredients_verified=False`, are ranked after
  verified products, and the answer must carry the fixed warning with the product link;
- when any allergen is constrained, a product must carry the allergen tags at all (an untagged point never passes).

`search_catalog` runs one prefetch per enabled branch (text, CLIP text→image, BM25), each with the same filter,
and fuses them with reciprocal rank fusion (RRF).
"""
from __future__ import annotations

import json
import re

from loguru import logger
from pydantic import BaseModel
from qdrant_client import QdrantClient, models

from concierge import tracing
from concierge.config import get_settings
from concierge.ingest.indexer import Embedders, default_embedders
from concierge.ingest.rules_config import get_tag_rules, normalise
from concierge.memory.vector_store import CATALOG, FAQ, MANIFEST_PATH, get_qdrant
from concierge.state import TurnConstraints


class IndexOutOfDate(RuntimeError):
    """The Qdrant index was built with a different text model than the one set now."""


class CatalogHit(BaseModel):
    id: str
    score: float
    ingredients_verified: bool
    payload: dict


class FaqHit(BaseModel):
    score: float
    url: str
    title: str
    section: str
    text: str


# ---------- filter ----------

def _any(key: str, values: list[str]) -> models.FieldCondition:
    return models.FieldCondition(key=key, match=models.MatchAny(any=list(values)))


def _is(key: str, value: object) -> models.FieldCondition:
    return models.FieldCondition(key=key, match=models.MatchValue(value=value))


class AllergenSplit(BaseModel):
    """The turn's allergens as canonical tag groups, plus allergies the tags do not know ("strawberry")."""
    named: list[str] = []          # exclude on `allergens`
    strict: list[str] = []         # also exclude on `may_contain_allergens`
    household: list[str] = []      # shared food only
    other: list[str] = []          # not a tag group: matched in the product text
    other_household: list[str] = []


def split_allergens(c: TurnConstraints) -> AllergenSplit:
    rules = get_tag_rules()

    def split(values: list[str]) -> tuple[list[str], list[str]]:
        canon, other = [], []
        for v in values:
            n = normalise(v, rules)
            if n and n != "unknown":
                (canon if n in rules.allergens else other).append(n)
        return list(dict.fromkeys(canon)), list(dict.fromkeys(other))

    named, o1 = split([*c.exclude_allergens, *c.exclude_allergens_strict])
    strict, _ = split([*c.exclude_allergens_strict, *(c.exclude_allergens if c.exclude_may_contain else [])])
    household, o2 = split(c.household_exclude_allergens)
    return AllergenSplit(named=named, strict=strict, household=household, other=o1, other_household=o2)


LANGUAGES = ("sinhala", "tamil", "english")


def build_filter(c: TurnConstraints) -> models.Filter:
    must: list = []
    must_not: list = []

    # --- safety (never relaxed) ---
    al = split_allergens(c)
    if al.named:
        must_not.append(_any("allergens", al.named))
    if al.strict:
        must_not.append(_any("may_contain_allergens", al.strict))
    if al.household:
        must_not.append(models.Filter(must=[
            _is("contains_food", True),
            models.Filter(should=[_any("allergens", al.household), _any("may_contain_allergens", al.household)]),
        ]))
    if c.has_allergen_constraints():
        # every enriched product has this bool next to its allergen tags; a point without tags never passes
        must.append(models.Filter(should=[_is("ingredients_verified", True), _is("ingredients_verified", False)]))
    for diet in c.dietary:
        # required for food (in any family); a perfume or a teddy bear is not affected
        must.append(models.Filter(should=[_is("dietary", diet), _is("contains_food", False)]))
    if c.exclude_ingredients:
        must_not.append(_any("ingredient_flags", c.exclude_ingredients))
    if c.exclude_toxic_to_pets:
        must_not.append(_any("toxic_to_pets", c.exclude_toxic_to_pets))
    if c.exclude_fragrant:
        must_not.append(_is("fragrant", True))
    if c.exclude_flower_types:
        must_not.append(_any("flower_types", c.exclude_flower_types))
    if not c.allow_age_restricted:
        must_not.append(_is("age_restricted", True))
    if c.exclude_families:
        must_not.append(_any("family", c.exclude_families))

    # --- fit and commerce (catalog CRAG may relax these) ---
    if c.families:
        must.append(_any("family", c.families))
    if c.product_types:
        must.append(_any("product_type", c.product_types))
    if c.kapruka_category:
        must.append(_is("category_prefixes", c.kapruka_category))
    if c.colours:
        must.append(_any("colours", c.colours))
    if c.exclude_colours:
        must_not.append(_any("colours", c.exclude_colours))
    if c.kapruka_categories:
        must.append(_any("category_prefixes", c.kapruka_categories))
    if c.language:
        # only books carry a language tag; a book in another language is hidden, untagged books stay
        others = [x for x in LANGUAGES if x != c.language]
        if others:
            must_not.append(_any("language", others))
    if c.gender:
        must.append(_any("recipient_fit.gender", [c.gender, "any"]))
    if c.age_group:
        must.append(_any("recipient_fit.age_group", [c.age_group, "any"]))
    if c.budget_max_lkr is not None:
        must.append(models.FieldCondition(key="price_lkr", range=models.Range(lte=c.budget_max_lkr)))
    if c.budget_min_lkr is not None:
        must.append(models.FieldCondition(key="price_lkr", range=models.Range(gte=c.budget_min_lkr)))
    if c.exclude_ids:
        from concierge.ingest.indexer import point_id  # local: the indexer imports the heavy embedding code
        must_not.append(models.HasIdCondition(has_id=[point_id(i) for i in c.exclude_ids]))
    if c.in_stock_only:
        must_not.append(_is("availability", "out_of_stock"))
    if c.same_day_needed:
        must.append(_is("same_day_available", True))
    return models.Filter(must=must or None, must_not=must_not or None)


# ---------- search ----------

def _manifest() -> dict:
    if not MANIFEST_PATH.exists():
        return {}
    try:
        return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("could not read {}: {}", MANIFEST_PATH, exc)
        return {}


def _check_manifest(manifest: dict, emb: Embedders) -> None:
    built = manifest.get("text_model")
    if built and built != emb.text_model:
        raise IndexOutOfDate(f"the Qdrant index was built with {built!r} but the text model is now "
                             f"{emb.text_model!r}: run `make ingest` to re-embed")


@tracing.observe(name="catalog_search")
def search_catalog(search_text: str, constraints: TurnConstraints, *, top_k: int | None = None,
                   branches: dict[str, bool] | None = None, client: QdrantClient | None = None,
                   emb: Embedders | None = None, manifest: dict | None = None) -> list[CatalogHit]:
    """Multimodal hybrid search with the turn's constraints as filters on every branch."""
    cfg = get_settings().catalog_search
    client = client or get_qdrant()
    emb = emb or default_embedders()
    _check_manifest(_manifest() if manifest is None else manifest, emb)
    if not client.collection_exists(CATALOG):
        logger.error("Qdrant collection {} is missing: run `make ingest`", CATALOG)
        return []
    use = {**cfg.branches, **(branches or {})}
    flt = build_filter(constraints)
    al = split_allergens(constraints)
    limit = top_k or cfg.top_k
    fetch = limit * 3 if (al.other or al.other_household) else limit  # the text check below may drop some
    prefetch: list[models.Prefetch] = []
    if use.get("text"):
        vec = emb.text([search_text], "query")[0]
        prefetch.append(models.Prefetch(query=vec.tolist(), using="text", filter=flt, limit=cfg.prefetch_k))
    if use.get("image") and emb.image_text is not None:
        vec = emb.image_text([search_text])[0]
        prefetch.append(models.Prefetch(query=vec.tolist(), using="image", filter=flt, limit=cfg.prefetch_k))
    if use.get("sparse"):
        sv = emb.sparse([search_text], "query")[0]
        prefetch.append(models.Prefetch(query=models.SparseVector(indices=sv.indices, values=sv.values),
                                        using="sparse", filter=flt, limit=cfg.prefetch_k))
    if not prefetch:
        raise ValueError("search_catalog: every branch is switched off")
    res = client.query_points(CATALOG, prefetch=prefetch, query=models.FusionQuery(fusion=models.Fusion.RRF),
                              query_filter=flt, limit=fetch, with_payload=True)
    hits = [CatalogHit(id=str(p.payload.get("id")), score=float(p.score),
                       ingredients_verified=bool(p.payload.get("ingredients_verified", False)), payload=p.payload)
            for p in res.points if p.payload]
    if al.other or al.other_household:
        hits = _check_other_allergens(hits, al)
    if constraints.has_allergen_constraints():
        # checked products first; RRF order kept inside each group (design §8)
        hits = [h for h in hits if h.ingredients_verified] + [h for h in hits if not h.ingredients_verified]
    return hits[:limit]


def _names(payload: dict, words: list[str]) -> bool:
    text = " ".join([str(payload.get("name") or ""), " ".join(map(str, payload.get("ingredients") or [])),
                     str(payload.get("description") or ""), " ".join(map(str, payload.get("bullets") or []))])
    return any(re.search(rf"(?<!\w){re.escape(w)}(?:e?s)?(?!\w)", text, re.IGNORECASE) for w in words)


def _check_other_allergens(hits: list[CatalogHit], al: AllergenSplit) -> list[CatalogHit]:
    """An allergy the tags do not cover ("strawberry"): drop products whose text names it, and mark every
    remaining product that needs allergen tags as unverified (its ingredient tags cannot prove it is absent)."""
    out: list[CatalogHit] = []
    for h in hits:
        food = bool(h.payload.get("contains_food"))
        if _names(h.payload, al.other) or (food and _names(h.payload, al.other_household)):
            continue
        needs_tags = (h.payload.get("tag_source") or {}).get("allergens") != "not_applicable"
        if (al.other and needs_tags) or (al.other_household and food):
            h = h.model_copy(update={"ingredients_verified": False})
        out.append(h)
    return out


@tracing.observe(name="catalog_cosine")
def top_text_cosine(search_text: str, constraints: TurnConstraints, *, client: QdrantClient | None = None,
                    emb: Embedders | None = None) -> float | None:
    """Best raw dense `text` cosine among the products that pass the filter (catalog CRAG, design §5.4).

    The fused RRF score cannot measure a weak result (rank 1 always scores 1/(1+k)), so one cheap text-only
    query with the same filter and limit 1 gives the real similarity. None when nothing passes the filter.
    """
    client = client or get_qdrant()
    emb = emb or default_embedders()
    if not client.collection_exists(CATALOG):
        return None
    vec = emb.text([search_text], "query")[0]
    res = client.query_points(CATALOG, query=vec.tolist(), using="text", query_filter=build_filter(constraints),
                              limit=1, with_payload=False)
    return float(res.points[0].score) if res.points else None


@tracing.observe(name="faq_search")
def search_faq(question: str, k: int = 5, *, client: QdrantClient | None = None,
               emb: Embedders | None = None) -> list[FaqHit]:
    client = client or get_qdrant()
    emb = emb or default_embedders()
    if not client.collection_exists(FAQ):
        logger.error("Qdrant collection {} is missing: run `make ingest`", FAQ)
        return []
    vec = emb.text([question], "query")[0]
    res = client.query_points(FAQ, query=vec.tolist(), using="text", limit=k, with_payload=True)
    return [FaqHit(score=float(p.score), url=p.payload.get("url", ""), title=p.payload.get("title", ""),
                   section=p.payload.get("section", ""), text=p.payload.get("text", ""))
            for p in res.points if p.payload]
