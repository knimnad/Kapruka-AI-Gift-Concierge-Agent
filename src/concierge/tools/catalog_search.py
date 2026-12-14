"""Catalog search tool with catalog CRAG (CLAUDE.md §6 "Retrieval paths", design §5.4). No LLM, never Tavily.

Weak = fewer than `crag.catalog_min_results` hits, or the best text cosine under the filter is below
`crag.catalog_min_score`. A weak result is retried with `crag.catalog_retry_k` and soft relaxations in the order of
`crag.catalog_relax_steps`; each step builds on the one before and the first result that is not weak wins.
Safety fields are copied unchanged into every step.
"""
from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterator
from functools import lru_cache

from loguru import logger

from concierge import tracing
from concierge.agents.types import CatalogResult
from concierge.config import PROJECT_ROOT, get_settings
from concierge.memory.long_term import CatalogHit, search_catalog, top_text_cosine
from concierge.state import TurnConstraints

ENRICHED_PATH = PROJECT_ROOT / "data" / "catalog_enriched.json"
SEP = " > "


@lru_cache(maxsize=1)
def _prefix_families() -> dict[str, tuple[str, ...]]:
    """Every Kapruka category prefix in the catalog → the families of its products."""
    try:
        products = json.loads(ENRICHED_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("could not read {}: {}", ENRICHED_PATH, exc)
        return {}
    out: dict[str, set[str]] = {}
    for p in products:
        for prefix in p.get("category_prefixes") or []:
            out.setdefault(prefix, set()).add(p.get("family") or "other")
    return {k: tuple(sorted(v)) for k, v in out.items()}


def catalog_prefixes() -> set[str]:
    return set(_prefix_families())


def catalog_families_of(prefix: str) -> list[str]:
    return list(_prefix_families().get(prefix, ()))


def _parent(prefix: str) -> str | None:
    parts = prefix.split(SEP)
    return SEP.join(parts[:-1]) if len(parts) > 1 else None


def sibling_prefixes(prefix: str, all_prefixes: set[str]) -> list[str]:
    """Prefixes with the same parent and the same depth as `prefix` (Kapruka's own tree), excluding it."""
    parent, depth = _parent(prefix), prefix.count(SEP)
    return sorted(p for p in all_prefixes if p != prefix and p.count(SEP) == depth and _parent(p) == parent)


def relaxations(c: TurnConstraints, steps: list[str], all_prefixes: set[str],
                families_of: Callable[[str], list[str]]) -> Iterator[tuple[str, TurnConstraints]]:
    """Soft relaxations in order, each building on the last. Only fit/commerce fields ever change."""
    pct = get_settings().crag.budget_relax_pct
    cur = c
    for step in steps:
        if step == "budget" and (cur.budget_max_lkr is not None or cur.budget_min_lkr is not None):
            cur = cur.model_copy(update={
                "budget_max_lkr": None if cur.budget_max_lkr is None else cur.budget_max_lkr * (1 + pct / 100),
                "budget_min_lkr": None if cur.budget_min_lkr is None else cur.budget_min_lkr * (1 - pct / 100)})
            yield "budget", cur
        elif step == "category" and cur.kapruka_category:
            category = cur.kapruka_category
            siblings = sibling_prefixes(category, all_prefixes)
            if siblings:
                yield "siblings", cur.model_copy(update={"kapruka_category": None,
                                                         "kapruka_categories": [category, *siblings]})
            parent = _parent(category)
            if parent:
                yield "parent", cur.model_copy(update={"kapruka_category": parent, "kapruka_categories": []})
            families = families_of(category) or list(cur.families)
            cur = cur.model_copy(update={"kapruka_category": None, "kapruka_categories": [], "families": families})
            yield "family", cur
        elif step == "colours" and (cur.colours or cur.product_types):
            cur = cur.model_copy(update={"colours": [], "product_types": []})
            yield "colours", cur


SearchFn = Callable[..., list[CatalogHit]]


class CatalogSearchTool:
    def __init__(self, search_fn: SearchFn = search_catalog,
                 cosine_fn: Callable[[str, TurnConstraints], float | None] = top_text_cosine,
                 all_prefixes: set[str] | None = None, clock: Callable[[], float] = time.monotonic,
                 families_of: Callable[[str], list[str]] | None = None) -> None:
        self.search_fn, self.cosine_fn, self.clock = search_fn, cosine_fn, clock
        self._prefixes = all_prefixes
        self.families_of = families_of or catalog_families_of
        self._cache: dict[str, tuple[float, list[CatalogHit]]] = {}

    @property
    def all_prefixes(self) -> set[str]:
        if self._prefixes is None:
            self._prefixes = catalog_prefixes()
        return self._prefixes

    def search(self, text: str, c: TurnConstraints, top_k: int) -> list[CatalogHit]:
        """search_fn behind a short in-process cache keyed by text + constraints + k."""
        key = f"{text}\x00{c.model_dump_json()}\x00{top_k}"
        ttl = get_settings().catalog_search.result_cache_ttl_s
        now = self.clock()
        cached = self._cache.get(key)
        if cached and now - cached[0] <= ttl:
            return list(cached[1])
        hits = self.search_fn(text, c, top_k=top_k)
        self._cache[key] = (now, list(hits))
        return hits

    def is_weak(self, hits: list[CatalogHit], cosine: float | None) -> bool:
        cfg = get_settings().crag
        return len(hits) < cfg.catalog_min_results or cosine is None or cosine < cfg.catalog_min_score

    def _try(self, text: str, c: TurnConstraints, k: int) -> tuple[list[CatalogHit], bool]:
        hits = self.search(text, c, k)
        return hits, self.is_weak(hits, self.cosine_fn(text, c) if hits else None)

    @tracing.observe(name="catalog_crag")
    def _crag(self, text: str, c: TurnConstraints, hits: list[CatalogHit]) -> CatalogResult:
        s = get_settings()
        applied: list[str] = []
        best, weak = hits, True
        for name, relaxed in relaxations(c, list(s.crag.catalog_relax_steps), self.all_prefixes, self.families_of):
            applied.append(name)
            found, weak = self._try(text, relaxed, s.crag.catalog_retry_k)
            best = found or best
            if not weak:
                best = found
                break
        if not applied:  # nothing soft to relax: one retry with a larger k
            found, weak = self._try(text, c, s.crag.catalog_retry_k)
            best = found or best
        return CatalogResult(hits=best, weak=weak, crag_triggered=True, relaxations=applied)

    @tracing.observe(name="catalog_search")
    def search_with_crag(self, text: str, c: TurnConstraints, top_k: int | None = None) -> CatalogResult:
        """`top_k` asks for more hits than the default when the user wants more products (never fewer)."""
        try:
            hits, weak = self._try(text, c, max(top_k or 0, get_settings().catalog_search.top_k))
            if not weak:
                return CatalogResult(hits=hits)
            return self._crag(text, c, hits).model_copy(update={"hits_before_crag": len(hits)})
        except Exception as exc:  # Qdrant or index errors: the answer says search is unavailable
            logger.error("catalog search failed: {}", exc)
            return CatalogResult(weak=True, error=f"catalog search failed: {exc}")
