"""FAQ agent: CAG → FAQ RAG → FAQ CRAG (rewrite, then Tavily on kapruka.com).

Saving to CAG happens only after Reflect passes (`save_to_cag`, called by the orchestrator).
"""
from __future__ import annotations

from collections.abc import Callable

from loguru import logger

from concierge import tracing
from concierge.agents.types import AgentState, Draft, FaqResult
from concierge.config import get_settings
from concierge.memory.long_term import FaqHit
from concierge.tools.cag_cache import CagCache, cacheable, is_kapruka_url, is_time_sensitive
from concierge.tools.faq_search import faq_rag, is_weak_faq, rewrite_query, split_questions
from concierge.tools.web_search import TavilySearch

FIRST_K = 5
PER_PART_K = 3  # a two-part question keeps the best 3 chunks of each part


def _sources(chunks: list[FaqHit], web_urls: list[str]) -> list[str]:
    urls = [c.url for c in chunks] + web_urls
    return [u for u in dict.fromkeys(urls) if u and is_kapruka_url(u)]


def _faq_only(state: AgentState) -> bool:
    return state.route is not None and list(state.route.intents) == ["faq"]


class FaqAgent:
    def __init__(self, cag: CagCache | None = None, web: TavilySearch | None = None,
                 rag_fn: Callable[[str, int], list[FaqHit]] = faq_rag,
                 rewrite_fn: Callable[[str], str] = rewrite_query) -> None:
        self.cag = cag or CagCache()
        self.web = web or TavilySearch.default()
        self.rag_fn, self.rewrite_fn = rag_fn, rewrite_fn

    @tracing.observe(name="faq_crag")
    def _crag(self, question: str, allow_web: bool) -> FaqResult:
        query = self.rewrite_fn(question)
        chunks = self.rag_fn(query, get_settings().crag.faq_retry_k)
        if not is_weak_faq(chunks):
            return FaqResult(chunks=chunks, sources=_sources(chunks, []), crag_triggered=True)
        if not allow_web:
            return FaqResult(chunks=chunks, sources=_sources(chunks, []), crag_triggered=True)
        web = self.web.search(query)
        reason = getattr(self.web, "last_reason", None)
        return FaqResult(chunks=chunks, web=web, sources=_sources(chunks, [w.url for w in web]), crag_triggered=True,
                         tavily_called=reason is None, incomplete=not web)

    def _search(self, question: str) -> list[FaqHit]:
        """One search, or one per part of a multi-part question: the best chunk of each part first (strongest
        part leading), then the rest, without repeats."""
        parts = split_questions(question)
        if len(parts) == 1:
            return self.rag_fn(question, FIRST_K)
        per_part = sorted((self.rag_fn(p, PER_PART_K) for p in parts),
                          key=lambda hits: hits[0].score if hits else 0.0, reverse=True)
        ordered = [h[0] for h in per_part if h] + [x for h in per_part for x in h[1:]]
        seen: set[tuple[str, str, str]] = set()
        out = []
        for h in ordered:
            if (h.url, h.section, h.text) not in seen:
                seen.add((h.url, h.section, h.text))
                out.append(h)
        return out

    def run(self, state: AgentState, *, allow_cag: bool = True, allow_web: bool = True) -> FaqResult:
        question = state.message
        try:
            if allow_cag and _faq_only(state):
                entry = self.cag.lookup(question)
                if entry is not None:
                    return FaqResult(cached_answer=entry.answer, sources=entry.sources, cag_hit=True)
            chunks = self._search(question)
            if not is_weak_faq(chunks):
                return FaqResult(chunks=chunks, sources=_sources(chunks, []))
            return self._crag(question, allow_web)
        except Exception as exc:  # never end the turn on a tool error
            logger.error("FAQ agent failed: {}", exc)
            return FaqResult(incomplete=True, error=f"FAQ search failed: {exc}")

    def save_to_cag(self, state: AgentState, draft: Draft, result: FaqResult) -> bool:
        """Cache the reviewed answer only when every CAG rule holds."""
        if result.cag_hit or state.route is None:
            return False
        if result.incomplete or draft.asked_question or draft.from_fallback:
            logger.info("not cached: an incomplete, fallback or question answer")
            return False
        terms: list[str] = []
        if state.profile is not None:
            for key, rec in state.profile.recipients.items():
                terms += [key.replace("_", " "), rec.relation, *(rec.aliases or []), *([rec.name] if rec.name else [])]
            if state.profile.user.name:
                terms.append(state.profile.user.name)
        names = [h.payload.get("name") or "" for h in (state.catalog.hits if state.catalog else [])]
        ok, why = cacheable(intents=list(state.route.intents), answer=draft.answer, sources=result.sources,
                            personal_terms=terms, product_names=names, shown_products=len(draft.product_ids))
        if not ok:
            logger.info("not cached: {}", why)
            return False
        kind = "time_sensitive" if is_time_sensitive(state.message, state.route.params.time_sensitive) else "stable"
        try:
            return self.cag.save(state.message, draft.answer, result.sources, kind)
        except Exception as exc:
            logger.error("CAG save failed: {}", exc)
            return False
