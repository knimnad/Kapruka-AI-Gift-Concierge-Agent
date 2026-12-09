"""FAQ agent (CLAUDE.md §6 FAQ path, design §5.6): CAG → FAQ RAG → FAQ CRAG (rewrite, then Tavily on kapruka.com).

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
from concierge.tools.faq_search import faq_rag, is_weak_faq, rewrite_query
from concierge.tools.web_search import TavilySearch

FIRST_K = 5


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

    def run(self, state: AgentState, *, allow_cag: bool = True, allow_web: bool = True) -> FaqResult:
        question = state.message
        try:
            if allow_cag and _faq_only(state):
                entry = self.cag.lookup(question)
                if entry is not None:
                    return FaqResult(cached_answer=entry.answer, sources=entry.sources, cag_hit=True)
            chunks = self.rag_fn(question, FIRST_K)
            if not is_weak_faq(chunks):
                return FaqResult(chunks=chunks, sources=_sources(chunks, []))
            return self._crag(question, allow_web)
        except Exception as exc:  # never end the turn on a tool error
            logger.error("FAQ agent failed: {}", exc)
            return FaqResult(incomplete=True, error=f"FAQ search failed: {exc}")

    def save_to_cag(self, state: AgentState, draft: Draft, result: FaqResult) -> bool:
        """Cache the reviewed answer only when every CAG rule holds (CLAUDE.md §6 "Save to CAG")."""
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
