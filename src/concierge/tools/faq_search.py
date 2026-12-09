"""FAQ RAG helpers (CLAUDE.md §6 FAQ path, design §5.6): search, weak check and one query rewrite."""
from __future__ import annotations

import json
import re
from collections.abc import Callable

from loguru import logger
from pydantic import BaseModel

from concierge import tracing
from concierge.config import get_settings
from concierge.llm.client import LLMError, chat_json
from concierge.llm.prompts import get_prompt_text
from concierge.memory.long_term import FaqHit, search_faq

REWRITE_PROMPT = "kapruka-faq-rewrite"


class RewriteOut(BaseModel):
    query: str


_BRAND = re.compile(r"\b(?:www\.)?kapruka(?:\.com|\.lk)?(?:'s)?\b", re.I)


def strip_brand(question: str) -> str:
    """Every FAQ page is Kapruka's, so the brand word adds no meaning and only inflates the cosine (notebook 04)."""
    text = " ".join(_BRAND.sub(" ", question).split())
    text = re.sub(r"\s+([?.!,])", r"\1", text)
    return text if re.search(r"\w", text) else question


@tracing.observe(name="faq_search")
def faq_rag(question: str, k: int, search_fn: Callable[..., list[FaqHit]] = search_faq) -> list[FaqHit]:
    try:
        return search_fn(strip_brand(question), k)
    except Exception as exc:  # index errors: the FAQ agent falls back to the web or says it cannot answer
        logger.error("FAQ search failed: {}", exc)
        return []


def is_weak_faq(hits: list[FaqHit]) -> bool:
    return not hits or hits[0].score < get_settings().crag.faq_min_score


def rewrite_query(question: str, chat_json_fn: Callable[..., RewriteOut] = chat_json) -> str:
    """One small LLM call that turns a chatty question into a clear FAQ search query."""
    try:
        out = chat_json_fn([{"role": "system", "content": get_prompt_text(REWRITE_PROMPT)},
                            {"role": "user", "content": json.dumps({"question": question}, ensure_ascii=False)}],
                           RewriteOut, name="faq_query_rewrite")
        return out.query.strip() or question
    except LLMError as exc:
        logger.warning("FAQ query rewrite failed, using the question: {}", exc)
        return question
