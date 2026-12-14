"""FAQ RAG helpers: search, weak check and one query rewrite."""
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


_QUESTION_WORDS = r"what|how|which|where|when|why|who|can|could|do|does|is|are|will|would|should"
_SPLIT_RE = re.compile(rf"\?\s+|,?\s+and\s+(?=(?:{_QUESTION_WORDS})\b)", re.I)
MAX_PARTS = 3


def split_questions(text: str) -> list[str]:
    """The separate questions in one message: "What payment methods can I use, and what is your return policy?"
    → two parts. One search for both finds only one topic (live 2026-12-14). A single question comes back as is."""
    parts = [p.strip(" ?,") for p in _SPLIT_RE.split(text.strip())]
    parts = [p for p in parts if len(p.split()) >= 3]
    return parts[:MAX_PARTS] if len(parts) > 1 else [text]
