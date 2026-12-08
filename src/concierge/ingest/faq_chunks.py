"""Heading-aware chunking of the crawled FAQ / policy pages (CLAUDE.md 2b, Week 05).

Split on Markdown headings first (the heading path becomes `section`, e.g. "Delivery > Outstation"), then pack
paragraphs up to `max_tokens`. A single paragraph longer than that is split by sentences.
"""
from __future__ import annotations

import re
import uuid

from pydantic import BaseModel

from concierge.memory.tokens import count_tokens

_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_SENTENCE = re.compile(r"(?<=[.!?])\s+")
_NOISE = {"skip to content"}


class FaqChunk(BaseModel):
    id: str
    url: str
    title: str
    section: str
    text: str


def _clean_heading(text: str) -> str:
    text = _LINK.sub(r"\1", text)
    return re.sub(r"[*_`#]+", "", text).strip()


def _sections(markdown: str) -> list[tuple[list[str], list[str]]]:
    """[(heading path, paragraphs)] in page order."""
    out: list[tuple[list[str], list[str]]] = []
    path: list[tuple[int, str]] = []
    paras: list[str] = []
    buf: list[str] = []

    def flush_para() -> None:
        text = " ".join(_LINK.sub(r"\1", " ".join(buf)).split())
        buf.clear()
        if text and text.lower() not in _NOISE:
            paras.append(text)

    def flush_section() -> None:
        flush_para()
        if paras:
            out.append(([h for _, h in path], list(paras)))
        paras.clear()

    for line in (markdown or "").splitlines():
        m = _HEADING.match(line.strip())
        if m:
            flush_section()
            level, title = len(m.group(1)), _clean_heading(m.group(2))
            while path and path[-1][0] >= level:
                path.pop()
            if title:
                path.append((level, title))
        elif not line.strip():
            flush_para()
        else:
            buf.append(line.strip())
    flush_section()
    return out


def _pieces(paragraph: str, max_tokens: int) -> list[str]:
    if count_tokens(paragraph) <= max_tokens:
        return [paragraph]
    return [s for s in _SENTENCE.split(paragraph) if s.strip()]


def _pack(paragraphs: list[str], max_tokens: int) -> list[str]:
    chunks: list[str] = []
    current: list[str] = []
    for para in paragraphs:
        long_para = count_tokens(para) > max_tokens
        joiner = " " if long_para else "\n\n"
        for piece in _pieces(para, max_tokens):
            candidate = (joiner.join([*current, piece])) if current else piece
            if current and count_tokens(candidate) > max_tokens:
                chunks.append(joiner.join(current))
                current = [piece]
            else:
                current.append(piece)
        if long_para and current:  # do not glue the tail of a split paragraph to the next paragraph
            chunks.append(" ".join(current))
            current = []
    if current:
        chunks.append("\n\n".join(current))
    return chunks


def chunk_faq(pages: list[dict], max_tokens: int = 350) -> list[FaqChunk]:
    chunks: list[FaqChunk] = []
    for page in pages:
        url, title = page.get("url") or "", page.get("title") or ""
        n = 0  # page-wide counter: a heading can repeat on one page, ids must not
        for path, paragraphs in _sections(page.get("markdown") or ""):
            section = " > ".join(path) or title
            for text in _pack(paragraphs, max_tokens):
                cid = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{url}|{section}|{n}"))
                chunks.append(FaqChunk(id=cid, url=url, title=title, section=section, text=text))
                n += 1
    return chunks
