"""HTML → clean Markdown for FAQ / policy pages (Week 05: clean text before chunking).

Drops page chrome (scripts, menus, header, footer, forms, breadcrumbs) and keeps headings,
paragraphs, lists, links (absolute), bold text and tables. Built on the stdlib DOM in parsers.py.
"""
from __future__ import annotations

import re
from urllib.parse import urljoin

from concierge.crawler.parsers import Node, parse_html

DROP_TAGS = {"script", "style", "nav", "header", "footer", "form", "noscript", "svg", "iframe", "button",
             "select", "template", "head"}
DROP_CLASS_WORDS = ("menu", "breadcrumb")
BLOCK_TAGS = {"p", "div", "section", "article", "main", "aside", "blockquote", "figure", "dl", "dd", "dt"}


def _dropped(node: Node) -> bool:
    if node.tag in DROP_TAGS:
        return True
    cls = node.attrs.get("class", "").lower()
    return any(word in cls for word in DROP_CLASS_WORDS)


def _inline(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def _plain(node: Node) -> str:
    return " ".join(node.text(skip=_dropped).split())


def _render(node: Node, base: str, out: list[str]) -> None:
    for child in node.children:
        if isinstance(child, str):
            out.append(_inline(child))
            continue
        tag = child.tag
        if _dropped(child) or tag == "img":
            continue
        if tag in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            text = _plain(child)
            if text:
                level = min(int(tag[1]), 4)
                out.append(f"\n\n{'#' * level} {text}\n\n")
        elif tag == "br":
            out.append("\n")
        elif tag == "li":
            inner: list[str] = []
            _render(child, base, inner)
            text = " ".join("".join(inner).split())
            if text:
                out.append(f"\n- {text}")
        elif tag in {"ul", "ol"}:
            out.append("\n\n")
            _render(child, base, out)
            out.append("\n\n")
        elif tag == "table":
            out.append("\n\n" + _table(child) + "\n\n")
        elif tag == "a":
            inner = []
            _render(child, base, inner)
            text = " ".join("".join(inner).split())
            href = child.attrs.get("href", "").strip()
            if text and href and not href.startswith(("javascript:", "#", "mailto:", "tel:")):
                out.append(f"[{text}]({urljoin(base, href)})")
            else:
                out.append(f" {text} " if text else "")
        elif tag in {"strong", "b"}:
            inner = []
            _render(child, base, inner)
            text = " ".join("".join(inner).split())
            if text:
                lead = " " if inner and inner[0][:1].isspace() else ""
                trail = " " if inner and inner[-1][-1:].isspace() else ""
                out.append(f"{lead}**{text}**{trail}")
        elif tag in BLOCK_TAGS or tag == "tr":
            out.append("\n\n")
            _render(child, base, out)
            out.append("\n\n")
        else:
            _render(child, base, out)


def _table(table: Node) -> str:
    rows: list[str] = []
    for i, tr in enumerate(table.find_all("tr")):
        cells = [" ".join(c.text().split()).replace("|", "/") for c in tr.children
                 if isinstance(c, Node) and c.tag in {"td", "th"}]
        if not cells:
            continue
        rows.append("| " + " | ".join(cells) + " |")
        if i == 0:
            rows.append("|" + " --- |" * len(cells))
    return "\n".join(rows)


def html_to_markdown(html: str, base_url: str) -> str:
    doc = parse_html(html)
    body = doc.find("body") or doc
    out: list[str] = []
    _render(body, base_url, out)
    lines = []
    for line in "".join(out).split("\n"):
        line = re.sub(r"[ \t]+", " ", line).strip()
        line = re.sub(r"\s+([.,;:!?])", r"\1", line)
        lines.append(line)
    text = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", text).strip()
