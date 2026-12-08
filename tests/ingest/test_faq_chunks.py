"""Heading-aware FAQ chunking (CLAUDE.md 2b, design §5.8)."""
from __future__ import annotations

from concierge.ingest.faq_chunks import FaqChunk, chunk_faq
from concierge.memory.tokens import count_tokens

LONG = " ".join(f"Sentence number {i} explains how outstation delivery works for this district." for i in range(80))
PAGE = {
    "url": "https://www.kapruka.com/shop/faq",
    "title": "Kapruka FAQ",
    "markdown": "Skip to content\n\n# Delivery\n\nWe deliver island wide.\n\n## Outstation\n\n"
                "Outstation orders take 2 days.\n\n" + LONG + "\n\n## [Same Day](https://x.y)\n\nOrder before 2 pm.\n\n"
                "# Payments\n\nWe accept **cards** and cash on delivery.",
}


def test_chunks_keep_heading_path_and_size_limit():
    chunks = chunk_faq([PAGE], max_tokens=120)
    assert all(isinstance(c, FaqChunk) for c in chunks)
    sections = [c.section for c in chunks]
    assert "Delivery" in sections
    assert "Delivery > Outstation" in sections
    assert "Delivery > Same Day" in sections        # link markup removed from the heading
    assert "Payments" in sections                   # a new level-1 heading resets the path
    assert all(count_tokens(c.text) <= 120 for c in chunks)
    out = [c for c in chunks if c.section == "Delivery > Outstation"]
    assert len(out) >= 3                            # the long paragraph was split by sentences
    assert out[0].text.startswith("Outstation orders take 2 days.")
    assert all(c.url == PAGE["url"] and c.title == PAGE["title"] for c in chunks)
    assert not any("Skip to content" in c.text for c in chunks)


def test_chunk_ids_stable_across_runs():
    a = [c.id for c in chunk_faq([PAGE], max_tokens=120)]
    b = [c.id for c in chunk_faq([PAGE], max_tokens=120)]
    assert a == b and len(set(a)) == len(a)


def test_page_without_headings_uses_title_as_section():
    page = {"url": "https://www.kapruka.com/x", "title": "Order Status", "markdown": "Track your order here."}
    [c] = chunk_faq([page])
    assert c.section == "Order Status" and c.text == "Track your order here."


def test_link_markup_is_removed_from_text():
    page = {"url": "u", "title": "T", "markdown": "# Pay\n\n[Cash on delivery](https://www.kapruka.com/x) is limited."}
    [c] = chunk_faq([page])
    assert c.text == "Cash on delivery is limited."
