"""Which earlier products a follow-up means (chat flow, 2026-12-11).

"The second one" is resolved by code, not by the LLM: in the live test the latest answer showed one product, and the
router picked that one for "the second one you showed". Code takes the latest turn that showed at least that many
products. Without an ordinal ("can it reach Galle?"), the router's ids are kept, but only ids shown in this chat.
"""
from __future__ import annotations

import re

from concierge.memory.short_term import Turn

_WORDS = {"first": 1, "1st": 1, "second": 2, "2nd": 2, "third": 3, "3rd": 3, "fourth": 4, "4th": 4, "fifth": 5,
          "5th": 5, "last": -1}
_ORDINAL = re.compile(r"\b(first|1st|second|2nd|third|3rd|fourth|4th|fifth|5th|last)\s+"
                      r"(?:one|option|product|item|gift|choice)\b"
                      r"|\b(?:number|no\.?|option|#)\s*([1-5])\b", re.I)


def _ordinal(message: str) -> int | None:
    m = _ORDINAL.search(message)
    if not m:
        return None
    return _WORDS[m.group(1).lower()] if m.group(1) else int(m.group(2))


def resolve_refs(message: str, router_ids: list[str], turns: list[Turn]) -> list[str]:
    """The ids of earlier products this message is about (empty when none)."""
    n = _ordinal(message)
    if n is not None:
        for t in reversed(turns):
            shown = t.shown_products
            if shown and (n == -1 or len(shown) >= n):
                return [shown[-1 if n == -1 else n - 1].id]
    shown_ids = {p.id for t in turns for p in t.shown_products}
    return [i for i in dict.fromkeys(router_ids) if i in shown_ids]
