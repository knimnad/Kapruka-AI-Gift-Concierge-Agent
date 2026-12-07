"""Shared helpers for crawler tests: real Kapruka fixtures (trimmed) live in tests/fixtures/kapruka/."""
from __future__ import annotations

from pathlib import Path

import pytest

from concierge.crawler.scope import load_scope

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "kapruka"
BASE = "https://www.kapruka.com"


def fx(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


@pytest.fixture
def scope():
    return load_scope()
