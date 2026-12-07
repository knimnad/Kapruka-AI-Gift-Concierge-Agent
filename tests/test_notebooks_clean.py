"""Submission notebooks must not leak local paths or terminal colour codes in their saved outputs."""
import re

import nbformat
import pytest

from concierge.config import PROJECT_ROOT

NOTEBOOKS = sorted((PROJECT_ROOT / "notebooks").glob("*.ipynb"))
LOCAL_PATH = re.compile(r"[A-Za-z]:\\?Users\\?", re.I)


def _output_texts(path):
    nb = nbformat.read(path, as_version=4)
    for cell in nb.cells:
        for out in cell.get("outputs", []):
            yield out.get("text", "") or ""
            for v in (out.get("data") or {}).values():
                yield v if isinstance(v, str) else ""


@pytest.mark.parametrize("path", NOTEBOOKS, ids=[p.name for p in NOTEBOOKS])
def test_notebook_outputs_are_clean(path):
    for text in _output_texts(path):
        assert "\x1b[" not in text, f"ANSI colour codes in {path.name}"
        assert not LOCAL_PATH.search(text), f"local Windows path in {path.name}"
