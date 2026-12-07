"""Crawl files: atomic JSON writes (and, from Task 5, JSONL checkpoints for resume)."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from concierge.config import PROJECT_ROOT

DATA_DIR = PROJECT_ROOT / "data"
STATE_DIR = DATA_DIR / "crawl_state"


def write_json_atomic(path: Path, obj: Any) -> None:
    """Write JSON to a temp file in the same folder, then rename: a crash never leaves half a file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2)
            f.write("\n")
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
