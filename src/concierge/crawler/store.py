"""Crawl files: atomic JSON writes and JSONL checkpoints for resume."""
from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Iterator

from loguru import logger

from concierge.config import PROJECT_ROOT

DATA_DIR = PROJECT_ROOT / "data"
STATE_DIR = DATA_DIR / "crawl_state"


REPLACE_TRIES = 6


def write_json_atomic(path: Path, obj: Any) -> None:
    """Write JSON to a temp file in the same folder, then rename: a crash never leaves half a file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2)
            f.write("\n")
        for attempt in range(REPLACE_TRIES):
            try:
                os.replace(tmp, path)
                break
            except PermissionError:
                # Windows: another process (OneDrive sync, crawl_status) has the file open for a moment
                if attempt == REPLACE_TRIES - 1:
                    raise
                time.sleep(0.2 * (attempt + 1))
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


class JsonlCheckpoint:
    """Append-only JSONL file of finished work, so a stopped crawl resumes where it stopped.

    Each line is one record plus its key (`_key`). Every append is flushed and fsynced. A line
    broken by a crash is skipped when reading, and the next append starts on a fresh line.
    """

    KEY = "_key"

    def __init__(self, path: Path):
        self.path = Path(path)

    def _lines(self) -> Iterator[dict[str, Any]]:
        if not self.path.exists():
            return
        with self.path.open(encoding="utf-8") as f:
            for n, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    logger.warning("{}: skipping broken line {}", self.path.name, n)
                    continue
                if isinstance(obj, dict):
                    yield obj

    def done_keys(self) -> set[str]:
        return {str(obj[self.KEY]) for obj in self._lines() if self.KEY in obj}

    def records(self) -> Iterator[dict[str, Any]]:
        for obj in self._lines():
            yield {k: v for k, v in obj.items() if k != self.KEY}

    def append(self, record: dict[str, Any], key: str) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps({self.KEY: key, **record}, ensure_ascii=False) + "\n"
        with self.path.open("a+b") as f:
            f.seek(0, os.SEEK_END)
            if f.tell() > 0:
                f.seek(-1, os.SEEK_END)
                if f.read(1) != b"\n":  # the last write was cut off by a crash
                    line = "\n" + line
            f.write(line.encode("utf-8"))
            f.flush()
            os.fsync(f.fileno())
