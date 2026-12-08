"""Qdrant client factory and collection names (CLAUDE.md §7 2b, design §5.8).

Local embedded mode (`QDRANT_MODE=local`, a folder on disk) for development, or a Docker/Cloud URL with an
API key. One client per process: embedded Qdrant locks its folder, so a second client would fail.
"""
from __future__ import annotations

import threading
from pathlib import Path

from loguru import logger
from qdrant_client import QdrantClient

from concierge.config import PROJECT_ROOT, Settings, get_settings

CATALOG = "kapruka_catalog"
FAQ = "kapruka_faq"
CAG = "cag_cache"

DATA = PROJECT_ROOT / "data"
MANIFEST_PATH = DATA / "index_manifest.json"

_client: QdrantClient | None = None
_lock = threading.Lock()


def _local_path(raw: str) -> str:
    path = Path(raw)
    return str(path if path.is_absolute() else PROJECT_ROOT / path)


def get_qdrant(settings: Settings | None = None) -> QdrantClient:
    """The process-wide Qdrant client (created on first use)."""
    global _client
    with _lock:
        if _client is None:
            env = (settings or get_settings()).env
            if env.qdrant_mode == "url":
                if not env.qdrant_url:
                    raise ValueError("QDRANT_MODE=url needs QDRANT_URL")
                key = env.qdrant_api_key.get_secret_value() if env.qdrant_api_key else None
                logger.info("Qdrant: connecting to {} (api key {})", env.qdrant_url, "set" if key else "not set")
                _client = QdrantClient(url=env.qdrant_url, api_key=key)
            else:
                path = _local_path(env.qdrant_path)
                logger.info("Qdrant: local folder {}", path)
                _client = QdrantClient(path=path)
        return _client


def close_qdrant() -> None:
    """Close and forget the client (releases the local folder lock)."""
    global _client
    with _lock:
        if _client is not None:
            try:
                _client.close()
            except Exception as exc:  # closing must never break shutdown
                logger.warning("Qdrant close failed: {}", exc)
        _client = None
