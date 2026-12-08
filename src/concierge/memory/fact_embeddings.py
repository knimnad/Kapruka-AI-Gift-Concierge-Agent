"""Embedding cache for free-text (taste) profile facts: `data/profile_embeddings.json` (CLAUDE.md §6 format).

The JSON profiles are the source of truth. `sync()` makes the cache match them: it embeds new facts, drops
facts that are gone, and re-embeds everything when the model or the embed-text template changes.
Allergies and other structured fields are never embedded: they are loaded by exact lookup only.
"""
from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path
from typing import Callable

import numpy as np
from loguru import logger
from pydantic import BaseModel

from concierge.config import PROJECT_ROOT, get_settings
from concierge.crawler.store import write_json_atomic
from concierge.ingest.rules_config import get_profile_mapping
from concierge.llm.client import embed
from concierge.memory.semantic import Fact, UserProfile

EmbedFn = Callable[[list[str], str], np.ndarray]
CACHE_PATH = PROJECT_ROOT / "data" / "profile_embeddings.json"


class CachedFact(BaseModel):
    user_id: str
    recipient: str
    field: str
    topic: str | None
    text: str
    embed_text: str
    embedding: list[float]


def fact_key(user_id: str, recipient: str, field: str, text: str) -> str:
    return hashlib.sha256(f"{user_id}|{recipient}|{field}|{' '.join(text.strip().lower().split())}".encode()).hexdigest()


class FactEmbeddingCache:
    def __init__(self, path: Path = CACHE_PATH, *, model: str | None = None, template: str | None = None,
                 embed_fn: EmbedFn = embed) -> None:
        settings = get_settings()
        self.path = Path(path)
        self.model = model or settings.env.embed_model
        self.template = template or settings.recall.fact_embed_template
        self.embed_fn = embed_fn
        self.dim: int | None = None
        self.vectors: dict[str, CachedFact] = {}
        self._stored_model: str | None = None
        # Distill syncs in a background thread while Recall reads: every access to `vectors` holds this lock
        self._lock = threading.RLock()
        self._load()

    # ---------- file ----------

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            self._stored_model = data.get("model")
            self.dim = data.get("dim")
            self.vectors = {k: CachedFact.model_validate(v) for k, v in data.get("vectors", {}).items()}
        except (json.JSONDecodeError, ValueError, AttributeError, OSError) as err:
            logger.warning("fact embedding cache unreadable ({}); it will be rebuilt", str(err)[:120])
            self.vectors, self.dim, self._stored_model = {}, None, None

    def save(self) -> None:
        with self._lock:
            self._save()

    def _save(self) -> None:
        write_json_atomic(self.path, {"model": self.model, "dim": self.dim,
                                      "vectors": {k: v.model_dump() for k, v in self.vectors.items()}})
        self._stored_model = self.model

    # ---------- helpers ----------

    def embed_text(self, value: str, topic: str | None) -> str:
        return self.template.format(value=value, topic=topic or "general")

    def _embed(self, entries: list[CachedFact]) -> None:
        if not entries:
            return
        vecs = self.embed_fn([e.embed_text for e in entries], "passage")
        self.dim = int(vecs.shape[1])
        for e, v in zip(entries, vecs):
            e.embedding = [float(x) for x in v]

    def _entry(self, user_id: str, recipient: str, field: str, fact: Fact) -> CachedFact:
        return CachedFact(user_id=user_id, recipient=recipient, field=field, topic=fact.topic, text=fact.value,
                          embed_text=self.embed_text(fact.value, fact.topic), embedding=[])

    # ---------- public ----------

    def sync(self, profiles: dict[str, UserProfile]) -> dict[str, int]:
        with self._lock:
            return self._sync(profiles)

    def _sync(self, profiles: dict[str, UserProfile]) -> dict[str, int]:
        taste_fields = get_profile_mapping().taste_fields
        wanted: dict[str, CachedFact] = {}
        for user_id, profile in profiles.items():
            for rkey, rec in profile.recipients.items():
                for field in taste_fields:
                    for fact in getattr(rec.taste, field):
                        wanted[fact_key(user_id, rkey, field, fact.value)] = self._entry(user_id, rkey, field, fact)
        model_changed = self._stored_model is not None and self._stored_model != self.model
        stats = {"added": 0, "removed": 0, "reembedded": 0}
        todo: list[CachedFact] = []
        for key, entry in wanted.items():
            old = self.vectors.get(key)
            if old is None:
                stats["added"] += 1
            elif model_changed or old.embed_text != entry.embed_text or not old.embedding:
                stats["reembedded"] += 1
            else:
                old.topic = entry.topic
                continue
            todo.append(entry)
            self.vectors[key] = entry
        for key in [k for k in self.vectors if k not in wanted]:
            del self.vectors[key]
            stats["removed"] += 1
        self._embed(todo)
        if any(stats.values()) or model_changed or not self.path.exists():
            self.save()
        if any(stats.values()):
            logger.info("fact cache sync: {}", stats)
        return stats

    def upsert(self, user_id: str, recipient: str, field: str, fact: Fact) -> None:
        entry = self._entry(user_id, recipient, field, fact)
        with self._lock:
            self._embed([entry])
            self.vectors[fact_key(user_id, recipient, field, fact.value)] = entry

    def remove(self, user_id: str, recipient: str, field: str, text: str) -> None:
        with self._lock:
            self.vectors.pop(fact_key(user_id, recipient, field, text), None)

    def facts_for(self, user_id: str, recipient: str) -> list[CachedFact]:
        with self._lock:
            return [v for v in self.vectors.values() if v.user_id == user_id and v.recipient == recipient]

    def matrix(self, facts: list[CachedFact]) -> np.ndarray:
        if not facts:
            return np.zeros((0, self.dim or 0), dtype=np.float32)
        return np.asarray([f.embedding for f in facts], dtype=np.float32)
