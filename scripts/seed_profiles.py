"""Reset the demo recipient profiles from data/seed_profiles.json and rebuild the fact embedding cache.

Usage: python scripts/seed_profiles.py      (or `make seed`)
"""
from __future__ import annotations

import json
import sys

from concierge.config import PROJECT_ROOT
from concierge.memory.fact_embeddings import FactEmbeddingCache
from concierge.memory.semantic import ProfileStore, UserProfile

SEED = PROJECT_ROOT / "data" / "seed_profiles.json"


def main() -> int:
    seeds = {uid: UserProfile.model_validate(p) for uid, p in json.loads(SEED.read_text("utf-8")).items()}
    store = ProfileStore()
    store.replace_all(seeds)
    stats = FactEmbeddingCache().sync(store.load())
    print(f"seeded {len(seeds)} users into {store.path.relative_to(PROJECT_ROOT)}")
    print(f"added={stats['added']} removed={stats['removed']} reembedded={stats['reembedded']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
