"""Upload every local prompt in concierge.llm.prompts to LangFuse prompt management.

Usage: python scripts/upload_prompts.py
"""
from __future__ import annotations

import sys

from concierge import tracing
from concierge.llm.prompts import REGISTRY


def main() -> int:
    if not tracing.is_enabled():
        print("Tracing is disabled (LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY missing or TRACING_ENABLED=false).")
        return 1
    client = tracing._client()
    for p in REGISTRY.values():
        client.create_prompt(
            name=p.name, prompt=p.text, labels=["production"], type="text",
            config={"local_version": p.version},
        )
        print(f"uploaded {p.name} (local v{p.version})")
    client.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
