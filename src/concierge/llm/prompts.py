"""All prompts in one place, each with a name and a version (CLAUDE.md §8).

At runtime, `get_prompt_text(name)` loads the prompt from LangFuse prompt management and falls back
to the local text here. `scripts/upload_prompts.py` pushes these local prompts to LangFuse.
Names follow `kapruka-<role>`, e.g. `kapruka-router-system`.
"""
from __future__ import annotations

from dataclasses import dataclass

from concierge import tracing


@dataclass(frozen=True)
class Prompt:
    name: str
    version: int
    text: str


REGISTRY: dict[str, Prompt] = {}


def register(p: Prompt) -> Prompt:
    if p.name in REGISTRY:
        raise ValueError(f"prompt {p.name!r} is already registered")
    if not p.name.startswith("kapruka-") or p.version < 1:
        raise ValueError(f"prompt {p.name!r}: name must start with 'kapruka-' and version must be >= 1")
    REGISTRY[p.name] = p
    return p


def get_prompt_text(name: str) -> str:
    return tracing.fetch_prompt(name, fallback=REGISTRY[name].text)


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

SMOKE_SYSTEM = register(Prompt(
    name="kapruka-smoke-system",
    version=1,
    text="You are the Kapruka Gift-Concierge. Reply in one short friendly sentence.",
))

IMAGE_READ = register(Prompt(
    name="kapruka-image-read",
    version=1,
    text=(
        "You look at one product photo from Kapruka, a Sri Lankan gift shop. Describe ONLY what you "
        "can see. Do not guess hidden ingredients. If you are not sure about a list, return []. Return "
        "JSON with keys: caption (one sentence), visible_items, colours, possible_allergens (only "
        "allergens you can clearly see, e.g. nuts on top), text_on_product (or null), style, "
        "confidence (0 to 1)."
    ),
))
