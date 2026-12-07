"""Phase 0 smoke test: one real chat() call + one embed(), traced in LangFuse.

Usage: python scripts/smoke_llm.py   (or `make smoke`)
"""
from __future__ import annotations

import sys

from concierge import tracing
from concierge.config import get_settings
from concierge.llm.client import chat, embed, embedding_model_name, usage_tracker
from concierge.llm.prompts import get_prompt_text


@tracing.observe(name="smoke_turn")
def smoke_turn() -> str:
    r = chat(
        [
            {"role": "system", "content": get_prompt_text("kapruka-smoke-system")},
            {"role": "user", "content": "Say hello to a customer from Kandy."},
        ],
        name="smoke_chat",
    )
    vec = embed(["hello"], kind="query")
    print(f"embedding: {embedding_model_name()} dim={vec.shape[1]}")
    return r.text


def main() -> int:
    s = get_settings()
    key = s.env.openai_api_key if s.env.llm_provider == "openai" else s.env.gemini_api_key
    if key is None:
        print(f"No API key for provider '{s.env.llm_provider}'. Fill in .env (see .env.example).")
        return 1
    print(f"provider={s.env.llm_provider} model={s.env.llm_model} tracing={'on' if tracing.is_enabled() else 'off'}")
    with tracing.trace_turn(session_id="smoke", user_id="dev", tags=["smoke"]):
        reply = smoke_turn()
        url = tracing.get_trace_url()
    t = usage_tracker.totals()
    print(f"reply: {reply}")
    print(f"tokens in/out: {t['input_tokens']}/{t['output_tokens']}  latency: {t['latency_ms']:.0f} ms  cost: ${t['cost_usd']:.6f}")
    print(f"trace: {url or '(tracing off)'}")
    tracing.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
