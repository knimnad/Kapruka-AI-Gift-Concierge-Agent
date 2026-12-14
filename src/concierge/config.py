"""Settings: thresholds from config/settings.yaml + secrets and model names from .env.

One validated object, `Settings`, is the only way the rest of the code reads configuration.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, Mapping

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, SecretStr, field_validator

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


# ---------- .env ----------

class EnvSettings(_Section):
    llm_provider: Literal["openai", "gemini", "openrouter"] = "openai"
    llm_model: str = "gpt-4o-mini"
    critic_model: str | None = None   # Reflect critic only; unset = llm_model
    openai_api_key: SecretStr | None = None
    gemini_api_key: SecretStr | None = None
    openrouter_api_key: SecretStr | None = None
    embed_provider: Literal["fastembed", "openai"] = "fastembed"
    embed_model: str = "BAAI/bge-small-en-v1.5"
    clip_image_model: str = "Qdrant/clip-ViT-B-32-vision"
    clip_text_model: str = "Qdrant/clip-ViT-B-32-text"
    vision_provider: Literal["ollama", "gemini"] = "ollama"
    vision_model: str = "qwen2.5vl:3b"
    ollama_host: str = "http://localhost:11434"
    qdrant_mode: Literal["local", "url"] = "local"
    qdrant_path: str = "./qdrant_data"
    qdrant_url: str | None = None
    qdrant_api_key: SecretStr | None = None
    tracing_enabled: bool = True
    langfuse_public_key: str | None = None
    langfuse_secret_key: SecretStr | None = None
    langfuse_base_url: str = "https://cloud.langfuse.com"
    tavily_api_key: SecretStr | None = None

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> "EnvSettings":
        values: dict[str, Any] = {}
        for name in cls.model_fields:
            raw = env.get(name.upper())
            if raw is None or raw.strip() == "":
                continue  # empty string counts as unset
            values[name] = raw.strip()
        return cls(**values)


# ---------- settings.yaml sections ----------

class ModelPrice(_Section):
    input: float
    output: float


class LLMSettings(_Section):
    temperature: float
    timeout_s: float
    max_retries: int
    backoff_base_s: float
    json_validation_retries: int
    pricing_usd_per_1m: dict[str, ModelPrice]


class EmbedSettings(_Section):
    batch_size: int
    cache_size: int
    query_prefix: str
    sparse_model: str = "Qdrant/bm25"   # BM25 sparse vectors (FastEmbed); IDF applied by Qdrant


class TracingSettings(_Section):
    flush_on_exit: bool
    prompt_fetch_timeout_s: int
    remote_cooldown_s: float


class ShortTermSettings(_Section):
    max_turns: int
    token_budget: int


class RecallSettings(_Section):
    st_share: float
    lt_share: float
    token_budget: int
    recall_top_k: int
    recall_min_score: float
    recall_load_all_threshold: int
    fact_embed_template: str
    use_query_prefix: bool = True  # Recall only; catalog/FAQ search always use embeddings.query_prefix


class DistillSettings(_Section):
    distill_dup_threshold: float
    min_message_chars: int


class ProfileSettings(_Section):
    min_attribute_coverage: float
    stale_after_days: dict[str, int]


class CatalogSearchSettings(_Section):
    top_k: int
    prefetch_k: int
    branches: dict[Literal["text", "image", "sparse"], bool]
    result_cache_ttl_s: int


class CragSettings(_Section):
    catalog_min_score: float
    catalog_min_results: int
    catalog_retry_k: int
    budget_relax_pct: float
    faq_min_score: float
    faq_retry_k: int
    catalog_relax_steps: list[Literal["budget", "category", "colours"]] = ["budget", "category", "colours"]


class CagSettings(_Section):
    threshold: float
    ttl_stable_hours: float
    ttl_time_sensitive_hours: float
    time_sensitive_keywords: list[str] = []


class RouterSettings(_Section):
    min_confidence: float
    # a delivery date is kept only when the message says one of these (or a number such as "15th", "12/25")
    date_words: list[str] = []


class ReflectionSettings(_Section):
    max_iterations: int
    safety_check_enabled: bool
    critic_enabled: bool = True
    research_top_k: int = 15
    faq_max_iterations: int = 1             # FAQ-only answers: one round, then the honest FAQ fallback
    skip_critic_when_code_fails: bool = True  # the code check already failed the round: no critic call
    chat_max_iterations: int = 1            # direct / preference-update answers with no products: one round


class EnrichmentSettings(_Section):
    llm_fallback: bool = False   # off by default (CLAUDE.md 2a Step 5)
    fallback_sample: int = 20    # at most this many products per run when it is on


class TavilySettings(_Section):
    max_calls_per_day: int
    max_results: int = 3
    usage_path: str = "data/tavily_usage.json"


class SynthesiserSettings(_Section):
    max_products: int = 3          # products per answer by default
    max_products_asked: int = 6    # the most shown when the user asks for more ("give me 10")


class ClarifySettings(_Section):
    enabled: bool = True   # a vague gift request (no kind of gift, no budget, no known likes) gets one question
    # with one of these in the message the user does not want questions: search at once
    skip_words: list[str] = ["anything", "surprise me", "you choose", "you pick", "up to you", "whatever",
                             "any idea", "any ideas"]


class ChatSettings(_Section):
    recent_turns: int = 4      # earlier turns the chat reply sees, so "and you?" makes sense
    answer_chars: int = 300    # each earlier answer is cut to this many characters (product lists are long)


class OrchestratorSettings(_Section):
    max_workers: int = 3
    distill_in_background: bool = True
    distill_wait_s: float = 20


class ApiSettings(_Section):
    distill_wait_s: float = 20  # after the answer, keep the stream open this long for Distill's "memory saved"
    cors_origins: list[str] = ["http://localhost:5173"]


class Settings(_Section):
    env: EnvSettings
    llm: LLMSettings
    embeddings: EmbedSettings
    tracing: TracingSettings
    short_term: ShortTermSettings
    recall: RecallSettings
    distill: DistillSettings
    profile: ProfileSettings
    catalog_search: CatalogSearchSettings
    crag: CragSettings
    cag: CagSettings
    router: RouterSettings
    reflection: ReflectionSettings
    tavily: TavilySettings
    enrichment: EnrichmentSettings = EnrichmentSettings()
    synthesiser: SynthesiserSettings = SynthesiserSettings()
    clarify: ClarifySettings = ClarifySettings()
    chat: ChatSettings = ChatSettings()
    orchestrator: OrchestratorSettings = OrchestratorSettings()
    api: ApiSettings = ApiSettings()

    @field_validator("recall")
    @classmethod
    def _shares_sum_to_one(cls, v: RecallSettings) -> RecallSettings:
        if abs(v.st_share + v.lt_share - 1.0) > 1e-6:
            raise ValueError("recall.st_share + recall.lt_share must equal 1.0")
        return v


def load_settings(yaml_path: Path, env: Mapping[str, str]) -> Settings:
    """Pure loader (no global state) so tests can pass their own YAML and env."""
    data = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8")) or {}
    return Settings(env=EnvSettings.from_env(env), **data)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    return load_settings(PROJECT_ROOT / "config" / "settings.yaml", os.environ)
