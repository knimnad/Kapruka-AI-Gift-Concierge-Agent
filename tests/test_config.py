import pytest
from pydantic import ValidationError

from concierge.config import PROJECT_ROOT, load_settings

YAML = PROJECT_ROOT / "config/settings.yaml"


def test_loads_yaml_thresholds():
    s = load_settings(YAML, env={})
    assert s.cag.threshold == 0.90
    assert s.distill.distill_dup_threshold == 0.90
    assert s.reflection.max_iterations == 3
    assert s.recall.recall_load_all_threshold == 15
    assert s.profile.min_attribute_coverage == 0.30
    assert s.profile.stale_after_days["sizes_kids"] == 120


def test_env_defaults_when_unset():
    s = load_settings(YAML, env={})
    assert s.env.llm_provider == "openai"
    assert s.env.llm_model == "gpt-4o-mini"
    assert s.env.embed_model == "BAAI/bge-small-en-v1.5"
    assert s.env.openai_api_key is None


def test_env_overrides():
    s = load_settings(YAML, env={"LLM_PROVIDER": "gemini", "LLM_MODEL": "gemini-2.0-flash"})
    assert s.env.llm_provider == "gemini"
    assert s.env.llm_model == "gemini-2.0-flash"


def test_empty_env_value_counts_as_unset():
    s = load_settings(YAML, env={"OPENAI_API_KEY": "", "QDRANT_URL": ""})
    assert s.env.openai_api_key is None and s.env.qdrant_url is None


def test_bad_provider_rejected():
    with pytest.raises(ValidationError):
        load_settings(YAML, env={"LLM_PROVIDER": "foo"})


def test_missing_section_rejected(tmp_path):
    p = tmp_path / "s.yaml"
    p.write_text("llm: {temperature: 0.2}\n")
    with pytest.raises(ValidationError):
        load_settings(p, env={})


def test_secret_fields_hidden_in_repr():
    s = load_settings(YAML, env={"OPENAI_API_KEY": "sk-test-123"})
    assert "sk-test-123" not in repr(s)
    assert s.env.openai_api_key.get_secret_value() == "sk-test-123"


def test_phase3_settings_load():
    from concierge.config import get_settings
    s = get_settings()
    assert s.orchestrator.distill_wait_s == 20 and s.orchestrator.max_workers == 3
    assert s.orchestrator.distill_in_background is True
    assert "poya" in s.cag.time_sensitive_keywords
    assert s.crag.catalog_relax_steps == ["budget", "category", "colours"]
    assert s.synthesiser.max_products == 3
    assert s.tavily.max_results == 3 and s.tavily.usage_path == "data/tavily_usage.json"
