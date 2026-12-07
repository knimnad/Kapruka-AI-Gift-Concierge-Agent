import numpy as np
import pytest

from concierge.llm import client
from concierge.llm.client import embed, embedding_dim, embedding_model_name
from concierge.llm.prompts import REGISTRY, Prompt, get_prompt_text, register


def _fake(calls):
    def fake_uncached(texts):
        calls.append(list(texts))
        return np.ones((len(texts), 384), np.float32) / np.sqrt(384)
    return fake_uncached


# ---- embed(): real FastEmbed model (downloads ~130 MB on first run) ----

def test_embed_shape_and_norm():
    v = embed(["dark chocolate", "red roses"])
    assert v.shape == (2, 384) and v.dtype == np.float32
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-3)
    assert embedding_model_name() == "BAAI/bge-small-en-v1.5" and embedding_dim() == 384


def test_embed_empty():
    assert embed([]).shape == (0, 384)


def test_similar_texts_score_higher():
    a, b, c = embed(["chocolate cake", "choco birthday cake", "car tyre"])
    assert a @ b > a @ c


def test_query_passage_retrieval_sanity():
    q = embed(["a birthday gift with chocolate for my wife"], kind="query")[0]
    facts = embed(["dark chocolate", "car tyres", "gardening tools"], kind="passage")
    assert int(np.argmax(facts @ q)) == 0


# ---- cache behaviour: fake model, no download ----

def test_embed_uses_cache(monkeypatch):
    calls: list = []
    monkeypatch.setattr(client, "_embed_uncached", _fake(calls))
    client.clear_embed_cache()
    embed(["same text"])
    embed(["same text", "other"])
    assert calls == [["same text"], ["other"]]  # only misses reach the model


def test_query_kind_adds_prefix_and_caches_separately(monkeypatch, settings):
    calls: list = []
    monkeypatch.setattr(client, "_embed_uncached", _fake(calls))
    client.clear_embed_cache()
    embed(["red roses"], kind="passage")
    embed(["red roses"], kind="query")
    assert calls == [["red roses"], [settings.embeddings.query_prefix + "red roses"]]


def test_embed_rejects_bad_kind():
    with pytest.raises(ValueError):
        embed(["x"], kind="document")


# ---- prompt registry ----

def test_registry_names_unique_and_versioned():
    assert all(p.version >= 1 for p in REGISTRY.values())
    assert all(name == p.name and name.startswith("kapruka-") for name, p in REGISTRY.items())
    assert "kapruka-smoke-system" in REGISTRY


def test_register_rejects_duplicate_name():
    with pytest.raises(ValueError):
        register(Prompt(name="kapruka-smoke-system", version=9, text="dup"))


def test_get_prompt_text_falls_back_locally():
    assert get_prompt_text("kapruka-smoke-system") == REGISTRY["kapruka-smoke-system"].text
