"""Qdrant indexer for kapruka_catalog, kapruka_faq and cag_cache (design §5.8), with :memory: Qdrant and fake
embedders (no model downloads)."""
from __future__ import annotations

import hashlib
import json
import uuid

import numpy as np
import pytest
from PIL import Image
from qdrant_client import QdrantClient, models

from concierge.config import PROJECT_ROOT, load_settings
from concierge.ingest.indexer import Embedders, build_index, manifest_is_current, point_id, product_card
from concierge.llm.client import SparseVec
from concierge.memory.vector_store import CAG, CATALOG, FAQ

SETTINGS_YAML = PROJECT_ROOT / "config" / "settings.yaml"


def _vec(text: str, dim: int) -> np.ndarray:
    h = hashlib.sha256(text.encode()).digest()
    v = np.frombuffer(h[: dim * 4], dtype=np.uint32).astype(np.float32) + 1.0
    return v / np.linalg.norm(v)


def fake_embedders() -> Embedders:
    return Embedders(
        text=lambda texts, kind: np.stack([_vec(t, 8) for t in texts]) if texts else np.zeros((0, 8), np.float32),
        image=lambda paths: np.stack([_vec(str(p), 4) for p in paths]) if paths else np.zeros((0, 4), np.float32),
        sparse=lambda texts, kind: [SparseVec(indices=sorted({hash(w) % 1000 for w in t.lower().split()}),
                                              values=[1.0] * len({hash(w) % 1000 for w in t.lower().split()}))
                                    for t in texts],
        text_dim=8, image_dim=4, text_model="fake-text", image_model="fake-clip", sparse_model="fake-bm25")


@pytest.fixture
def image_file(tmp_path, monkeypatch):
    path = tmp_path / "img.jpg"
    Image.new("RGB", (64, 64), (200, 10, 10)).save(path, "JPEG")
    return path


def product(pid: str, image_paths=(), **extra) -> dict:
    p = {"id": pid, "name": f"Product {pid}", "category_path": ["Cakes", "Kapruka Cakes"],
         "category_prefixes": ["Cakes", "Cakes > Kapruka Cakes"], "family": "cakes_bakery",
         "product_type": "cake", "brand": "Kapruka", "occasions": ["birthday"], "specs": {"Weight": "1.0 KG"},
         "description": "D" * 500, "image_paths": list(image_paths), "allergens": ["unknown"],
         "image_read": {"caption": "round chocolate cake with cherries"}, "price_lkr": 4500.0}
    p.update(extra)
    return p


FAQ_PAGES = [{"url": "https://www.kapruka.com/shop/faq", "title": "FAQ",
              "markdown": "# Delivery\n\nWe deliver island wide.\n\n# Payments\n\nCash on delivery."}]


def test_product_card_includes_caption_and_caps_description():
    card = product_card(product("a1"))
    assert "Product a1" in card and "Cakes > Kapruka Cakes" in card and "cake" in card
    assert "round chocolate cake with cherries" in card
    assert "Weight: 1.0 KG" in card and "birthday" in card
    assert "D" * 300 in card and "D" * 301 not in card


def test_points_have_text_sparse_and_image_only_with_file(image_file):
    c = QdrantClient(location=":memory:")
    build_index(c, [product("a1", [str(image_file)]), product("a2", ["data/images/missing_0.jpg"])], FAQ_PAGES,
                fake_embedders())
    pts = {p.payload["id"]: p for p in c.retrieve(CATALOG, [point_id("a1"), point_id("a2")], with_vectors=True)}
    assert set(pts["a1"].vector) == {"text", "image", "sparse"}
    assert set(pts["a2"].vector) == {"text", "sparse"}
    assert str(uuid.UUID(point_id("a1"))) == point_id("a1") == str(uuid.uuid5(uuid.NAMESPACE_URL, "a1"))


def test_payload_is_enriched_product_with_prefixes():
    c = QdrantClient(location=":memory:")
    p = product("a1")
    build_index(c, [p], FAQ_PAGES, fake_embedders())
    [got] = c.retrieve(CATALOG, [point_id("a1")])
    for key, value in p.items():
        assert got.payload[key] == value
    hits = c.scroll(CATALOG, scroll_filter=models.Filter(must=[models.FieldCondition(
        key="category_prefixes", match=models.MatchValue(value="Cakes > Kapruka Cakes"))]))[0]
    assert [h.payload["id"] for h in hits] == ["a1"]


def test_rebuild_is_idempotent_counts():
    c = QdrantClient(location=":memory:")
    products = [product(f"p{i}") for i in range(5)]
    m1 = build_index(c, products, FAQ_PAGES, fake_embedders(), batch=2)
    m2 = build_index(c, products, FAQ_PAGES, fake_embedders(), batch=2)
    assert m1["counts"] == m2["counts"] == {CATALOG: 5, FAQ: 2, CAG: 0}
    assert c.count(CATALOG).count == 5 and c.count(FAQ).count == 2


def test_cag_collection_kept_on_rebuild():
    c = QdrantClient(location=":memory:")
    build_index(c, [product("a1")], FAQ_PAGES, fake_embedders())
    c.upsert(CAG, [models.PointStruct(id=str(uuid.uuid4()), vector={"text": [0.1] * 8}, payload={"q": "returns?"})])
    m = build_index(c, [product("a1")], FAQ_PAGES, fake_embedders())
    assert c.count(CAG).count == 1 and m["counts"][CAG] == 1


def test_manifest_records_models_dims_counts_and_hash(image_file):
    c = QdrantClient(location=":memory:")
    m = build_index(c, [product("a1", [str(image_file)]), product("a2")], FAQ_PAGES, fake_embedders(),
                    source_sha256="abc123")
    assert m["text_model"] == "fake-text" and m["text_dim"] == 8
    assert m["image_model"] == "fake-clip" and m["image_dim"] == 4
    assert m["sparse_model"] == "fake-bm25"
    assert m["counts"][CATALOG] == 2 and m["images"] == 1
    assert m["catalog_sha256"] == "abc123"
    assert m["built_at"]


def test_manifest_is_current_detects_changed_file_and_model(tmp_path):
    path = tmp_path / "catalog_enriched.json"
    path.write_text(json.dumps([{"id": "a"}]), encoding="utf-8")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    s = load_settings(SETTINGS_YAML, env={})
    manifest = {"catalog_sha256": sha, "text_model": s.env.embed_model, "image_model": s.env.clip_image_model,
                "sparse_model": s.embeddings.sparse_model}
    assert manifest_is_current(manifest, path, s) is True
    assert manifest_is_current({**manifest, "text_model": "other/model"}, path, s) is False
    path.write_text(json.dumps([{"id": "b"}]), encoding="utf-8")
    assert manifest_is_current(manifest, path, s) is False
    assert manifest_is_current(manifest, tmp_path / "missing.json", s) is False


def test_manifest_is_not_current_when_the_qdrant_folder_is_empty(tmp_path):
    # final review I1: a fresh clone has the committed manifest but no qdrant_data/
    path = tmp_path / "catalog_enriched.json"
    path.write_text(json.dumps([{"id": "a"}]), encoding="utf-8")
    s = load_settings(SETTINGS_YAML, env={})
    manifest = {"catalog_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "text_model": s.env.embed_model,
                "image_model": s.env.clip_image_model, "sparse_model": s.embeddings.sparse_model,
                "counts": {CATALOG: 1, FAQ: 1, CAG: 0}}
    empty = QdrantClient(location=":memory:")
    assert manifest_is_current(manifest, path, s, client=empty) is False
    built = build_index(empty, [{"id": "a", "name": "gift a", "family": "toys_kids", "category_path": ["Toys"],
                                 "image_paths": []}],
                        [{"url": "https://www.kapruka.com/shop/faq", "title": "FAQ", "markdown": "# A\n\nText."}],
                        fake_embedders())
    assert manifest_is_current({**manifest, "counts": built["counts"]}, path, s, client=empty) is True
    assert manifest_is_current({**manifest, "counts": {**built["counts"], CATALOG: 5}}, path, s, client=empty) is False
    empty.close()
