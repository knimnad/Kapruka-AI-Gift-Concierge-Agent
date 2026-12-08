"""Qdrant factory (design §5.8) and a spike: local mode supports RRF over dense + sparse(IDF) prefetches."""
from __future__ import annotations

from loguru import logger

from concierge.config import PROJECT_ROOT, load_settings
from concierge.memory import vector_store as vs

SETTINGS_YAML = PROJECT_ROOT / "config" / "settings.yaml"


class FakeClient:
    instances: list[dict] = []

    def __init__(self, **kwargs):
        FakeClient.instances.append(kwargs)
        self.closed = False

    def close(self):
        self.closed = True


def test_get_qdrant_local_and_url(monkeypatch):
    monkeypatch.setattr(vs, "QdrantClient", FakeClient)
    FakeClient.instances.clear()
    vs.close_qdrant()

    local = load_settings(SETTINGS_YAML, env={"QDRANT_MODE": "local", "QDRANT_PATH": "./qdrant_data"})
    vs.get_qdrant(local)
    assert FakeClient.instances[-1] == {"path": str(PROJECT_ROOT / "qdrant_data")}
    vs.close_qdrant()

    logs: list[str] = []
    sink = logger.add(lambda m: logs.append(str(m)), level="DEBUG")
    try:
        remote = load_settings(SETTINGS_YAML, env={"QDRANT_MODE": "url", "QDRANT_URL": "https://q.example:6333",
                                                   "QDRANT_API_KEY": "secret-qdrant-key"})
        vs.get_qdrant(remote)
    finally:
        logger.remove(sink)
    assert FakeClient.instances[-1] == {"url": "https://q.example:6333", "api_key": "secret-qdrant-key"}
    assert isinstance(FakeClient.instances[-1]["api_key"], str)
    assert not any("secret-qdrant-key" in line for line in logs)
    vs.close_qdrant()


def test_close_qdrant_resets_singleton(monkeypatch):
    monkeypatch.setattr(vs, "QdrantClient", FakeClient)
    vs.close_qdrant()
    s = load_settings(SETTINGS_YAML, env={})
    a = vs.get_qdrant(s)
    assert vs.get_qdrant(s) is a
    vs.close_qdrant()
    assert a.closed is True
    assert vs.get_qdrant(s) is not a
    vs.close_qdrant()


def test_memory_qdrant_supports_rrf_prefetch_with_sparse_idf():
    from qdrant_client import QdrantClient, models

    c = QdrantClient(location=":memory:")
    c.create_collection(
        "spike",
        vectors_config={"text": models.VectorParams(size=3, distance=models.Distance.COSINE)},
        sparse_vectors_config={"sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)},
    )
    pts = [
        models.PointStruct(id=1, vector={"text": [1, 0, 0], "sparse": models.SparseVector(indices=[1, 2], values=[1, 1])}),
        models.PointStruct(id=2, vector={"text": [0, 1, 0], "sparse": models.SparseVector(indices=[3], values=[1])}),
        models.PointStruct(id=3, vector={"text": [0.9, 0.1, 0], "sparse": models.SparseVector(indices=[4], values=[1])}),
    ]
    c.upsert("spike", pts)
    res = c.query_points(
        "spike",
        prefetch=[models.Prefetch(query=[1, 0, 0], using="text", limit=3),
                  models.Prefetch(query=models.SparseVector(indices=[1], values=[1]), using="sparse", limit=3)],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=3,
    )
    assert res.points[0].id == 1
    c.close()
