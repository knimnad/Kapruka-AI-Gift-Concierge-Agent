"""CLIP image/text embedders and the BM25 sparse embedder (real local models; slow on first download)."""
from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from concierge.llm.client import SparseVec, clip_dim, embed_image, embed_sparse, embed_text_for_images

pytestmark = pytest.mark.slow


def test_clip_text_image_same_space(tmp_path):
    path = tmp_path / "red.jpg"
    Image.new("RGB", (224, 224), (220, 20, 20)).save(path, "JPEG")
    img = embed_image([path])
    txt = embed_text_for_images(["a red square", "a blue square"])
    assert img.shape == (1, clip_dim()) == (1, 512)
    assert np.allclose(np.linalg.norm(img, axis=1), 1.0, atol=1e-4)
    sims = txt @ img[0]
    assert sims[0] > sims[1]


def test_sparse_query_and_passage_shapes():
    passages = embed_sparse(["Hilton chocolate cake", "red roses bouquet"], kind="passage")
    query = embed_sparse(["chocolate cake"], kind="query")
    assert len(passages) == 2 and len(query) == 1
    for v in [*passages, *query]:
        assert isinstance(v, SparseVec)
        assert len(v.indices) == len(v.values) > 0
        assert all(isinstance(i, int) for i in v.indices)
    # the query shares at least one token with the matching passage
    assert set(query[0].indices) & set(passages[0].indices)
