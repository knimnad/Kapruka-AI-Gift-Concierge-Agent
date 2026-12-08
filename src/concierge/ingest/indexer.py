"""Build the Qdrant collections (CLAUDE.md 2b, design §5.8).

- `kapruka_catalog`: one point per enriched product, named vectors `text` (dense, text model), `image` (CLIP,
  only when the image file exists) and `sparse` (BM25 with Qdrant's IDF modifier). Payload = the enriched product.
- `kapruka_faq`: heading-aware FAQ chunks, `text` vector, payload `url`, `title`, `section`, `text`.
- `cag_cache`: created empty if missing, never wiped (it holds live cached answers; used in Phase 3).
- `data/index_manifest.json`: model names, sizes, point counts, the catalog file hash and the build time.

Vectors are always made here (never by Qdrant's built-in embedding), so every part uses the same models.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import uuid
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
from loguru import logger
from qdrant_client import QdrantClient, models

from concierge.config import PROJECT_ROOT, Settings, get_settings
from concierge.ingest.faq_chunks import chunk_faq
from concierge.llm.client import (
    SparseVec,
    clip_dim,
    embed,
    embed_image,
    embed_sparse,
    embed_text_for_images,
    embedding_dim,
)
from concierge.memory.vector_store import CAG, CATALOG, FAQ, MANIFEST_PATH, close_qdrant, get_qdrant

ENRICHED_PATH = PROJECT_ROOT / "data" / "catalog_enriched.json"
FAQ_PATH = PROJECT_ROOT / "data" / "faq_pages.json"

# CLAUDE.md 2b payload indexes; everything not listed as float/bool is a keyword index
KEYWORD_FIELDS = ["id", "family", "product_type", "category", "subcategory", "sub_subcategory", "category_prefixes",
                  "listing_memberships", "vendor", "occasions", "price_band", "availability", "allergens",
                  "may_contain_allergens", "dietary", "ingredient_flags", "toxic_to_pets", "colours", "flower_types",
                  "sizes", "recipient_fit.gender", "recipient_fit.age_group", "brand"]
FLOAT_FIELDS = ["price_lkr"]
BOOL_FIELDS = ["fragrant", "age_restricted", "is_perishable", "same_day_available", "ingredients_verified",
               "contains_food"]
PROGRESS_EVERY = 500


@dataclass(frozen=True)
class Embedders:
    text: Callable[[list[str], str], np.ndarray]
    image: Callable[[list[Path]], np.ndarray]
    sparse: Callable[[list[str], str], list[SparseVec]]
    text_dim: int
    image_dim: int
    text_model: str
    image_model: str
    sparse_model: str
    image_text: Callable[[list[str]], np.ndarray] | None = None  # CLIP text encoder (search side)


def default_embedders(settings: Settings | None = None) -> Embedders:
    s = settings or get_settings()
    return Embedders(text=embed, image=embed_image, sparse=embed_sparse, image_text=embed_text_for_images,
                     text_dim=embedding_dim(),
                     image_dim=clip_dim(), text_model=s.env.embed_model, image_model=s.env.clip_image_model,
                     sparse_model=s.embeddings.sparse_model)


def point_id(product_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, product_id))


def product_card(p: dict) -> str:
    """The text that is embedded for a product (kept short so it fits the text model's 512-token window)."""
    lines = [p.get("name") or ""]
    if p.get("category_path"):
        lines.append("Category: " + " > ".join(p["category_path"]))
    if p.get("product_type"):
        lines.append("Type: " + str(p["product_type"]).replace("_", " "))
    if p.get("brand"):
        lines.append("Brand: " + str(p["brand"]))
    specs = [f"{k}: {v}" for k, v in (p.get("specs") or {}).items() if v and len(str(v)) <= 120][:8]
    if specs:
        lines.append("; ".join(specs))
    if p.get("occasions"):
        lines.append("Occasions: " + ", ".join(p["occasions"]))
    desc = " ".join((p.get("description") or "").split())[:300]
    if desc:
        lines.append(desc)
    caption = (p.get("image_read") or {}).get("caption")
    if caption:
        lines.append("Image: " + caption)
    return "\n".join(line for line in lines if line)


def _image_path(p: dict) -> Path | None:
    for raw in p.get("image_paths") or []:
        path = Path(raw)
        path = path if path.is_absolute() else PROJECT_ROOT / path
        if path.is_file():
            return path
    return None


def _recreate(client: QdrantClient, name: str, vectors: dict, sparse: dict | None = None) -> None:
    if client.collection_exists(name):
        client.delete_collection(name)
    client.create_collection(name, vectors_config=vectors, sparse_vectors_config=sparse)


def _payload_indexes(client: QdrantClient) -> None:
    schema = {**{f: models.PayloadSchemaType.KEYWORD for f in KEYWORD_FIELDS},
              **{f: models.PayloadSchemaType.FLOAT for f in FLOAT_FIELDS},
              **{f: models.PayloadSchemaType.BOOL for f in BOOL_FIELDS}}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for field, kind in schema.items():
            client.create_payload_index(CATALOG, field_name=field, field_schema=kind)
    if caught:
        logger.warning("Qdrant payload indexes: {} (shown once for {} fields; local mode filters without them)",
                       caught[0].message, len(schema))


def _sparse(v: SparseVec) -> models.SparseVector:
    return models.SparseVector(indices=v.indices, values=v.values)


def _index_catalog(client: QdrantClient, enriched: list[dict], emb: Embedders, batch: int) -> int:
    images = 0
    for start in range(0, len(enriched), batch):
        part = enriched[start:start + batch]
        cards = [product_card(p) for p in part]
        text_vecs = emb.text(cards, "passage")
        sparse_vecs = emb.sparse(cards, "passage")
        paths = [_image_path(p) for p in part]
        with_image = [i for i, path in enumerate(paths) if path is not None]
        image_vecs = emb.image([paths[i] for i in with_image]) if with_image else np.zeros((0, emb.image_dim))
        image_by_row = dict(zip(with_image, image_vecs))
        points = []
        for i, p in enumerate(part):
            vector: dict = {"text": text_vecs[i].tolist(), "sparse": _sparse(sparse_vecs[i])}
            if i in image_by_row:
                vector["image"] = image_by_row[i].tolist()
                images += 1
            points.append(models.PointStruct(id=point_id(p["id"]), vector=vector, payload=p))
        client.upsert(CATALOG, points)
        done = start + len(part)
        if done // PROGRESS_EVERY != start // PROGRESS_EVERY or done == len(enriched):
            logger.info("catalog: {}/{} points ({} with image)", done, len(enriched), images)
    return images


def _index_faq(client: QdrantClient, faq_pages: list[dict], emb: Embedders, batch: int) -> int:
    chunks = chunk_faq(faq_pages)
    for start in range(0, len(chunks), batch):
        part = chunks[start:start + batch]
        vecs = emb.text([f"{c.title} > {c.section}\n{c.text}" for c in part], "passage")
        client.upsert(FAQ, [models.PointStruct(id=c.id, vector={"text": v.tolist()}, payload=c.model_dump())
                            for c, v in zip(part, vecs)])
    logger.info("faq: {} chunks from {} pages", len(chunks), len(faq_pages))
    return len(chunks)


def build_index(client: QdrantClient, enriched: list[dict], faq_pages: list[dict], emb: Embedders, *,
                batch: int = 64, source_sha256: str | None = None) -> dict:
    """(Re)build the catalog and FAQ collections, keep CAG, and return the manifest."""
    text_cfg = models.VectorParams(size=emb.text_dim, distance=models.Distance.COSINE)
    _recreate(client, CATALOG,
              {"text": text_cfg, "image": models.VectorParams(size=emb.image_dim, distance=models.Distance.COSINE)},
              {"sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)})
    _payload_indexes(client)
    images = _index_catalog(client, enriched, emb, batch)

    _recreate(client, FAQ, {"text": text_cfg})
    _index_faq(client, faq_pages, emb, batch)

    if not client.collection_exists(CAG):
        client.create_collection(CAG, vectors_config={"text": text_cfg})
    else:
        info = client.get_collection(CAG)
        size = info.config.params.vectors["text"].size  # type: ignore[index]
        if size != emb.text_dim:  # a new text model makes old cached answers unusable
            logger.warning("cag_cache vector size {} != {}: recreating it empty", size, emb.text_dim)
            _recreate(client, CAG, {"text": text_cfg})

    return {
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "text_model": emb.text_model, "text_dim": emb.text_dim,
        "image_model": emb.image_model, "image_dim": emb.image_dim,
        "sparse_model": emb.sparse_model,
        "counts": {name: client.count(name).count for name in (CATALOG, FAQ, CAG)},
        "images": images,
        "catalog_sha256": source_sha256,
    }


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest_is_current(manifest: dict, enriched_path: Path, settings: Settings,
                        client: QdrantClient | None = None) -> bool:
    """True when the index was built from this exact file with the models set now, and (given a client) the
    collections really hold the counted points: a fresh clone has the manifest but an empty `qdrant_data/`."""
    if not enriched_path.exists():
        return False
    same = (manifest.get("catalog_sha256") == _sha256(enriched_path)
            and manifest.get("text_model") == settings.env.embed_model
            and manifest.get("image_model") == settings.env.clip_image_model
            and manifest.get("sparse_model") == settings.embeddings.sparse_model)
    if not same or client is None:
        return same
    counts = manifest.get("counts") or {}
    for name in (CATALOG, FAQ):
        if not client.collection_exists(name) or client.count(name).count != counts.get(name):
            return False
    return True


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build the Qdrant collections from catalog_enriched.json")
    ap.add_argument("--force", action="store_true", help="rebuild even when the manifest is current")
    args = ap.parse_args(argv)
    settings = get_settings()
    if not ENRICHED_PATH.exists():
        logger.error("missing {}; run `python -m concierge.ingest.enrich` first", ENRICHED_PATH)
        return 1
    if MANIFEST_PATH.exists() and not args.force:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        if manifest_is_current(manifest, ENRICHED_PATH, settings, client=get_qdrant(settings)):
            close_qdrant()
            logger.info("index is current ({} products); use --force to rebuild", manifest["counts"][CATALOG])
            return 0
    enriched = json.loads(ENRICHED_PATH.read_text(encoding="utf-8"))
    faq_pages = json.loads(FAQ_PATH.read_text(encoding="utf-8")) if FAQ_PATH.exists() else []
    try:
        manifest = build_index(get_qdrant(settings), enriched, faq_pages, default_embedders(settings),
                               source_sha256=_sha256(ENRICHED_PATH))
    finally:
        close_qdrant()
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = MANIFEST_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    tmp.replace(MANIFEST_PATH)
    logger.info("index built: {} -> {}", manifest["counts"], MANIFEST_PATH)
    return 0


if __name__ == "__main__":
    sys.exit(main())
