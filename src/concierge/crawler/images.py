"""Product images: download, shrink to JPEG (max side `image_max_px`), skip icons/placeholders,
and save each distinct picture once (de-duplicated by file hash).

The images belong to Kapruka: they are kept locally only (for the vision reader and CLIP); the
UI shows the original `image_url`.
"""
from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import Any, Iterable, Protocol

from loguru import logger
from PIL import Image

from concierge.config import PROJECT_ROOT
from concierge.crawler.fetch import FetchError
from concierge.crawler.scope import CrawlScope
from concierge.crawler.store import DATA_DIR, JsonlCheckpoint

IMAGES_DIR = DATA_DIR / "images"
JPEG_QUALITY = 88


class BytesFetcher(Protocol):
    async def fetch_bytes(self, url: str) -> bytes: ...


def process_image(data: bytes, max_px: int, min_px: int) -> tuple[bytes, str] | None:
    """Image bytes → (JPEG bytes, sha256 of the JPEG). None if not an image or smaller than
    `min_px` on either side (icons, placeholders). Transparent parts become white."""
    try:
        with Image.open(io.BytesIO(data)) as img:
            img.load()
            if min(img.size) < min_px:
                return None
            if img.mode in ("P", "PA", "LA"):  # palette / grey with transparency
                img = img.convert("RGBA")
            if img.mode == "RGBA":
                background = Image.new("RGB", img.size, (255, 255, 255))
                background.paste(img, mask=img.getchannel("A"))
                img = background
            else:
                img = img.convert("RGB")
            img.thumbnail((max_px, max_px), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            img.save(buf, "JPEG", quality=JPEG_QUALITY, optimize=True)
    except Exception:  # noqa: BLE001 - any undecodable or broken file is simply not an image
        return None
    jpeg = buf.getvalue()
    return jpeg, hashlib.sha256(jpeg).hexdigest()


def _display_path(path: Path) -> str:
    """Store paths relative to the project (data/images/x.jpg) so the catalog is portable."""
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


async def download_images(
    fetcher: BytesFetcher,
    catalog_records: Iterable[dict[str, Any]],
    scope: CrawlScope,
    ckpt: JsonlCheckpoint,
    images_dir: Path = IMAGES_DIR,
) -> None:
    """One checkpoint record per product: {id, image_paths, image_hashes, image_status}.
    Status: ok (≥1 image kept), missing (no usable picture on the page), failed (downloads failed;
    tried again on the next run)."""
    latest: dict[str, dict[str, Any]] = {r["id"]: r for r in ckpt.records()}
    done = {pid for pid, r in latest.items() if r.get("image_status") != "failed"}
    by_hash: dict[str, str] = {}
    for r in latest.values():
        for h, p in zip(r.get("image_hashes") or [], r.get("image_paths") or []):
            by_hash.setdefault(h, p)

    todo = [p for p in catalog_records if p.get("id") and p["id"] not in done]
    logger.info("images: {} products to do, {} already done", len(todo), len(done))
    counts = {"ok": 0, "missing": 0, "failed": 0}
    for i, product in enumerate(todo, 1):
        pid = product["id"]
        paths: list[str] = []
        hashes: list[str] = []
        fetch_errors = 0
        for url in list(dict.fromkeys(product.get("image_urls") or [])):
            if len(paths) >= scope.images_per_product:
                break
            try:
                data = await fetcher.fetch_bytes(url)
            except FetchError as err:
                fetch_errors += 1
                logger.debug("image {} failed: {}", url, err)
                continue
            out = process_image(data, scope.image_max_px, scope.image_min_px)
            if out is None:
                continue
            jpeg, sha = out
            if sha in hashes:
                continue
            if sha not in by_hash:
                images_dir.mkdir(parents=True, exist_ok=True)
                path = images_dir / f"{pid}_{len(paths)}.jpg"
                path.write_bytes(jpeg)
                by_hash[sha] = _display_path(path)
            paths.append(by_hash[sha])
            hashes.append(sha)
        status = "ok" if paths else ("failed" if fetch_errors else "missing")
        counts[status] += 1
        ckpt.append({"id": pid, "image_paths": paths, "image_hashes": hashes, "image_status": status}, key=pid)
        if i % 50 == 0 or i == len(todo):
            logger.info("images {}/{} (ok {ok}, missing {missing}, failed {failed})", i, len(todo), **counts)
