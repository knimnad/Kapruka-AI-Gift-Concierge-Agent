from __future__ import annotations

import asyncio
import io

from PIL import Image

from concierge.crawler.images import download_images, process_image
from concierge.crawler.store import JsonlCheckpoint

from .fakes import FakeTransport, fake_fetcher

CDN = "https://static2.kapruka.com/product-image"


def png(w: int, h: int, colour=(200, 30, 30, 128), mode: str = "RGBA") -> bytes:
    buf = io.BytesIO()
    Image.new(mode, (w, h), colour).save(buf, "PNG")
    return buf.getvalue()


def test_process_image_resizes_to_jpeg():
    out = process_image(png(1000, 800), max_px=512, min_px=100)
    assert out is not None
    jpeg, sha = out
    img = Image.open(io.BytesIO(jpeg))
    assert img.format == "JPEG" and img.mode == "RGB"
    assert img.size == (512, 410)  # aspect kept
    assert len(sha) == 64
    # transparency becomes a white background, not black
    r, g, b = img.getpixel((10, 10))
    assert r > 200 and g > 100 and b > 100


def test_process_image_small_kept_as_is():
    jpeg, _ = process_image(png(300, 200, (0, 0, 255), "RGB"), max_px=512, min_px=100)
    assert Image.open(io.BytesIO(jpeg)).size == (300, 200)


def test_process_image_rejects_icons_and_garbage():
    assert process_image(png(80, 80), max_px=512, min_px=100) is None
    assert process_image(png(800, 60), max_px=512, min_px=100) is None
    assert process_image(b"not an image at all", max_px=512, min_px=100) is None
    assert process_image(b"", max_px=512, min_px=100) is None


def prod(pid: str, urls: list[str]) -> dict:
    return {"id": pid, "image_urls": urls}


def run(fetcher, products, scope, ckpt, images_dir):
    asyncio.run(download_images(fetcher, products, scope, ckpt, images_dir=images_dir))


def test_same_picture_saved_once(tmp_path, scope):
    same = png(600, 600, (10, 120, 10, 255))
    pages = {f"{CDN}/a.jpg": same, f"{CDN}/b.jpg": same, f"{CDN}/c.jpg": png(600, 600, (1, 2, 200, 255))}
    ck = JsonlCheckpoint(tmp_path / "images.jsonl")
    d = tmp_path / "images"
    run(fake_fetcher(pages, scope), [prod("p1", [f"{CDN}/a.jpg", f"{CDN}/c.jpg"]), prod("p2", [f"{CDN}/b.jpg"])],
        scope, ck, d)
    recs = {r["id"]: r for r in ck.records()}
    assert recs["p1"]["image_status"] == "ok" and len(recs["p1"]["image_paths"]) == 2
    assert recs["p2"]["image_paths"] == [recs["p1"]["image_paths"][0]]   # reused, no new file
    assert recs["p2"]["image_hashes"] == [recs["p1"]["image_hashes"][0]]
    assert sorted(p.name for p in d.iterdir()) == ["p1_0.jpg", "p1_1.jpg"]


def test_images_per_product_limit_and_skips_placeholders(tmp_path, scope):
    s = scope.model_copy(update={"images_per_product": 2})
    urls = [f"{CDN}/{i}.jpg" for i in range(5)]
    pages = {urls[0]: png(50, 50), urls[1]: png(400, 400, (1, 1, 1, 255)), urls[2]: png(400, 400, (9, 9, 9, 255)),
             urls[3]: png(400, 400, (99, 9, 9, 255)), urls[4]: png(400, 400, (9, 99, 9, 255))}
    ck = JsonlCheckpoint(tmp_path / "images.jsonl")
    f = fake_fetcher(pages, s)
    run(f, [prod("p1", urls)], s, ck, tmp_path / "images")
    rec = next(ck.records())
    assert rec["image_status"] == "ok" and len(rec["image_paths"]) == 2
    assert f.transport.calls == urls[:3]  # stops once it has enough


def test_missing_and_failed_status(tmp_path, scope):
    pages = {f"{CDN}/x.jpg": 404, f"{CDN}/y.jpg": 404, f"{CDN}/icon.png": png(40, 40)}
    ck = JsonlCheckpoint(tmp_path / "images.jsonl")
    products = [prod("none", []), prod("gone", [f"{CDN}/x.jpg", f"{CDN}/y.jpg"]), prod("icon", [f"{CDN}/icon.png"])]
    run(fake_fetcher(pages, scope), products, scope, ck, tmp_path / "images")
    recs = {r["id"]: r for r in ck.records()}
    assert recs["none"] == {"id": "none", "image_paths": [], "image_hashes": [], "image_status": "missing"}
    assert recs["gone"]["image_status"] == "failed" and recs["gone"]["image_paths"] == []
    assert recs["icon"]["image_status"] == "missing"  # only a placeholder/icon: nothing to keep


def test_resume_skips_done_ids_and_retries_failed(tmp_path, scope):
    pages = {f"{CDN}/a.jpg": png(300, 300), f"{CDN}/b.jpg": 503}
    ck = JsonlCheckpoint(tmp_path / "images.jsonl")
    products = [prod("p1", [f"{CDN}/a.jpg"]), prod("p2", [f"{CDN}/b.jpg"])]
    s = scope.model_copy(update={"max_retries": 0})
    run(fake_fetcher(pages, s), products, s, ck, tmp_path / "images")

    again = FakeTransport({f"{CDN}/a.jpg": png(300, 300), f"{CDN}/b.jpg": png(300, 300, (5, 5, 5, 255))})
    f = fake_fetcher({}, s)
    f.transport = again
    run(f, products, s, ck, tmp_path / "images")
    assert again.calls == [f"{CDN}/b.jpg"]
    latest = {r["id"]: r for r in ck.records()}
    assert latest["p2"]["image_status"] == "ok"
