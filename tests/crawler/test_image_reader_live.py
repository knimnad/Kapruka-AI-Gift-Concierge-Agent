"""Live check of the local vision model (run with: pytest -m live tests/crawler/test_image_reader_live.py).
Needs Ollama running with the model in VISION_MODEL pulled. Uses a drawn picture, not a Kapruka photo."""
import io

import pytest
from PIL import Image, ImageDraw

from concierge.config import get_settings
from concierge.crawler.image_reader import ImageRead, VisionReader, VisionUnavailable

pytestmark = pytest.mark.live


def drawn_gift() -> bytes:
    img = Image.new("RGB", (512, 512), (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.rectangle((96, 200, 416, 460), fill=(220, 30, 60))        # a red box
    d.rectangle((236, 200, 276, 460), fill=(250, 210, 40))      # yellow ribbon
    d.rectangle((96, 310, 416, 350), fill=(250, 210, 40))
    d.text((180, 120), "HAPPY BIRTHDAY", fill=(0, 0, 0))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=90)
    return buf.getvalue()


def test_live_vision_reads_a_picture():
    reader = VisionReader(get_settings())
    try:
        reader.check()
    except VisionUnavailable as err:
        pytest.skip(str(err))
    out = reader.read(drawn_gift())
    assert isinstance(out, ImageRead) and out.caption
    assert 0.0 <= out.confidence <= 1.0
