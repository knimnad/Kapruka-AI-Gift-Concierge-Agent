from __future__ import annotations

import json

import httpx
import openai
import pytest

from concierge.config import get_settings
from concierge.crawler.image_reader import (
    EmptyAnswer,
    ImageRead,
    ImageReadCache,
    VisionReader,
    VisionUnavailable,
    read_images,
)
from concierge.llm import prompts

from ..fakes import FakeSDK

GOOD = json.dumps({
    "caption": "round chocolate cake with nuts on top",
    "visible_items": ["cake", "chopped nuts"],
    "colours": ["brown"],
    "possible_allergens": ["nuts"],
    "text_on_product": "Happy Birthday",
    "style": ["elegant"],
    "confidence": 0.8,
})


def tags_ok(models=("qwen2.5vl:3b",)):
    def get(url: str, timeout: float) -> httpx.Response:
        return httpx.Response(200, json={"models": [{"name": m} for m in models]}, request=httpx.Request("GET", url))
    return get


def reader(script, http_get=None) -> tuple[VisionReader, FakeSDK]:
    sdk = FakeSDK(script)
    return VisionReader(get_settings(), sdk_client=sdk, http_get=http_get or tags_ok()), sdk


def test_prompt_registered():
    p = prompts.REGISTRY["kapruka-image-read"]
    assert p.version == 1 and p.text.startswith("You look at one product photo from Kapruka")
    assert "Do not guess hidden ingredients" in p.text


def test_valid_json_gives_image_read():
    r, sdk = reader([f"```json\n{GOOD}\n```"])
    out = r.read(b"\xff\xd8jpeg")
    assert isinstance(out, ImageRead)
    assert out.possible_allergens == ["nuts"] and out.text_on_product == "Happy Birthday"
    content = sdk.last_messages[-1]["content"]
    assert content[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert sdk.last_kwargs["model"] == "qwen2.5vl:3b"
    assert sdk.last_kwargs["max_tokens"] == 400  # live: one image looped until the 120 s timeout


def test_invalid_then_valid_retries_once():
    r, sdk = reader(["this is not json", GOOD])
    assert r.read(b"x").caption.startswith("round chocolate")
    assert sdk.calls == 2
    assert "not valid" in sdk.last_messages[-1]["content"]


def test_invalid_twice_returns_none():
    r, sdk = reader(["nope", '{"visible_items": "oops"}'])
    assert r.read(b"x") is None and sdk.calls == 2


def test_lenient_fields_and_confidence_clamped():
    out = ImageRead.model_validate({"caption": " a bear ", "visible_items": None, "colours": "pink",
                                    "text_on_product": "", "confidence": 1.7, "extra": 1})
    assert out.caption == "a bear" and out.visible_items == [] and out.colours == ["pink"]
    assert out.text_on_product is None and out.confidence == 1.0
    assert ImageRead.model_validate({"caption": "x", "confidence": -3}).confidence == 0.0
    assert ImageRead.model_validate({"caption": "x", "text_on_product": "null"}).text_on_product is None


def test_check_messages():
    def down(url, timeout):
        raise httpx.ConnectError("refused")
    with pytest.raises(VisionUnavailable, match="Ollama is not running at http://localhost:11434"):
        reader([], http_get=down)[0].check()
    with pytest.raises(VisionUnavailable, match="ollama pull qwen2.5vl:3b"):
        reader([], http_get=tags_ok(("moondream:latest",)))[0].check()
    reader([], http_get=tags_ok(("qwen2.5vl:3b",)))[0].check()  # no error


# ---------- cache + read_images ----------

def img_records(tmp_path, n: int, same: bool = False) -> list[dict]:
    recs = []
    for i in range(n):
        p = tmp_path / f"p{i}_0.jpg"
        p.write_bytes(b"jpeg-bytes-%d" % (0 if same else i))
        h = "h0" if same else f"h{i}"
        recs.append({"id": f"p{i}", "image_paths": [str(p), str(tmp_path / "extra.jpg")],
                     "image_hashes": [h, "hx"], "image_status": "ok"})
    recs.append({"id": "none", "image_paths": [], "image_hashes": [], "image_status": "missing"})
    return recs


def test_same_hash_read_once_and_cache_persists(tmp_path, scope):
    cache = ImageReadCache(tmp_path / "reads.json")
    r, sdk = reader([GOOD])
    stats = read_images(r, img_records(tmp_path, 3, same=True), cache, scope)
    assert sdk.calls == 1 and stats.read == 1 and stats.cached == 0
    entry = ImageReadCache(tmp_path / "reads.json").get("h0")
    assert entry["status"] == "ok" and entry["read"]["caption"].startswith("round")
    assert entry["model"] == "qwen2.5vl:3b"

    r2, sdk2 = reader([])
    stats2 = read_images(r2, img_records(tmp_path, 3, same=True), ImageReadCache(tmp_path / "reads.json"), scope)
    assert sdk2.calls == 0 and stats2.cached == 1


def test_invalid_read_cached_as_invalid(tmp_path, scope):
    cache = ImageReadCache(tmp_path / "reads.json")
    r, _ = reader(["bad", "bad again"])
    stats = read_images(r, img_records(tmp_path, 1), cache, scope)
    assert stats.invalid == 1 and cache.get("h0") == {**cache.get("h0"), "read": None, "status": "invalid"}


def test_extra_images_only_when_enabled(tmp_path, scope):
    s = scope.model_copy(update={"vision": scope.vision.model_copy(update={"read_extra_images": True})})
    (tmp_path / "extra.jpg").write_bytes(b"extra")
    r, sdk = reader([GOOD, GOOD])
    read_images(r, img_records(tmp_path, 1), ImageReadCache(tmp_path / "reads.json"), s)
    assert sdk.calls == 2


def test_vision_unavailable_marks_pending(tmp_path, scope, caplog):
    def down(url, timeout):
        raise httpx.ConnectError("refused")
    r, sdk = reader([], http_get=down)
    stats = read_images(r, img_records(tmp_path, 4), ImageReadCache(tmp_path / "reads.json"), scope)
    assert stats.pending == 4 and stats.read == 0 and sdk.calls == 0


def test_read_errors_stop_after_three_in_a_row(tmp_path, scope):
    r, sdk = reader([TimeoutError("slow")] * 3)
    stats = read_images(r, img_records(tmp_path, 6), ImageReadCache(tmp_path / "reads.json"), scope)
    assert sdk.calls == 3 and stats.pending == 6 and stats.read == 0


def test_vision_disabled(tmp_path, scope):
    s = scope.model_copy(update={"vision": scope.vision.model_copy(update={"enabled": False})})
    r, sdk = reader([])
    stats = read_images(r, img_records(tmp_path, 2), ImageReadCache(tmp_path / "reads.json"), s)
    assert stats.pending == 2 and sdk.calls == 0


def server_error() -> openai.InternalServerError:
    req = httpx.Request("POST", "http://localhost:11434/v1/chat/completions")
    resp = httpx.Response(500, request=req, json={"error": "prediction aborted, token repeat limit reached"})
    return openai.InternalServerError("Error code: 500", response=resp, body=None)


class Posts(list):
    def __call__(self, url: str, payload: dict, timeout: float) -> httpx.Response:
        self.append((url, payload))
        return httpx.Response(200, json={"done_reason": "unload"}, request=httpx.Request("POST", url))


def test_ollama_reads_without_json_mode():
    # live 2026-12-08: Ollama's JSON grammar broke ("Unexpected empty grammar stack") and left the model
    # runner broken for every later request; plain answers hold the same JSON
    r, sdk = reader([GOOD])
    assert r.read(b"x") is not None and "response_format" not in sdk.last_kwargs


def test_empty_answer_in_json_mode_switches_it_off():
    r, sdk = reader(["", GOOD, GOOD])
    r.json_mode = True  # e.g. Gemini
    assert r.read(b"x").caption.startswith("round chocolate")
    assert sdk.calls == 2 and "response_format" not in sdk.last_kwargs
    r.read(b"y")  # JSON mode stays off for the rest of the run
    assert sdk.calls == 3 and "response_format" not in sdk.last_kwargs


def test_broken_server_is_reloaded_once_then_retried():
    posts = Posts()
    r, sdk = reader([server_error(), GOOD])
    r._http_post = posts
    assert r.read(b"x").caption.startswith("round chocolate") and sdk.calls == 2
    assert posts == [("http://localhost:11434/api/generate", {"model": "qwen2.5vl:3b", "keep_alive": 0})]

    posts2 = Posts()
    r2, _ = reader(["", ""])
    r2._http_post = posts2
    with pytest.raises(EmptyAnswer):
        r2.read(b"x")
    assert len(posts2) == 1  # one reload per image, then the error goes to the caller


def test_failing_reads_are_pending_not_cached(tmp_path, scope):
    cache = ImageReadCache(tmp_path / "reads.json")
    r, sdk = reader([""] * 10)
    r._http_post = Posts()
    stats = read_images(r, img_records(tmp_path, 5), cache, scope)
    assert stats.pending == 5 and stats.invalid == 0 and cache.all() == {}  # tried again next run


# ---------- retry of invalid reads ----------

RETRY = {"temperature": 0.5, "frequency_penalty": 1.5, "presence_penalty": 1.0, "max_tokens": 500}


def test_sampling_options_go_to_the_model():
    sdk = FakeSDK([GOOD])
    r = VisionReader(get_settings(), sdk_client=sdk, http_get=tags_ok(), sampling=RETRY)
    r.read(b"x")
    assert sdk.last_kwargs["temperature"] == 0.5 and sdk.last_kwargs["max_tokens"] == 500
    assert sdk.last_kwargs["frequency_penalty"] == 1.5 and sdk.last_kwargs["presence_penalty"] == 1.0


def test_retry_invalid_reads_again_until_valid(tmp_path, scope):
    cache = ImageReadCache(tmp_path / "reads.json")
    read_images(reader(["bad", "bad again"])[0], img_records(tmp_path, 1), cache, scope)
    assert cache.get("h0")["status"] == "invalid"
    # a normal run never retries a cached invalid read
    r0, sdk0 = reader([])
    assert read_images(r0, img_records(tmp_path, 1), cache, scope).cached == 1 and sdk0.calls == 0
    # the retry run tries up to `attempts` times (each read = 2 answers: the answer + one invalid-JSON retry)
    r, sdk = reader(["bad", "bad", "bad", "bad", GOOD])
    stats = read_images(r, img_records(tmp_path, 1), cache, scope, retry_invalid=True, attempts=3)
    assert stats.read == 1 and stats.invalid == 0 and sdk.calls == 5
    assert ImageReadCache(tmp_path / "reads.json").get("h0")["status"] == "ok"


def test_retry_invalid_keeps_invalid_after_all_attempts(tmp_path, scope):
    cache = ImageReadCache(tmp_path / "reads.json")
    read_images(reader(["bad", "bad"])[0], img_records(tmp_path, 1), cache, scope)
    r, sdk = reader(["bad"] * 6)
    stats = read_images(r, img_records(tmp_path, 1), cache, scope, retry_invalid=True, attempts=3)
    assert stats.invalid == 1 and sdk.calls == 6 and cache.get("h0")["status"] == "invalid"
