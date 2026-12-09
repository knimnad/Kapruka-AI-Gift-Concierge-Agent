"""Vision LLM image reads at crawl time: each product photo → structured JSON (caption, visible
items, colours, possible allergens, text on the product, style, confidence).

Default: a free local Ollama model through its OpenAI-compatible API; option: the Gemini free tier.
Reads are cached by image hash (data/image_reads.json), so each picture is read once and a stopped
run resumes. If the vision model is not available, the reads stay `pending` and the crawl goes on.
"""
from __future__ import annotations

import base64
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

import httpx
import openai
from loguru import logger
from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

from concierge import tracing
from concierge.config import PROJECT_ROOT, Settings
from concierge.crawler.scope import CrawlScope
from concierge.crawler.store import DATA_DIR, write_json_atomic
from concierge.llm.client import RETRY_MSG, extract_json
from concierge.llm.prompts import get_prompt_text

READS_PATH = DATA_DIR / "image_reads.json"
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
USER_TEXT = "Describe this product photo. Reply with the JSON object only."
MAX_ERRORS_IN_A_ROW = 3
MAX_TOKENS = 400  # a small model can loop; the JSON needs ~150 tokens


class ImageRead(BaseModel):
    """What the vision model saw. Lenient on shape (models are small), strict on meaning."""

    model_config = ConfigDict(extra="ignore")

    caption: str
    visible_items: list[str] = []
    colours: list[str] = []
    possible_allergens: list[str] = []
    text_on_product: str | None = None
    style: list[str] = []
    confidence: float = 0.5

    @field_validator("caption")
    @classmethod
    def _caption(cls, v: str) -> str:
        v = " ".join(v.split())
        if not v:
            raise ValueError("caption is empty")
        return v

    @field_validator("visible_items", "colours", "possible_allergens", "style", mode="before")
    @classmethod
    def _as_list(cls, v: Any) -> list[str]:
        if v is None:
            return []
        if isinstance(v, str):
            v = [v]
        if not isinstance(v, list):
            raise ValueError("must be a list of strings")
        out = [" ".join(str(x).split()) for x in v if x is not None and str(x).strip()]
        return list(dict.fromkeys(out))

    @field_validator("text_on_product", mode="before")
    @classmethod
    def _text(cls, v: Any) -> str | None:
        if v is None:
            return None
        if isinstance(v, list):
            v = " ".join(str(x) for x in v)
        v = " ".join(str(v).split())
        return None if v.lower() in {"", "null", "none", "n/a"} else v

    @field_validator("confidence", mode="before")
    @classmethod
    def _clamp(cls, v: Any) -> float:
        try:
            return min(1.0, max(0.0, float(v)))
        except (TypeError, ValueError):
            return 0.5


class VisionUnavailable(Exception):
    """The vision model cannot be used (server down, model not pulled, no key). Plain message."""


class EmptyAnswer(RuntimeError):
    """The model answered with nothing, even without JSON mode: a server fault, not a bad read."""


HttpGet = Callable[[str, float], httpx.Response]
HttpPost = Callable[[str, dict[str, Any], float], httpx.Response]


def _http_get(url: str, timeout: float) -> httpx.Response:
    return httpx.get(url, timeout=timeout)


def _http_post(url: str, payload: dict[str, Any], timeout: float) -> httpx.Response:
    return httpx.post(url, json=payload, timeout=timeout)


class VisionReader:
    def __init__(self, settings: Settings, sdk_client: Any = None, *, http_get: HttpGet = _http_get,
                 http_post: HttpPost = _http_post, timeout_s: float = 120.0,
                 sampling: dict[str, float] | None = None):
        env = settings.env
        # default: deterministic (temperature 0, MAX_TOKENS); the retry pass for invalid reads samples with a
        # repeat penalty, because a looping answer repeats itself at temperature 0 (crawl_scope.yaml vision.retry)
        self.sampling: dict[str, float] = {"temperature": 0, "max_tokens": MAX_TOKENS, **(sampling or {})}
        self.provider = env.vision_provider
        self.model = env.vision_model
        self.host = env.ollama_host.rstrip("/")
        self._gemini_key = env.gemini_api_key.get_secret_value() if env.gemini_api_key else None
        self._sdk = sdk_client
        self._http_get = http_get
        self._http_post = http_post
        self.timeout_s = timeout_s
        # live 2026-12-08: Ollama's JSON grammar broke ("Unexpected empty grammar stack") and left the model
        # runner broken: every later answer was empty (HTTP 200) or looped (HTTP 500), in any mode, until
        # the model was unloaded. So Ollama reads in plain mode (the prompt asks for JSON and extract_json
        # finds it); other providers use JSON mode and switch it off after one empty answer.
        self.json_mode = self.provider != "ollama"

    # ---------- availability ----------

    def check(self) -> None:
        if self.provider == "gemini":
            if not self._gemini_key:
                raise VisionUnavailable("GEMINI_API_KEY is not set in .env")
            return
        try:
            resp = self._http_get(f"{self.host}/api/tags", 5.0)
            resp.raise_for_status()
            names = {m.get("name", "") for m in resp.json().get("models", [])}
        except Exception as err:  # noqa: BLE001 - any failure means "not reachable"
            raise VisionUnavailable(f"Ollama is not running at {self.host} ({type(err).__name__})") from err
        wanted = self.model if ":" in self.model else f"{self.model}:latest"
        if wanted not in names and self.model not in names:
            raise VisionUnavailable(f"model {self.model} is not pulled: run `ollama pull {self.model}`")

    # ---------- reading ----------

    def _client(self) -> Any:
        if self._sdk is None:
            from openai import OpenAI

            if self.provider == "gemini":
                self._sdk = OpenAI(base_url=GEMINI_BASE_URL, api_key=self._gemini_key, timeout=self.timeout_s,
                                   max_retries=0)
            else:
                self._sdk = OpenAI(base_url=f"{self.host}/v1", api_key="ollama", timeout=self.timeout_s,
                                   max_retries=0)
        return self._sdk

    def _reload(self) -> None:
        """Unload the Ollama model; the next request starts a fresh runner."""
        self._http_post(f"{self.host}/api/generate", {"model": self.model, "keep_alive": 0}, 30.0)

    def read(self, jpeg: bytes) -> ImageRead | None:
        """One photo → ImageRead. Invalid JSON is retried once with the error; then None.
        An empty answer or a server error from Ollama reloads the model and tries the photo once more;
        if that fails too, the error goes to the caller (the photo stays pending)."""
        try:
            return self._read(jpeg)
        except (EmptyAnswer, openai.InternalServerError) as err:
            if self.provider != "ollama":
                raise
            logger.warning("bad answer from Ollama ({}): reloading the model and trying again", err)
            self._reload()
            return self._read(jpeg)

    def _read(self, jpeg: bytes) -> ImageRead | None:
        """One attempt on a photo (with the one invalid-JSON retry). Transport errors are raised."""

        @tracing.observe(name="image_read", as_type="generation")
        def _generation(size: int) -> ImageRead | None:
            image_url = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
            messages: list[dict[str, Any]] = [
                {"role": "system", "content": get_prompt_text("kapruka-image-read")},
                {"role": "user", "content": [
                    {"type": "text", "text": USER_TEXT},
                    {"type": "image_url", "image_url": {"url": image_url}},
                ]},
            ]
            usage = {"input": 0, "output": 0}
            result: ImageRead | None = None
            for attempt in range(2):
                extra: dict[str, Any] = {"response_format": {"type": "json_object"}} if self.json_mode else {}
                resp = self._client().chat.completions.create(
                    model=self.model, messages=messages, **self.sampling, **extra,
                )
                raw = resp.choices[0].message.content or ""
                if getattr(resp, "usage", None):
                    usage["input"] += resp.usage.prompt_tokens or 0
                    usage["output"] += resp.usage.completion_tokens or 0
                if not raw.strip():
                    if not self.json_mode:
                        raise EmptyAnswer("the model returned an empty answer")
                    logger.warning("empty answer in JSON mode: JSON mode is off for the rest of this run")
                    self.json_mode = False
                    continue
                try:
                    result = ImageRead.model_validate_json(extract_json(raw))
                    break
                except (ValidationError, ValueError) as err:
                    if attempt == 1:
                        logger.debug("image read invalid twice: {}", raw[:200])
                        break
                    messages = messages + [
                        {"role": "assistant", "content": raw},
                        {"role": "user", "content": RETRY_MSG.format(error=str(err)[:500])},
                    ]
            tracing.update_generation(
                model=self.model, usage=usage, cost_usd=0.0 if self.provider == "ollama" else None,
                input={"image_bytes": size}, output=result.model_dump() if result else None,
            )
            return result

        return _generation(len(jpeg))


# ---------- cache ----------

class ImageReadCache:
    """sha256 of the JPEG → {"read": {...} | null, "model", "seconds", "status": "ok" | "invalid"}."""

    SAVE_EVERY = 20

    def __init__(self, path: Path = READS_PATH):
        self.path = Path(path)
        self._data: dict[str, dict[str, Any]] = {}
        if self.path.exists():
            try:
                self._data = json.loads(self.path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                logger.warning("{} is broken; starting an empty image-read cache", self.path)
        self._unsaved = 0

    def __len__(self) -> int:
        return len(self._data)

    def get(self, sha: str) -> dict[str, Any] | None:
        return self._data.get(sha)

    def all(self) -> dict[str, dict[str, Any]]:
        return dict(self._data)

    def put(self, sha: str, read: ImageRead | None, model: str, seconds: float) -> None:
        self._data[sha] = {
            "read": read.model_dump() if read else None,
            "model": model,
            "seconds": round(seconds, 2),
            "status": "ok" if read else "invalid",
        }
        self._unsaved += 1
        if self._unsaved >= self.SAVE_EVERY:
            self.save()

    def save(self) -> None:
        write_json_atomic(self.path, self._data)
        self._unsaved = 0


@dataclass
class VisionStats:
    read: int = 0
    cached: int = 0
    invalid: int = 0
    pending: int = 0
    avg_seconds: float | None = None
    message: str | None = None


def _resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def read_images(
    reader: VisionReader, image_records: Iterable[dict[str, Any]], cache: ImageReadCache, scope: CrawlScope,
    *, retry_invalid: bool = False, attempts: int = 1,
) -> VisionStats:
    """Read every product's main image (and the extra ones if `read_extra_images`), once per hash.

    With `retry_invalid`, photos whose cached read is `invalid` are read again, up to `attempts` times each."""
    jobs: dict[str, str] = {}
    for rec in image_records:
        pairs = list(zip(rec.get("image_hashes") or [], rec.get("image_paths") or []))
        if not scope.vision.read_extra_images:
            pairs = pairs[:1]
        for sha, path in pairs:
            jobs.setdefault(sha, path)

    stats = VisionStats()
    todo = []
    for sha, path in jobs.items():
        entry = cache.get(sha)
        if entry is not None and not (retry_invalid and entry.get("status") == "invalid"):
            stats.cached += 1
        else:
            todo.append((sha, path))
    if not todo:
        return stats
    if not scope.vision.enabled:
        stats.pending = len(todo)
        stats.message = "vision is switched off in crawl_scope.yaml"
        return stats
    try:
        reader.check()
    except VisionUnavailable as err:
        stats.pending = len(todo)
        stats.message = str(err)
        logger.warning("image reads skipped ({} pending): {}", len(todo), err)
        return stats

    logger.info("image reads: {} to read with {}, {} cached", len(todo), reader.model, stats.cached)
    seconds: list[float] = []
    errors_in_a_row = 0
    started = time.monotonic()
    for i, (sha, path) in enumerate(todo, 1):
        t0 = time.monotonic()
        try:
            jpeg = _resolve(path).read_bytes()
            result = reader.read(jpeg)
            for _ in range(max(1, attempts) - 1):
                if result is not None:
                    break
                result = reader.read(jpeg)
        except Exception as err:  # noqa: BLE001 - a slow or crashed model must not stop the crawl
            errors_in_a_row += 1
            stats.pending += 1
            logger.warning("image read failed for {}: {}: {}", path, type(err).__name__, err)
            if errors_in_a_row >= MAX_ERRORS_IN_A_ROW:
                stats.pending += len(todo) - i
                stats.message = f"stopped after {MAX_ERRORS_IN_A_ROW} failed reads in a row: {err}"
                logger.warning("image reads stopped: {}", stats.message)
                break
            continue
        errors_in_a_row = 0
        took = time.monotonic() - t0
        seconds.append(took)
        cache.put(sha, result, reader.model, took)
        if result is None:
            stats.invalid += 1
        else:
            stats.read += 1
        if i % 20 == 0 or i == len(todo):
            avg = (time.monotonic() - started) / i
            logger.info("image reads {}/{} ({:.1f} s/image, about {:.0f} min left)", i, len(todo), avg,
                        avg * (len(todo) - i) / 60)
    cache.save()
    stats.avg_seconds = round(sum(seconds) / len(seconds), 2) if seconds else None
    return stats
