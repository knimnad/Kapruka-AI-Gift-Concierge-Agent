"""Test doubles for the OpenAI SDK. Only the surface our client uses: chat.completions.create."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import httpx

MSG = [{"role": "user", "content": "hi"}]


def dummy_req() -> httpx.Request:
    return httpx.Request("POST", "https://api.example.test/v1/chat/completions")


def dummy_resp(code: int) -> httpx.Response:
    return httpx.Response(code, request=dummy_req())


class FakeSDK:
    """Scripted replies: each item is a reply string or an exception to raise."""

    def __init__(self, script: list[Any], usage: tuple[int, int] = (10, 5)) -> None:
        self.script = list(script)
        self.usage = usage
        self.calls = 0
        self.last_kwargs: dict[str, Any] = {}
        self.last_messages: list[dict[str, str]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs: Any) -> Any:
        self.calls += 1
        self.last_kwargs = kwargs
        self.last_messages = list(kwargs["messages"])
        item = self.script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return SimpleNamespace(
            model=kwargs.get("model"),
            choices=[SimpleNamespace(message=SimpleNamespace(content=item))],
            usage=SimpleNamespace(prompt_tokens=self.usage[0], completion_tokens=self.usage[1]),
        )
