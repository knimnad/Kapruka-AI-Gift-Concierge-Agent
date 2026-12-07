from typing import Literal

import pytest
from pydantic import BaseModel

from concierge.llm.client import LLMClient, LLMJSONError, extract_json
from tests.fakes import MSG, FakeSDK


class Pick(BaseModel):
    intent: Literal["faq", "catalog_search"]
    confidence: float


def test_chat_json_valid_first_try(settings):
    sdk = FakeSDK(['{"intent":"faq","confidence":0.9}'])
    out = LLMClient(settings, sdk_client=sdk).chat_json(MSG, Pick)
    assert out == Pick(intent="faq", confidence=0.9) and sdk.calls == 1


def test_chat_json_strips_code_fences(settings):
    sdk = FakeSDK(['Sure!\n```json\n{"intent":"faq","confidence":0.5}\n```'])
    assert LLMClient(settings, sdk_client=sdk).chat_json(MSG, Pick).intent == "faq"
    assert sdk.calls == 1


def test_chat_json_retries_once_with_error(settings):
    sdk = FakeSDK(['{"intent":"weather","confidence":0.9}', '{"intent":"faq","confidence":0.9}'])
    out = LLMClient(settings, sdk_client=sdk).chat_json(MSG, Pick)
    assert out.intent == "faq" and sdk.calls == 2
    assert "not valid" in sdk.last_messages[-1]["content"]
    assert sdk.last_messages[-2] == {"role": "assistant", "content": '{"intent":"weather","confidence":0.9}'}


def test_chat_json_gives_up_after_one_retry(settings):
    sdk = FakeSDK(["nope", "still nope", "never reached"])
    with pytest.raises(LLMJSONError) as e:
        LLMClient(settings, sdk_client=sdk).chat_json(MSG, Pick)
    assert sdk.calls == 2 and e.value.raw == "still nope"
    assert e.value.validation_error


def test_chat_json_requests_json_mode(settings):
    sdk = FakeSDK(['{"intent":"faq","confidence":1}'])
    LLMClient(settings, sdk_client=sdk).chat_json(MSG, Pick)
    assert sdk.last_kwargs["response_format"] == {"type": "json_object"}
    assert sdk.last_kwargs["temperature"] == 0.0


def test_schema_hint_added_once_to_system(settings):
    sdk = FakeSDK(['{"intent":"weather","confidence":1}', '{"intent":"faq","confidence":1}'])
    msgs = [{"role": "system", "content": "You route."}, {"role": "user", "content": "hi"}]
    LLMClient(settings, sdk_client=sdk).chat_json(msgs, Pick)
    system = [m for m in sdk.last_messages if m["role"] == "system"]
    assert len(system) == 1 and system[0]["content"].startswith("You route.")
    assert system[0]["content"].count("JSON schema") == 1  # hint appended once
    assert "JSON" in system[0]["content"]
    assert msgs[0]["content"] == "You route."  # caller's list is not mutated


@pytest.mark.parametrize(
    "raw,expected",
    [
        ('{"a": 1}', '{"a": 1}'),
        ('```json\n{"a": 1}\n```', '{"a": 1}'),
        ('Here you go: {"a": {"b": 2}} hope that helps', '{"a": {"b": 2}}'),
        ('[1, 2]', '[1, 2]'),
    ],
)
def test_extract_json(raw, expected):
    assert extract_json(raw) == expected
