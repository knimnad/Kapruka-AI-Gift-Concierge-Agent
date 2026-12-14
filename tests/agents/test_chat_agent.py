"""Chat agent (2026-12-14): one LLM call answers normal conversation ("how are you?", "are you real?").

No Reflect runs on these replies, so a code guard blocks any reply that names a price or links a product page.
"""
from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

from concierge.agents.chat_agent import ChatAgent, safe_chat_reply
from concierge.llm.client import LLMError, LLMResponse
from concierge.memory.semantic import UserProfile
from concierge.memory.short_term import Turn

NOW = datetime(2026, 12, 14, 9, tzinfo=ZoneInfo("Asia/Colombo"))


class FakeChat:
    def __init__(self, text="I'm doing well, thanks for asking!", raise_=False):
        self.text, self.raise_, self.calls = text, raise_, []

    def __call__(self, messages, **kw):
        self.calls.append((messages, kw))
        if self.raise_:
            raise LLMError("provider down")
        return LLMResponse(text=self.text, model="m", input_tokens=1, output_tokens=1, latency_ms=1.0, cost_usd=0.0)


def test_the_reply_comes_from_one_llm_call_with_the_chat_prompt():
    fake = FakeChat()
    reply = ChatAgent(chat_fn=fake).run("how are you?", [], None)
    assert reply == "I'm doing well, thanks for asking!"
    assert len(fake.calls) == 1
    messages, kw = fake.calls[0]
    assert kw["name"] == "chat_reply"
    assert messages[0]["role"] == "system" and "concierge" in messages[0]["content"].lower()
    assert messages[-1] == {"role": "user", "content": "how are you?"}


def test_recent_turns_and_the_customers_first_name_are_given():
    fake = FakeChat()
    turns = [Turn(user=f"q{i}", assistant=f"a{i}", recipients=[], shown_products=[], at=NOW) for i in range(6)]
    profile = UserProfile.model_validate({"user": {"name": "Kasun"}})
    ChatAgent(chat_fn=fake).run("are you a real person?", turns, profile)
    messages = fake.calls[0][0]
    assert "Kasun" in messages[0]["content"]
    history = [m["content"] for m in messages[1:-1]]
    assert history == ["q2", "a2", "q3", "a3", "q4", "a4", "q5", "a5"]  # the last 4 turns, oldest first


def test_a_failed_llm_call_gives_none_so_the_caller_uses_fixed_text():
    assert ChatAgent(chat_fn=FakeChat(raise_=True)).run("how are you?", [], None) is None


def test_a_reply_with_a_price_or_a_product_link_is_blocked():
    for bad in ("Our cakes start at LKR 3,500!", "Try this one: https://www.kapruka.com/buyonline/choco-cake",
                "It costs Rs. 2000", "Only $25", ""):
        assert not safe_chat_reply(bad), bad
        assert ChatAgent(chat_fn=FakeChat(text=bad)).run("tell me a joke", [], None) is None
    assert safe_chat_reply("I'm an AI gift assistant, a student prototype. Visit kapruka.com any time!")
