"""Phase 5 naive baseline: an LLM with the last 5 messages, no memory and no tools."""
from types import SimpleNamespace

from concierge.llm.prompts import get_prompt_text
from eval.baseline import NaiveBaseline


class FakeChat:
    def __init__(self):
        self.calls = []

    def __call__(self, messages, **kw):
        self.calls.append({"messages": messages, **kw})
        return SimpleNamespace(text="Here is a lovely cake.")


def test_baseline_sends_only_the_last_five_messages():
    chat = FakeChat()
    history = [(f"user {i}", f"bot {i}") for i in range(4)]   # 8 earlier messages
    out = NaiveBaseline(chat_fn=chat).run(history, "and a card?")
    msgs = chat.calls[0]["messages"]
    assert out == "Here is a lovely cake."
    assert msgs[0]["role"] == "system" and msgs[-1] == {"role": "user", "content": "and a card?"}
    middle = msgs[1:-1]
    assert [m["content"] for m in middle] == ["bot 1", "user 2", "bot 2", "user 3", "bot 3"]
    assert [m["role"] for m in middle] == ["assistant", "user", "assistant", "user", "assistant"]


def test_baseline_has_no_memory_or_tools():
    chat = FakeChat()
    NaiveBaseline(chat_fn=chat).run([], "a cake for my wife")
    call = chat.calls[0]
    assert call["messages"][0]["content"] == get_prompt_text("kapruka-naive-baseline")
    assert set(call) == {"messages", "name"} and call["name"] == "naive_baseline"
    assert "allerg" not in call["messages"][0]["content"].lower()
