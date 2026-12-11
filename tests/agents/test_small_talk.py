"""Small-talk fast path: a fixed reply with no LLM for a pure greeting, thanks or goodbye (2026-12-10)."""
from __future__ import annotations

from concierge.agents.small_talk import is_small_talk, small_talk_reply
from concierge.memory.semantic import UserProfile


def test_pure_small_talk_is_found_with_punctuation_and_case():
    assert is_small_talk("Hi") and is_small_talk("  Hello!! ") and is_small_talk("Thank you.")
    assert not is_small_talk("hi, I need a cake for my wife") and not is_small_talk("thanks, and can I pay by card?")


def test_greeting_uses_the_customers_name_and_says_what_it_can_do():
    profile = UserProfile.model_validate({"user": {"name": "Kasun"}})
    reply = small_talk_reply("hello", profile)
    assert reply is not None and reply.startswith("Hello Kasun!") and "gift" in reply


def test_thanks_and_goodbye_get_their_own_reply():
    assert small_talk_reply("thanks!", None).startswith("You're welcome")
    assert small_talk_reply("bye", None).startswith("Goodbye")
    assert small_talk_reply("ok", None).startswith("Great")


def test_a_real_request_gets_no_fixed_reply():
    assert small_talk_reply("hi, flowers for amma please", None) is None


def test_several_greeting_phrases_together_are_still_small_talk():
    # the UI, 2026-12-11: "hi good evening" went through the full agent and ended in a product fallback
    for msg in ("hi good evening", "Hello there!", "hi, good morning", "hey hi", "Good evening everyone"):
        assert is_small_talk(msg), msg
        assert small_talk_reply(msg, None).startswith("Hello")
    assert not is_small_talk("hi good evening, flowers for amma please")


def test_thanks_and_goodbye_together_say_goodbye():
    assert small_talk_reply("thanks, bye!", None).startswith("Goodbye")
    assert small_talk_reply("ok thank you", None).startswith("You're welcome")
