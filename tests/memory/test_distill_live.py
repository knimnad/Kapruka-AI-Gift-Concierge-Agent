"""Live: the real LLM extracts the stated allergy and ignores the one-time request (costs ~$0.001)."""
from __future__ import annotations

import pytest

from concierge.memory.distill import extract_facts
from concierge.memory.semantic import Recipient, Sender, UserProfile


@pytest.mark.live
def test_live_one_time_request_and_allergy():
    profile = UserProfile(user=Sender(name="Kasun"), recipients={"wife": Recipient(relation="wife", name="Nimali")})
    facts = extract_facts("I need a cake for my wife this Sunday, she's allergic to nuts",
                          "Here are three nut-free cakes for Nimali.", profile, [])
    assert any(f.field == "allergies" and f.value.lower() in ("nuts", "nut") for f in facts), facts
    assert not any("sunday" in f.value.lower() for f in facts), facts
