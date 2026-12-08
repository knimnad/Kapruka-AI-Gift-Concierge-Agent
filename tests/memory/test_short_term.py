"""Short-term memory: last N turns per session, token budget, last shown products, safe session ids."""
from __future__ import annotations

from datetime import datetime

import pytest

from concierge.memory.short_term import ShortTermMemory, ShownProduct, Turn
from concierge.memory.tokens import count_tokens

NOW = datetime(2026, 12, 9, 10, 0)


def turn(i: int, words: int = 5, **kw) -> Turn:
    text = " ".join(f"word{i}" for _ in range(words))
    return Turn(user=f"u{i} {text}", assistant=f"a{i} {text}", at=NOW, **kw)


def test_turns_persist_and_reload(tmp_path):
    st = ShortTermMemory("s1", sessions_dir=tmp_path, max_turns=10)
    st.add_turn(turn(1, recipients=["wife"]))
    again = ShortTermMemory("s1", sessions_dir=tmp_path, max_turns=10)
    assert [t.user for t in again.turns] == [st.turns[0].user]
    assert (tmp_path / "s1.json").exists()


def test_keeps_only_max_turns(tmp_path):
    st = ShortTermMemory("s1", sessions_dir=tmp_path, max_turns=3)
    for i in range(1, 6):
        st.add_turn(turn(i))
    assert [t.user.split()[0] for t in st.turns] == ["u3", "u4", "u5"]


def test_recent_respects_token_budget(tmp_path):
    st = ShortTermMemory("s1", sessions_dir=tmp_path, max_turns=10)
    for i in range(1, 4):
        st.add_turn(turn(i, words=20))
    per_turn = count_tokens(st.turns[0].user) + count_tokens(st.turns[0].assistant)
    recent = st.recent(token_budget=2 * per_turn + 5)
    assert [t.user.split()[0] for t in recent] == ["u2", "u3"]  # newest that fit, oldest first
    assert st.recent(token_budget=0) == []


def test_last_shown_products_and_recipients(tmp_path):
    st = ShortTermMemory("s1", sessions_dir=tmp_path, max_turns=10)
    st.add_turn(turn(1, recipients=["wife"], shown_products=[ShownProduct(id="p1", name="Cake", price_lkr=5000)]))
    st.add_turn(turn(2))  # a turn with no products or recipients
    assert [p.id for p in st.last_shown_products()] == ["p1"]
    assert st.last_recipients() == ["wife"]


def test_empty_session_has_nothing(tmp_path):
    st = ShortTermMemory("s1", sessions_dir=tmp_path, max_turns=10)
    assert st.turns == [] and st.last_shown_products() == [] and st.last_recipients() == []


@pytest.mark.parametrize("bad", ["../x", "a/b", "", "x" * 65, "a b", "..", r"c:\x"])
def test_bad_session_id_is_rejected(tmp_path, bad):
    with pytest.raises(ValueError):
        ShortTermMemory(bad, sessions_dir=tmp_path)


def test_corrupt_session_file_starts_empty(tmp_path):
    (tmp_path / "s1.json").write_text("{bad")
    assert ShortTermMemory("s1", sessions_dir=tmp_path, max_turns=10).turns == []


def test_max_turns_defaults_to_settings(tmp_path):
    from concierge.config import get_settings
    assert ShortTermMemory("s1", sessions_dir=tmp_path).max_turns == get_settings().short_term.max_turns
