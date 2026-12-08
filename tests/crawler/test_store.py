from __future__ import annotations

import json

from concierge.crawler.store import JsonlCheckpoint, write_json_atomic


def test_checkpoint_resume_and_broken_last_line(tmp_path):
    path = tmp_path / "state" / "x.jsonl"
    ck = JsonlCheckpoint(path)
    assert ck.done_keys() == set() and list(ck.records()) == []
    ck.append({"url": "a", "n": 1}, key="a")
    ck.append({"url": "b", "n": 2}, key="b")
    # a crash in the middle of a write leaves half a line with no newline
    with path.open("a", encoding="utf-8") as f:
        f.write('{"_key": "c", "url": "c", "n"')

    ck2 = JsonlCheckpoint(path)
    assert ck2.done_keys() == {"a", "b"}
    assert [r["n"] for r in ck2.records()] == [1, 2]
    assert all("_key" not in r for r in ck2.records())

    # the next append starts on a fresh line, so the broken line does not eat it
    ck2.append({"url": "c", "n": 3}, key="c")
    assert ck2.done_keys() == {"a", "b", "c"}
    assert [r["n"] for r in ck2.records()] == [1, 2, 3]


def test_checkpoint_keeps_unicode(tmp_path):
    ck = JsonlCheckpoint(tmp_path / "u.jsonl")
    ck.append({"name": "කේක් cake"}, key="k")
    assert next(ck.records())["name"] == "කේක් cake"


def test_write_json_atomic(tmp_path):
    p = tmp_path / "a" / "b.json"
    write_json_atomic(p, {"x": "é"})
    assert json.loads(p.read_text(encoding="utf-8")) == {"x": "é"}
    assert [f.name for f in p.parent.iterdir()] == ["b.json"]
