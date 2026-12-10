"""FastAPI backend (Phase 6): routes, the SSE stream and input checks, with a fake orchestrator (no LLM, no keys)."""
from __future__ import annotations

import json
import threading
import time

import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from concierge.agents.types import ProductCard, StepEvent, TurnResult
from concierge.memory.recall import UsedFact
from concierge.memory.semantic import ProfileStore, UserProfile
from concierge.state import RouteDecision, TurnConstraints

PROFILES = {
    "u001": {"user": {"name": "Kasun"}, "recipients": {"wife": {
        "relation": "wife", "name": "Nimali",
        "safety": {"allergies": [{"value": "nuts", "source": "user_stated", "added_at": "2025-06-01",
                                  "last_confirmed": "2026-11-01", "severity": "severe"}]},
        "past_gifts": [{"product_id": "cake1", "name": "Nut-free Chocolate Cake", "occasion": "birthday",
                        "date": "2025-12-14", "outcome": "loved"}]}}},
    "u002": {"user": {"name": "Dilani"}, "recipients": {}},
}


class FakeOrchestrator:
    def __init__(self, store, *, crash=False, send_distill=True):
        self.store, self.crash, self.send_distill = store, crash, send_distill
        self.calls: list[tuple[str, str, str]] = []
        self.closed = False

    def run_turn(self, user_id, session_id, message, *, on_event=None, **_):
        self.calls.append((user_id, session_id, message))

        def emit(step, summary="ok", data=None):
            on_event(StepEvent(step=step, status="ok", summary=summary, data=data))
        emit("recall", "recipients: wife")
        emit("route", "catalog_search (0.90)")
        emit("catalog", "3 product(s)", {"crag_triggered": True, "relaxations": ["budget +20%"]})
        if self.crash:
            raise RuntimeError("secret internal detail sk-should-not-leak")
        emit("synthesise", "1 product(s)")
        emit("reflect", "passed")

        def later():
            time.sleep(0.05)
            emit("memory_saved", "wife: likes new → orchids",
                 {"recipient": "wife", "field": "likes", "action": "new", "old": None, "new": "orchids"})
            if self.send_distill:
                emit("distill", "1 memory change(s) saved")
        threading.Thread(target=later, daemon=True).start()
        return TurnResult(
            answer="Here is a nut-free cake.",
            product_cards=[ProductCard(id="cake1", name="Choco Cake", price_lkr=4280,
                                       image_url="https://img.example/cake1.jpg", availability="in_stock")],
            used_facts=[UsedFact(recipient="wife", field="allergies", value="nuts", how="exact")],
            route=RouteDecision.model_validate({"intents": ["catalog_search"], "confidence": 0.9}),
            constraints=TurnConstraints())

    def close(self):
        self.closed = True


@pytest.fixture
def store(tmp_path):
    s = ProfileStore(tmp_path / "profiles.json")
    s.replace_all({k: UserProfile.model_validate(v) for k, v in PROFILES.items()})
    return s


def _client(store, **kw):
    wait = kw.pop("distill_wait_s", 2.0)
    orch = FakeOrchestrator(store, **kw)
    return TestClient(create_app(orchestrator_factory=lambda: orch, distill_wait_s=wait)), orch


def _frames(text: str) -> list[tuple[str, dict]]:
    out = []
    for block in text.replace("\r\n", "\n").split("\n\n"):
        if not block.strip():
            continue
        lines = dict(line.split(": ", 1) for line in block.split("\n"))
        out.append((lines["event"], json.loads(lines["data"])))
    return out


def _chat(client, **body):
    req = {"user_id": "u001", "session_id": "s-1", "message": "a cake for my wife"} | body
    with client.stream("POST", "/chat", json=req) as r:
        assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
        return _frames("".join(r.iter_text()))


def test_health(store):
    client, _ = _client(store)
    with client:
        assert client.get("/health").json() == {"status": "ok"}


def test_users_lists_demo_users_with_names(store):
    client, _ = _client(store)
    with client:
        assert client.get("/users").json() == [{"user_id": "u001", "name": "Kasun"},
                                               {"user_id": "u002", "name": "Dilani"}]


def test_profile_shows_recipients_allergies_and_past_gifts(store):
    client, _ = _client(store)
    with client:
        body = client.get("/profiles/u001").json()
    wife = body["recipients"][0]
    assert body["name"] == "Kasun" and wife["key"] == "wife" and wife["name"] == "Nimali"
    assert wife["allergies"] == [{"value": "nuts", "severity": "severe"}]
    assert wife["past_gifts"][0]["name"] == "Nut-free Chocolate Cake" and wife["past_gifts"][0]["outcome"] == "loved"


def test_unknown_profile_is_404(store):
    client, _ = _client(store)
    with client:
        assert client.get("/profiles/u999").status_code == 404


def test_chat_streams_steps_then_answer_then_memory_saved_then_done(store):
    client, _ = _client(store)
    with client:
        frames = _chat(client)
    assert [name for name, _ in frames] == ["recall", "route", "catalog", "crag_retry", "synthesise", "reflect",
                                            "answer", "memory_saved", "distill", "done"]
    answer = dict(frames)["answer"]
    assert answer["products"][0]["image_url"] == "https://img.example/cake1.jpg"
    assert answer["used_facts"][0]["value"] == "nuts" and answer["intents"] == ["catalog_search"]


def test_chat_ends_with_done_when_distill_never_reports(store):
    client, _ = _client(store, send_distill=False, distill_wait_s=0.2)
    with client:
        frames = _chat(client)
    assert frames[-1][0] == "done" and "distill" not in [n for n, _ in frames]


def test_orchestrator_crash_becomes_an_error_event(store):
    client, _ = _client(store, crash=True)
    with client:
        frames = _chat(client)
    names = [n for n, _ in frames]
    assert names[-2:] == ["error", "done"] and "answer" not in names
    assert "secret" not in json.dumps(frames) and "sk-" not in json.dumps(frames)


def test_bad_session_id_is_rejected_before_the_orchestrator(store):
    client, orch = _client(store)
    with client:
        r = client.post("/chat", json={"user_id": "u001", "session_id": "../../x", "message": "hi"})
    assert r.status_code == 422 and orch.calls == []


def test_unknown_user_chat_is_404(store):
    client, orch = _client(store)
    with client:
        r = client.post("/chat", json={"user_id": "u999", "session_id": "s-1", "message": "hi"})
    assert r.status_code == 404 and orch.calls == []


def test_empty_message_is_422(store):
    client, orch = _client(store)
    with client:
        r = client.post("/chat", json={"user_id": "u001", "session_id": "s-1", "message": "   "})
    assert r.status_code == 422 and orch.calls == []


def test_cors_allows_the_vite_dev_server(store):
    client, _ = _client(store)
    with client:
        r = client.options("/chat", headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "POST",
                                             "Access-Control-Request-Headers": "content-type"})
    assert r.headers.get("access-control-allow-origin") == "http://localhost:5173"


def test_no_key_like_values_in_any_response(store, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test-123")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-test-456")
    client, _ = _client(store)
    with client:
        bodies = [client.get(p).text for p in ("/health", "/users", "/profiles/u001")]
        bodies.append(json.dumps(_chat(client)))
    for body in bodies:
        assert "sk-" not in body and "test-123" not in body


def test_a_second_turn_runs_after_the_first_stream_is_dropped(store):
    client, orch = _client(store)
    with client:
        with client.stream("POST", "/chat", json={"user_id": "u001", "session_id": "s-1", "message": "one"}) as r:
            next(r.iter_text())
        frames = _chat(client, message="two")
    assert frames[-1][0] == "done" and [c[2] for c in orch.calls] == ["one", "two"]


def test_shutdown_closes_the_orchestrator(store):
    client, orch = _client(store)
    with client:
        pass
    assert orch.closed
