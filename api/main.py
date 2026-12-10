"""FastAPI app for the Concierge UI (Phase 6): /health, /users, /profiles/{user_id} and POST /chat (SSE).

The API holds no agent logic: it runs `Orchestrator.run_turn` in a worker thread and turns its step events into
Server-Sent Events. Run with `make api` (uvicorn on port 8000).
"""
from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from loguru import logger

from api.events import sse, step_frames
from api.schemas import AnswerEvent, ChatRequest, ErrorEvent, ProfileView, UserSummary
from concierge.agents.types import StepEvent, TurnResult
from concierge.config import get_settings
from concierge.orchestrator import Orchestrator

ERROR_MESSAGE = "Sorry, something went wrong on our side. Please try again in a moment."
_DONE, _FAILED = object(), object()


def _answer(result: TurnResult) -> AnswerEvent:
    return AnswerEvent(answer=result.answer, products=result.product_cards, faq=result.faq,
                       used_facts=result.used_facts, intents=list(result.route.intents), trace_url=result.trace_url)


def create_app(orchestrator_factory: Callable[[], Orchestrator] = Orchestrator.default,
               distill_wait_s: float | None = None) -> FastAPI:
    settings = get_settings().api
    wait_s = settings.distill_wait_s if distill_wait_s is None else distill_wait_s

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.orch = orchestrator_factory()  # built at start-up, never at import
        try:
            yield
        finally:
            app.state.orch.close()

    app = FastAPI(title="Kapruka Gift-Concierge API (student prototype)", lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["GET", "POST"],
                       allow_headers=["Content-Type"])

    def orch(request: Request) -> Orchestrator:
        return request.app.state.orch

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/users")
    def users(request: Request) -> list[UserSummary]:
        return [UserSummary(user_id=uid, name=p.user.name) for uid, p in orch(request).store.load().items()]

    @app.get("/profiles/{user_id}")
    def profile(user_id: str, request: Request) -> ProfileView:
        p = orch(request).store.get(user_id)
        if p is None:
            raise HTTPException(status_code=404, detail="unknown user")
        return ProfileView.of(user_id, p)

    @app.post("/chat")
    async def chat(req: ChatRequest, request: Request) -> StreamingResponse:
        o = orch(request)
        if o.store.get(req.user_id) is None:
            raise HTTPException(status_code=404, detail="unknown user")
        return StreamingResponse(_stream(o, req, wait_s), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    return app


async def _stream(o: Orchestrator, req: ChatRequest, wait_s: float) -> AsyncIterator[str]:
    """Step frames as they happen, then `answer`, then Distill's frames (until `distill` or `wait_s`), then `done`.

    Every item goes through one queue in the order the worker thread produced it. If the browser disconnects,
    this generator is cancelled and stops reading; the turn still finishes in its thread.
    """
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()

    def put(item) -> None:
        try:
            loop.call_soon_threadsafe(queue.put_nowait, item)
        except RuntimeError:  # the loop is gone (server shutting down): nothing to tell
            pass

    def work() -> None:
        try:
            put((_DONE, o.run_turn(req.user_id, req.session_id, req.message, on_event=put)))
        except Exception as exc:
            logger.exception("turn failed: {}", type(exc).__name__)
            put((_FAILED, None))

    loop.run_in_executor(None, work)
    seen_distill = False
    while True:
        item = await queue.get()
        if isinstance(item, StepEvent):
            seen_distill = seen_distill or item.step == "distill"
            for frame in step_frames(item):
                yield frame
            continue
        kind, result = item
        if kind is _FAILED:
            yield sse("error", ErrorEvent(message=ERROR_MESSAGE))
            yield sse("done", {})
            return
        yield sse("answer", _answer(result))
        break
    deadline = loop.time() + wait_s
    while not seen_distill:
        remaining = deadline - loop.time()
        if remaining <= 0:
            break
        try:
            item = await asyncio.wait_for(queue.get(), remaining)
        except asyncio.TimeoutError:
            break
        if isinstance(item, StepEvent):
            seen_distill = item.step == "distill"
            for frame in step_frames(item):
                yield frame
    yield sse("done", {})


app = create_app()
