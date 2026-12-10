# Phase 6: Concierge UI: design

Date: 2026-12-10. Source: CLAUDE.md §7 Phase 6 (bonus +10) and the "Thinking" / "Memory Recall" brief.

## Intent

Show a grader and a Kapruka manager, in one screen, what makes this agent different from a chatbot:
it **remembers** (recipients, allergies, past gifts), it **thinks in visible steps** (route, search, CRAG,
delivery check, Reflect rounds and the problems they fixed), and it **only recommends real products**
(cards with the real price, photo and link). The UI is a window onto the orchestrator, not a second brain:
no agent logic lives in the API or the frontend.

## Goals

- `POST /chat` streams one Server-Sent Event per orchestrator step, then an `answer` event, then any
  `memory_saved` events from the background Distill, then `done`.
- `GET /users`, `GET /profiles/{user_id}`, `GET /health`.
- React + TypeScript (Vite) + Tailwind: chat window with product cards and delivery badges, a user selector,
  a profile sidebar that refreshes when Distill saves a fact, a "Thinking…" panel, "Memory found" and
  "Memory saved" badges, FAQ source links with "From cache" / "Live from kapruka.com" badges.
- `make api` (uvicorn) and `make ui` (Vite dev server), documented in the README.

## Non-goals

- Login, payments, checkout, order placement.
- Changing how the agent decides anything (router, search, Reflect stay as they are).
- Image upload "find something like this" (optional in the guide): left out of this phase (see Open questions).
- Deployment beyond the local dev servers.

## Anti-goals

- Agent logic in the frontend or the API (marks penalty risk: the orchestration must stay plain Python in
  `src/concierge`).
- A page that looks like Kapruka's own site or uses its logo: this is a student prototype, labelled as such.
  Product photos are shown from their original `image_url` (CLAUDE.md §1, Phase 1 step 5).
- Showing keys, raw prompts or other users' data in the UI or the API responses.

## Constraints

- Allowed stack only (CLAUDE.md §1): `fastapi`, `uvicorn` (Python); React, TypeScript, Vite, Tailwind CSS (npm).
- One orchestrator for the API process; `run_turn` is synchronous and thread-safe per session (it already waits
  for the previous turn's Distill of the same session).
- The real recipient profiles are used (the demo users); the eval data is never touched.

## Approaches considered

1. **POST + SSE over `fetch` streaming (picked).** `POST /chat` returns `text/event-stream`; the browser
   reads it with `fetch` and a small SSE parser (the built-in `EventSource` only does GET). Matches the
   guide word for word, one request per turn, easy to test with FastAPI's test client.
2. WebSocket: two-way, but more moving parts (connection state, reconnects) for a strictly one-way stream.
3. Polling a turn id: simplest server, but the "Thinking…" panel would update in jumps.

## Design

### Backend (`api/`)

- `api/main.py`: FastAPI app with a lifespan that builds `Orchestrator.default()` once and closes it on
  shutdown. CORS for `http://localhost:5173`.
- `POST /chat` (`{user_id, session_id, message}`): runs `run_turn` in a worker thread; its `on_event`
  callback puts each `StepEvent` on a queue that an async generator turns into SSE frames. After the answer,
  the stream stays open (up to `api.distill_wait_s`, default 20 s) for the background Distill's
  `memory_saved` events, then sends `done`. Errors become an `error` event, never a crash.
- Event names (guide list): `recall`, `route`, `catalog`, `crag_retry`, `faq`, `cache_hit`, `web_search`,
  `logistics`, `synthesise`, `reflect`, `revise`, `memory_saved`, then `answer`. The orchestrator's own step
  names map onto these in one table in `api/events.py` (for example a catalog step with CRAG also emits
  `crag_retry`; an FAQ step that called Tavily also emits `web_search`).
- `answer` payload: text, product cards (id, name, price LKR, image URL, availability, Kapruka link,
  delivery badge: feasible / earliest date / unknown), FAQ sources with `from_cache` and `live_web` flags,
  memory found (the facts Recall used: recipient, field, value), trace URL (developer view only).
- To fill that payload, `TurnResult` gains `used_facts`, `product_cards` and `faq` fields, built by the
  orchestrator from data it already has (no new decisions).
- `GET /users`: the demo users (id, name) from the profile store. `GET /profiles/{user_id}`: that user's
  recipients for the sidebar (relation, name, allergies with severity, likes/dislikes, district, past gifts).
- `api/schemas.py`: pydantic models for every request, event and response.

### Frontend (`frontend/`)

- Vite + React + TypeScript + Tailwind CSS v4.
- `src/api/`: typed client (`getUsers`, `getProfile`, `streamChat`) and the SSE parser.
- `src/hooks/useChatStream.ts`: sends a message, collects step events, the answer and memory events; loading
  and error states; a new `session_id` per conversation (button "New chat").
- `src/components/`: `ChatWindow`, `MessageBubble`, `ProductCard` (photo, name, LKR price, availability,
  delivery badge, "View on kapruka.com"), `ThinkingPanel` (live steps with status and time; Reflect rounds
  with the problems found and which check found them), `MemoryBadge` ("Memory found": the facts used),
  `MemorySavedNote`, `ProfileSidebar`, `UserSelector`, `SourceLinks` (FAQ, with the cache / live badges).
- Layout: sidebar (user + recipients) left, chat centre, Thinking panel right on wide screens; on phones the
  sidebar and panel fold into toggles above the chat. Friendly, clean, brand-neutral colours.

### Tests

- Python (pytest, no network, no LLM): the API with a fake orchestrator through FastAPI's test client:
  event order and names, the answer payload, `memory_saved` after the answer, an orchestrator crash becomes
  an `error` event, CORS header, `/users` and `/profiles` shapes, no key-like values in any response.
- Frontend: `npm run build` (TypeScript type check + Vite build) as the gate; unit tests for the SSE parser
  and the event reducer with Vitest if approved (see Open questions).

## Open questions (the owner's to answer)

1. **Frontend unit tests:** Vitest (+ jsdom) is a new dev-only npm dependency, not on the guide's list.
   Pick: add it, for the SSE parser and the event reducer only.
2. **Image upload ("find something like this")**: optional in the guide; needs a CLIP image-query branch in
   the catalog search. Pick: leave it out now, add later if there is time.

## Left to the builder

Component styling details, exact Tailwind classes, how long the "Thinking…" panel keeps old turns,
loading skeletons, and the wording of empty states.
