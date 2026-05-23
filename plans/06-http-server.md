# Plan 06 — HTTP server + SSE streaming

## Context

You're building the OpenAI-compatible FastAPI server that runs on the coordinator (rank 0). It accepts chat requests and streams tokens back. It does NOT know about MLX or distributed — it only knows about a generic async generator function.

**Read first:**
- `docs/architecture.md` — §"Serving layer"
- `docs/mlx-reference.md` — §"mlx-lm" → §"Built-in HTTP server" (we match this shape)
- OpenAI streaming chat docs: response shape is `chat.completion.chunk` with `choices[0].delta.content`.

**Depends on:** plan 01 (config).
**Independent of:** plans 02–05. Can be developed and tested with a stub generator.

## Deliverables

### 1. `dserve/serving/api.py`

```python
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel, Field
from typing import AsyncIterator, Callable, Awaitable, Literal

class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str

class ChatCompletionRequest(BaseModel):
    model: str
    messages: list[Message]
    max_tokens: int = Field(512, ge=1, le=8192)
    temperature: float = Field(0.0, ge=0.0, le=2.0)
    top_p: float = Field(1.0, ge=0.0, le=1.0)
    stream: bool = False
    stop: list[str] | None = None

# A generator is an async callable taking a request and yielding text chunks.
TokenStreamer = Callable[[ChatCompletionRequest], AsyncIterator[str]]

def create_app(*, streamer: TokenStreamer, model_id: str) -> FastAPI:
    """Build the FastAPI app.

    Endpoints:
      GET  /v1/models               — list configured model
      POST /v1/chat/completions     — chat (streaming or not based on `stream`)
      GET  /healthz                 — liveness, returns {"status": "ok"}
    """
```

The `streamer` is injected — the real one will tokenize + call into the batcher (plan 07) + detokenize. For tests, pass a stub.

Validation:
- If `model_id` in the request doesn't match the configured model_id, return 404. (Match OpenAI behavior.)
- If `messages` is empty, return 400.

Response shapes (non-streaming, OpenAI-compatible):

```json
{
  "id": "chatcmpl-...",
  "object": "chat.completion",
  "created": <unix>,
  "model": "<model_id>",
  "choices": [{
    "index": 0,
    "message": {"role": "assistant", "content": "<full text>"},
    "finish_reason": "stop"
  }],
  "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
}
```

For now, you can leave `usage` zeroed — token accounting is a later concern.

### 2. `dserve/serving/stream.py`

```python
import json, time
from typing import AsyncIterator

async def sse_stream(streamer, req, model_id) -> AsyncIterator[bytes]:
    """OpenAI-style SSE.

    Per chunk:
        data: {"id":..., "object":"chat.completion.chunk", ..., "choices":[{"index":0,"delta":{"content":"<chunk>"},"finish_reason":null}]}\n\n

    Final:
        data: {... "choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n
        data: [DONE]\n\n
    """
```

Send the initial chunk with `delta: {"role": "assistant"}` then deltas with `delta: {"content": "<chunk>"}` then the stop chunk + `[DONE]`. Match the OpenAI streaming spec.

### 3. Tests — `tests/test_api.py`

Use `httpx.AsyncClient(transport=httpx.ASGITransport(app=app))` — no network, fast.

Required cases:

- **Stub streamer**: an async function yielding `["Hello", ", ", "world", "!"]`.
- POST with `stream=False`, assert response JSON has `choices[0].message.content == "Hello, world!"`.
- POST with `stream=True`, parse SSE, assert:
  - 4 content delta events (one per stub yield)
  - Final stop event has `finish_reason == "stop"`
  - Final line is `data: [DONE]\n\n`
- GET `/healthz` returns 200 and `{"status": "ok"}`.
- GET `/v1/models` returns the configured model id.
- POST with wrong model id returns 404.
- POST with empty messages returns 400.
- POST with invalid temperature (e.g., 3.0) returns 422 (pydantic validation).

## Acceptance

- `pytest tests/test_api.py -v` — all green.
- Manual smoke: in a Python REPL, build an app with a stub streamer, run `uvicorn`, hit it with `curl localhost:8000/v1/chat/completions -d '{...}'` and observe streamed tokens.
- `ruff check dserve/serving/` — clean.

## Out of scope

- Auth (LAN-only for v0).
- Rate limiting.
- Logprobs, function calling, vision, embeddings.
- Real token generation — that's the batcher's job (plan 07) and CLI wiring (plan 08).

## Notes for the implementer

- Don't import mlx or mlx-lm in this file. The whole point is testability without GPU.
- SSE quirks: each event must end with `\n\n`. Browsers/clients are strict.
- FastAPI handles ASGI streaming via `StreamingResponse(generator, media_type="text/event-stream")`.
- Keep response models tight (pydantic). Reject unknown fields → use `model_config = {"extra": "forbid"}`.
- Don't pre-emptively build a /v1/completions (legacy completions) endpoint. Chat-only.
