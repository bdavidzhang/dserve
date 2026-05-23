"""SSE encoding for OpenAI-style streamed chat completions."""

from __future__ import annotations

import json
import time
from typing import Any, AsyncIterator
from uuid import uuid4


async def sse_stream(streamer, req, model_id) -> AsyncIterator[bytes]:
    """OpenAI-style SSE."""

    completion_id = f"chatcmpl-{uuid4().hex}"
    created = int(time.time())

    yield _event(
        {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_id,
            "choices": [
                {"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}
            ],
        }
    )

    async for chunk in streamer(req):
        yield _event(
            {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_id,
                "choices": [
                    {"index": 0, "delta": {"content": chunk}, "finish_reason": None}
                ],
            }
        )

    yield _event(
        {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_id,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        }
    )
    yield b"data: [DONE]\n\n"


def _event(payload: dict[str, Any]) -> bytes:
    return f"data: {json.dumps(payload, separators=(',', ':'))}\n\n".encode()
