"""FastAPI app: OpenAI-compatible chat completions, models, and health."""

from __future__ import annotations

import time
from typing import AsyncIterator, Callable, Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from dserve.serving.stream import sse_stream


class APIModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Message(APIModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatCompletionRequest(APIModel):
    model: str
    messages: list[Message]
    max_tokens: int = Field(512, ge=1, le=8192)
    temperature: float = Field(0.0, ge=0.0, le=2.0)
    top_p: float = Field(1.0, ge=0.0, le=1.0)
    stream: bool = False
    stop: list[str] | None = None


TokenStreamer = Callable[[ChatCompletionRequest], AsyncIterator[str]]


def create_app(*, streamer: TokenStreamer, model_id: str) -> FastAPI:
    """Build the FastAPI app."""

    app = FastAPI()

    @app.get("/healthz")
    async def healthz() -> JSONResponse:
        return JSONResponse({"status": "ok"})

    @app.get("/v1/models")
    async def list_models() -> JSONResponse:
        return JSONResponse(
            {
                "object": "list",
                "data": [
                    {
                        "id": model_id,
                        "object": "model",
                        "created": 0,
                        "owned_by": "dserve",
                    }
                ],
            }
        )

    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatCompletionRequest):
        if req.model != model_id:
            raise HTTPException(status_code=404, detail="model not found")
        if not req.messages:
            raise HTTPException(status_code=400, detail="messages must not be empty")

        if req.stream:
            return StreamingResponse(
                sse_stream(streamer, req, model_id),
                media_type="text/event-stream",
            )

        chunks: list[str] = []
        async for chunk in streamer(req):
            chunks.append(chunk)

        return JSONResponse(_chat_completion(req, model_id, "".join(chunks)))

    return app


def _chat_completion(req: ChatCompletionRequest, model_id: str, content: str) -> dict:
    return {
        "id": f"chatcmpl-{uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model_id,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }
