from __future__ import annotations

import json
from typing import AsyncIterator

import httpx
import pytest

from dserve.serving.api import ChatCompletionRequest, create_app


MODEL_ID = "mlx-community/gpt-oss-20b-MXFP4-Q4"


async def stub_streamer(req: ChatCompletionRequest) -> AsyncIterator[str]:
    for chunk in ["Hello", ", ", "world", "!"]:
        yield chunk


@pytest.fixture()
def app():
    return create_app(streamer=stub_streamer, model_id=MODEL_ID)


@pytest.fixture()
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture()
async def client(app):
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    ) as http_client:
        yield http_client


def chat_payload(**overrides):
    payload = {
        "model": MODEL_ID,
        "messages": [{"role": "user", "content": "Say hello"}],
    }
    payload.update(overrides)
    return payload


@pytest.mark.anyio
async def test_chat_completion_non_streaming(client: httpx.AsyncClient) -> None:
    response = await client.post("/v1/chat/completions", json=chat_payload(stream=False))

    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "chat.completion"
    assert body["model"] == MODEL_ID
    assert body["choices"][0]["message"]["content"] == "Hello, world!"
    assert body["choices"][0]["finish_reason"] == "stop"
    assert body["usage"] == {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
    }


@pytest.mark.anyio
async def test_chat_completion_streaming_sse(client: httpx.AsyncClient) -> None:
    response = await client.post("/v1/chat/completions", json=chat_payload(stream=True))

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")

    events = response.text.split("\n\n")
    lines = [event for event in events if event]
    assert lines[-1] == "data: [DONE]"

    payloads = [
        json.loads(line.removeprefix("data: "))
        for line in lines[:-1]
    ]
    content_events = [
        payload
        for payload in payloads
        if "content" in payload["choices"][0]["delta"]
    ]
    stop_event = payloads[-1]

    assert [event["choices"][0]["delta"]["content"] for event in content_events] == [
        "Hello",
        ", ",
        "world",
        "!",
    ]
    assert payloads[0]["choices"][0]["delta"] == {"role": "assistant"}
    assert stop_event["choices"][0]["finish_reason"] == "stop"
    assert stop_event["choices"][0]["delta"] == {}
    assert response.text.endswith("data: [DONE]\n\n")


@pytest.mark.anyio
async def test_healthz(client: httpx.AsyncClient) -> None:
    response = await client.get("/healthz")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


@pytest.mark.anyio
async def test_list_models(client: httpx.AsyncClient) -> None:
    response = await client.get("/v1/models")

    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "list"
    assert body["data"][0]["id"] == MODEL_ID


@pytest.mark.anyio
async def test_wrong_model_returns_404(client: httpx.AsyncClient) -> None:
    response = await client.post(
        "/v1/chat/completions",
        json=chat_payload(model="other-model"),
    )

    assert response.status_code == 404


@pytest.mark.anyio
async def test_empty_messages_returns_400(client: httpx.AsyncClient) -> None:
    response = await client.post(
        "/v1/chat/completions",
        json=chat_payload(messages=[]),
    )

    assert response.status_code == 400


@pytest.mark.anyio
async def test_invalid_temperature_returns_422(client: httpx.AsyncClient) -> None:
    response = await client.post(
        "/v1/chat/completions",
        json=chat_payload(temperature=3.0),
    )

    assert response.status_code == 422
