import json
from collections.abc import AsyncGenerator, Generator

import httpx
import pytest
from fastapi import FastAPI
from haystack.dataclasses import ReasoningContent, StreamingChunk
from haystack.dataclasses.streaming_chunk import ToolCallDelta
from httpx import ASGITransport
from openai import AsyncOpenAI

from fastapi_openai_compat import CompletionResult, create_openai_router

USAGE1 = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
USAGE2 = {
    "prompt_tokens": 0,
    "completion_tokens": 10,
    "total_tokens": 10,
    "prompt_tokens_details": {"cached_tokens": 10},
}
USAGE = {
    "prompt_tokens": 10,
    "completion_tokens": 15,
    "total_tokens": 25,
    "prompt_tokens_details": {"cached_tokens": 10},
}


def _chunks() -> list[StreamingChunk]:
    return [
        StreamingChunk(content="", reasoning=ReasoningContent(reasoning_text="think"), index=0),
        StreamingChunk(content="Let me look this up. ", index=1),
        StreamingChunk(
            content="",
            tool_calls=[ToolCallDelta(index=0, tool_name="f", arguments="{}", id="call_1")],
            index=2,
            meta={"usage": USAGE1},
        ),
        StreamingChunk(content="", reasoning=ReasoningContent(reasoning_text="think"), index=3),
        StreamingChunk(content="The answer is 42. ", index=4),
        StreamingChunk(content="", finish_reason="stop", meta={"usage": USAGE2, "extra": 1}),
    ]


def _app() -> FastAPI:
    def sync_gen() -> Generator[StreamingChunk, None, None]:
        yield from _chunks()

    async def async_gen() -> AsyncGenerator[StreamingChunk, None]:
        for c in _chunks():
            yield c

    def run_completion(model: str, messages: list[dict], body: dict) -> CompletionResult:
        return sync_gen() if model == "sync" else async_gen()

    app = FastAPI()
    app.include_router(create_openai_router(list_models=lambda: ["sync", "async"], run_completion=run_completion))
    return app


@pytest.fixture()
async def http_client():
    client = httpx.AsyncClient(transport=ASGITransport(app=_app()), base_url="http://testserver")
    yield client
    await client.aclose()


async def _events(http_client: httpx.AsyncClient, model: str, stream_options: dict | None) -> list[dict]:
    body: dict = {"model": model, "messages": [{"role": "user", "content": "hi"}], "stream": True}
    if stream_options is not None:
        body["stream_options"] = stream_options
    response = await http_client.post("/v1/chat/completions", json=body)
    assert response.status_code == 200
    return [json.loads(line[len("data: ") :]) for line in response.text.splitlines() if line.startswith("data: ")]


@pytest.mark.parametrize("model", ["sync", "async"])
@pytest.mark.parametrize("stream_options", [None, {}, {"include_usage": False}])
async def test_usage_not_emitted_unless_requested(http_client, model, stream_options):
    events = await _events(http_client, model, stream_options)
    assert events
    assert all(e["choices"] for e in events)
    assert all(e.get("usage") is None for e in events)


@pytest.mark.parametrize("model", ["sync", "async"])
async def test_usage_final_chunk_when_requested(http_client, model):
    events = await _events(http_client, model, {"include_usage": True})
    *regular, final = events
    assert all(e["choices"] for e in regular)
    assert all(e.get("usage") is None for e in regular)
    assert regular[-1]["choices"][0]["finish_reason"] == "stop"
    assert final["choices"] == []
    assert final["object"] == "chat.completion.chunk"
    assert final["usage"] == USAGE


@pytest.mark.parametrize("model", ["sync", "async"])
@pytest.mark.parametrize("include_usage", [True, False])
async def test_usage_with_openai_sdk(http_client, model, include_usage):
    client = AsyncOpenAI(api_key="k", base_url="http://testserver/v1", http_client=http_client)
    stream = await client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        stream_options={"include_usage": include_usage},
    )
    chunks = [c async for c in stream]
    if include_usage:
        assert chunks[-1].choices == []
        assert chunks[-1].usage is not None
        assert chunks[-1].usage.total_tokens == USAGE["total_tokens"]
        assert chunks[-1].usage.prompt_tokens == USAGE["prompt_tokens"]
        assert chunks[-1].usage.completion_tokens == USAGE["completion_tokens"]
        assert all(c.usage is None for c in chunks[:-1])
    else:
        assert all(c.usage is None and c.choices for c in chunks)


async def test_usage_normalized(http_client):
    from fastapi_openai_compat.chat_completions.streaming import _normalize_usage

    assert _normalize_usage({"input_tokens": 3, "output_tokens": 4, "input_tokens_details": {"cached_tokens": 5}}) == {
        "prompt_tokens": 3,
        "completion_tokens": 4,
        "total_tokens": 7,
        "prompt_tokens_details": {"cached_tokens": 5},
    }
    assert _normalize_usage({"prompt_tokens": 1, "junk": "x", "total_tokens": 1}) == {
        "prompt_tokens": 1,
        "completion_tokens": 0,
        "total_tokens": 1,
    }
    assert _normalize_usage({"junk": 1}) is None
    assert _normalize_usage("nope") is None


@pytest.mark.parametrize("key", ["prompt_tokens", "completion_tokens", "total_tokens"])
@pytest.mark.parametrize("value", ["7", True, -1, 1.5, [], {}])
def test_invalid_token_counts_are_rejected(key, value, caplog):
    from fastapi_openai_compat.chat_completions.streaming import _normalize_usage

    raw = {"prompt_tokens": 7, "completion_tokens": 2, key: value}
    assert _normalize_usage(raw) is None


def test_invalid_detail_counts_are_omitted(caplog):
    from fastapi_openai_compat.chat_completions.streaming import _normalize_usage

    raw = {
        "prompt_tokens": 7,
        "completion_tokens": 2,
        "prompt_tokens_details": {"cached_tokens": 3, "bad": "7", "boolean": True, "negative": -1},
        "completion_tokens_details": {"reasoning_tokens": 1, "bad": []},
    }
    assert _normalize_usage(raw) == {
        "prompt_tokens": 7,
        "completion_tokens": 2,
        "total_tokens": 9,
        "prompt_tokens_details": {"cached_tokens": 3},
        "completion_tokens_details": {"reasoning_tokens": 1},
    }
