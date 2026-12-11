"""Chat Completions streaming helpers."""

import json
import time
from collections.abc import AsyncGenerator, Generator
from typing import Any

from fastapi.responses import StreamingResponse

from fastapi_openai_compat._shared import ChunkMapper, _extract_reasoning_text, _is_custom_event, default_chunk_mapper
from fastapi_openai_compat.chat_completions.models import ChatCompletion, Choice, Message


def event_to_sse_msg(data: dict) -> str:
    """
    Format an arbitrary event dict as an SSE message.

    Useful for sending custom event payloads alongside chat completion chunks.
    """
    event_payload = {"event": data}
    return f"data: {json.dumps(event_payload)}\n\n"


def create_sse_data_msg(
    resp_id: str,
    model_name: str,
    chunk_content: str = "",
    finish_reason: str | None = None,
    created: int | None = None,
) -> str:
    """Format a single chat completion chunk as an SSE data message."""
    response = ChatCompletion(
        id=resp_id,
        object="chat.completion.chunk",
        created=created if created is not None else int(time.time()),
        model=model_name,
        choices=[Choice(index=0, delta=Message(role="assistant", content=chunk_content), finish_reason=finish_reason)],
    )
    return f"data: {response.model_dump_json()}\n\n"


def create_sse_usage_msg(usage: dict[str, Any], resp_id: str, model_name: str, created: int | None = None) -> str:
    """Build the final usage-only chunk (``choices: []``) for ``stream_options.include_usage``."""
    response = ChatCompletion(
        id=resp_id,
        object="chat.completion.chunk",
        created=created if created is not None else int(time.time()),
        model=model_name,
        choices=[],
        usage=usage,
    )
    return f"data: {response.model_dump_json()}\n\n"


def _completion_to_sse(completion: ChatCompletion) -> str:
    """Serialize a pre-built ChatCompletion chunk to an SSE data message."""
    return f"data: {completion.model_dump_json()}\n\n"


def _has_tool_calls(chunk: Any) -> bool:
    """Check if a chunk carries tool call deltas (duck typing)."""
    tool_calls = getattr(chunk, "tool_calls", None)
    return tool_calls is not None and len(tool_calls) > 0


def _get_finish_reason(chunk: Any) -> str | None:
    """Extract finish_reason from a chunk via duck typing."""
    return getattr(chunk, "finish_reason", None)


def _get_usage_cumulative(total_usage: dict[str, Any] | None, chunk: Any) -> dict[str, Any] | None:
    """
    Extract, normalize and add usage information from a chunk.

    Usage from multiple chunks (e.g. from an agent / tool-calling loop) is cumulated.
    """
    raw = getattr(chunk, "usage", None)
    if not raw:
        meta = getattr(chunk, "meta", None)
        raw = meta.get("usage") if isinstance(meta, dict) else None
    usage = _normalize_usage(raw)

    if total_usage is None:
        total_usage = usage

    elif usage is not None:
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            total_usage[key] = total_usage.get(key, 0) + usage.get(key, 0)
        for key in ("prompt_tokens_details", "completion_tokens_details"):
            for detail_key, value in usage.get(key, {}).items():
                if key not in total_usage:
                    total_usage[key] = {}
                total_usage[key][detail_key] = total_usage[key].get(detail_key, 0) + value

    return total_usage


def _normalize_usage(raw: Any) -> dict[str, Any] | None:
    """
    Map provider usage metadata onto the OpenAI usage keys.

    Accepts OpenAI-style (``prompt_tokens``/``completion_tokens``) and
    Anthropic-style (``input_tokens``/``output_tokens``) mappings or objects with
    ``model_dump()``. Returns ``None`` if no token counts can be determined.
    """
    if hasattr(raw, "model_dump"):
        raw = raw.model_dump()
    if not isinstance(raw, dict):
        return None
    prompt = raw.get("prompt_tokens", raw.get("input_tokens"))
    prompt_details = raw.get("prompt_tokens_details", raw.get("input_tokens_details"))
    completion = raw.get("completion_tokens", raw.get("output_tokens"))
    completion_details = raw.get("completion_tokens_details", raw.get("output_tokens_details"))
    total = raw.get("total_tokens")
    if any(
        isinstance(count, bool) or not isinstance(count, int) or count < 0
        for count in (prompt, completion, total)
        if count is not None
    ):
        return None
    if prompt is None and completion is None and total is None:
        return None
    if total is None:
        total = (prompt or 0) + (completion or 0)
    usage: dict[str, Any] = {
        "prompt_tokens": prompt if prompt is not None else max(total - (completion or 0), 0),
        "completion_tokens": completion if completion is not None else max(total - (prompt or 0), 0),
        "total_tokens": total,
    }
    for key, details in (("prompt_tokens_details", prompt_details), ("completion_tokens_details", completion_details)):
        if isinstance(details, dict):
            usage[key] = {k: v for k, v in details.items() if not isinstance(v, bool) and isinstance(v, int) and v >= 0}
    return usage


def _tool_call_delta_to_openai(tc: Any) -> dict[str, Any]:
    """Convert a ToolCallDelta-like object to OpenAI wire format via duck typing."""
    result: dict[str, Any] = {
        "index": getattr(tc, "index", 0),
        "type": "function",
        "function": {},
    }
    tc_id = getattr(tc, "id", None)
    if tc_id is not None:
        result["id"] = tc_id
    tool_name = getattr(tc, "tool_name", None) or getattr(tc, "name", None)
    if tool_name is not None:
        result["function"]["name"] = tool_name
    arguments = getattr(tc, "arguments", None)
    if arguments is not None:
        result["function"]["arguments"] = arguments
    return result


def _reasoning_chunk_to_sse(reasoning_text: str, resp_id: str, model_name: str, created: int | None = None) -> str:
    """Build an SSE message with reasoning content on the delta."""
    response = ChatCompletion(
        id=resp_id,
        object="chat.completion.chunk",
        created=created if created is not None else int(time.time()),
        model=model_name,
        choices=[
            Choice(
                index=0,
                delta=Message(role="assistant", content=None, reasoning_content=reasoning_text),
            )
        ],
    )
    return f"data: {response.model_dump_json()}\n\n"


def _tool_calls_chunk_to_sse(chunk: Any, resp_id: str, model_name: str, created: int | None = None) -> str:
    """Build an SSE message from a chunk carrying tool call deltas."""
    tool_calls_openai = [_tool_call_delta_to_openai(tc) for tc in chunk.tool_calls]
    finish_reason = _get_finish_reason(chunk)
    response = ChatCompletion(
        id=resp_id,
        object="chat.completion.chunk",
        created=created if created is not None else int(time.time()),
        model=model_name,
        choices=[
            Choice(
                index=0,
                delta=Message(role="assistant", content=None, tool_calls=tool_calls_openai),
                finish_reason=finish_reason,
            )
        ],
    )
    return f"data: {response.model_dump_json()}\n\n"


def _final_messages(
    needs_stop: bool, usage: dict[str, Any] | None, resp_id: str, model_name: str, created: int
) -> Generator[str, None, None]:
    """Yield the stream-finalization messages: the finish reason if stop is needed, then the optional usage chunk."""
    if needs_stop:
        yield create_sse_data_msg(resp_id=resp_id, model_name=model_name, finish_reason="stop", created=created)
    if usage is not None:
        yield create_sse_usage_msg(usage, resp_id, model_name, created=created)


def create_sync_streaming_response(
    result: Generator[Any, None, None],
    resp_id: str,
    model_name: str,
    chunk_mapper: ChunkMapper = default_chunk_mapper,
    include_usage: bool = False,
) -> StreamingResponse:
    """
    Wrap a synchronous generator of chunks into an SSE StreamingResponse.

    Handles five chunk types automatically:

    * ``ChatCompletion`` objects are serialized directly.
    * Objects with a ``to_event_dict()`` method are serialized as custom SSE
      events (e.g. Open WebUI status/notification events).
    * Chunks with a ``reasoning`` attribute (e.g. Haystack ``StreamingChunk``
      with ``ReasoningContent``) emit ``reasoning_content`` on the delta.
    * Chunks with a ``tool_calls`` attribute (e.g. Haystack ``StreamingChunk``)
      are converted to OpenAI-format tool call deltas.
    * All other chunks are mapped to text via ``chunk_mapper``.

    A ``finish_reason`` attribute on any non-``ChatCompletion`` chunk is
    propagated to the SSE message.  A final ``finish_reason="stop"`` sentinel
    is appended only when no chunk already carried a finish reason.
    Custom events do not affect finish reason tracking.

    When ``include_usage`` is true one extra chunk with ``choices: []`` and
    the normalized cumulated token usage is emitted after the final finish chunk.
    """

    def stream_chunks() -> Generator[str, None, None]:
        created = int(time.time())
        has_non_completion_chunks = False
        has_explicit_finish = False
        total_usage: dict[str, Any] | None = None
        for chunk in result:
            if include_usage:
                total_usage = _get_usage_cumulative(total_usage, chunk)
            if isinstance(chunk, ChatCompletion):
                yield _completion_to_sse(chunk)
            elif _is_custom_event(chunk):
                yield event_to_sse_msg(chunk.to_event_dict())
            elif (reasoning_text := _extract_reasoning_text(chunk)) is not None:
                yield _reasoning_chunk_to_sse(reasoning_text, resp_id, model_name, created=created)
                has_non_completion_chunks = True
            elif _has_tool_calls(chunk):
                yield _tool_calls_chunk_to_sse(chunk, resp_id, model_name, created=created)
                has_non_completion_chunks = True
                if _get_finish_reason(chunk) is not None:
                    has_explicit_finish = True
            else:
                finish_reason = _get_finish_reason(chunk)
                yield create_sse_data_msg(
                    resp_id=resp_id,
                    model_name=model_name,
                    chunk_content=chunk_mapper(chunk),
                    finish_reason=finish_reason,
                    created=created,
                )
                has_non_completion_chunks = True
                if finish_reason is not None:
                    has_explicit_finish = True
        yield from _final_messages(
            has_non_completion_chunks and not has_explicit_finish,
            total_usage if include_usage else None,
            resp_id,
            model_name,
            created,
        )

    return StreamingResponse(stream_chunks(), media_type="text/event-stream")


def create_async_streaming_response(
    result: AsyncGenerator[Any, None],
    resp_id: str,
    model_name: str,
    chunk_mapper: ChunkMapper = default_chunk_mapper,
    include_usage: bool = False,
) -> StreamingResponse:
    """
    Wrap an asynchronous generator of chunks into an SSE StreamingResponse.

    Handles five chunk types automatically:

    * ``ChatCompletion`` objects are serialized directly.
    * Objects with a ``to_event_dict()`` method are serialized as custom SSE
      events (e.g. Open WebUI status/notification events).
    * Chunks with a ``reasoning`` attribute (e.g. Haystack ``StreamingChunk``
      with ``ReasoningContent``) emit ``reasoning_content`` on the delta.
    * Chunks with a ``tool_calls`` attribute (e.g. Haystack ``StreamingChunk``)
      are converted to OpenAI-format tool call deltas.
    * All other chunks are mapped to text via ``chunk_mapper``.

    A ``finish_reason`` attribute on any non-``ChatCompletion`` chunk is
    propagated to the SSE message.  A final ``finish_reason="stop"`` sentinel
    is appended only when no chunk already carried a finish reason.
    Custom events do not affect finish reason tracking.

    When ``include_usage`` is true one extra chunk with ``choices: []`` and
    the normalized cumulated token usage is emitted after the final finish chunk.
    """

    async def stream_chunks_async() -> AsyncGenerator[str, None]:
        created = int(time.time())
        has_non_completion_chunks = False
        has_explicit_finish = False
        total_usage: dict[str, Any] | None = None
        async for chunk in result:
            if include_usage:
                total_usage = _get_usage_cumulative(total_usage, chunk)
            if isinstance(chunk, ChatCompletion):
                yield _completion_to_sse(chunk)
            elif _is_custom_event(chunk):
                yield event_to_sse_msg(chunk.to_event_dict())
            elif (reasoning_text := _extract_reasoning_text(chunk)) is not None:
                yield _reasoning_chunk_to_sse(reasoning_text, resp_id, model_name, created=created)
                has_non_completion_chunks = True
            elif _has_tool_calls(chunk):
                yield _tool_calls_chunk_to_sse(chunk, resp_id, model_name, created=created)
                has_non_completion_chunks = True
                if _get_finish_reason(chunk) is not None:
                    has_explicit_finish = True
            else:
                finish_reason = _get_finish_reason(chunk)
                yield create_sse_data_msg(
                    resp_id=resp_id,
                    model_name=model_name,
                    chunk_content=chunk_mapper(chunk),
                    finish_reason=finish_reason,
                    created=created,
                )
                has_non_completion_chunks = True
                if finish_reason is not None:
                    has_explicit_finish = True
        for message in _final_messages(
            has_non_completion_chunks and not has_explicit_finish,
            total_usage if include_usage else None,
            resp_id,
            model_name,
            created,
        ):
            yield message

    return StreamingResponse(stream_chunks_async(), media_type="text/event-stream")


def chat_completion_response(result: str, resp_id: str, model_name: str) -> ChatCompletion:
    """Create a non-streaming chat completion response from a plain string result."""
    return ChatCompletion(
        id=resp_id,
        object="chat.completion",
        created=int(time.time()),
        model=model_name,
        choices=[Choice(index=0, message=Message(role="assistant", content=result), finish_reason="stop")],
    )


__all__ = [
    "ChunkMapper",
    "chat_completion_response",
    "create_async_streaming_response",
    "create_sse_data_msg",
    "create_sync_streaming_response",
    "default_chunk_mapper",
    "event_to_sse_msg",
]
