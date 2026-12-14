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


def _add_usage(total_usage: dict[str, Any] | None, usage: dict[str, Any] | None) -> dict[str, Any] | None:
    """Add a normalized model-call total to the response total."""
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
    cache_creation = raw.get("cache_creation_input_tokens")
    cache_read = raw.get("cache_read_input_tokens")
    prompt_details = raw.get("prompt_tokens_details", raw.get("input_tokens_details"))
    completion = raw.get("completion_tokens", raw.get("output_tokens"))
    completion_details = raw.get("completion_tokens_details", raw.get("output_tokens_details"))
    total = raw.get("total_tokens")
    if any(
        isinstance(count, bool) or not isinstance(count, int) or count < 0
        for count in (prompt, completion, total, cache_creation, cache_read)
        if count is not None
    ):
        return None
    if prompt is None and completion is None and total is None:
        return None
    if "input_tokens" in raw:
        prompt = (prompt or 0) + (cache_creation or 0) + (cache_read or 0)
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


class _UsageTracker:
    """Accumulate independent usage records and Anthropic message snapshots."""

    def __init__(self) -> None:
        self._total: dict[str, Any] | None = None
        self._anthropic: dict[str, Any] = {}
        self._completion_usage: dict[str, dict[str, Any] | None] = {}

    def _flush_anthropic(self) -> None:
        self._total = _add_usage(self._total, _normalize_usage(self._anthropic))
        self._anthropic = {}

    def _update_anthropic(self, raw: Any) -> None:
        if not isinstance(raw, dict):
            return
        for key, value in raw.items():
            if isinstance(value, dict):
                previous = self._anthropic.get(key)
                self._anthropic[key] = {**(previous if isinstance(previous, dict) else {}), **value}
            elif value is not None:
                self._anthropic[key] = value

    def _flush_completion(self) -> None:
        for usage in self._completion_usage.values():
            self._total = _add_usage(self._total, _normalize_usage(usage))
        self._completion_usage = {}

    def _update_completion(self, chunk: ChatCompletion) -> None:
        if usage := chunk.usage:
            if chunk.choices:  # accumulate usage from regular content chunks
                self._completion_usage[chunk.id] = _add_usage(self._completion_usage.get(chunk.id), usage)
            else:  # Usage-only chunk report final total, so use that instead
                self._completion_usage[chunk.id] = usage

    def add(self, chunk: Any) -> None:
        """Track usage, respecting Anthropic's cumulative message-delta events."""

        # Handle Anthropic's cumulative message-delta events
        meta = getattr(chunk, "meta", None)
        if isinstance(meta, dict):
            event_type = meta.get("type")
            if event_type == "message_start" and isinstance(meta.get("message"), dict):
                self._flush_anthropic()
                self._update_anthropic(meta["message"].get("usage"))
                return
            if event_type == "message_delta":
                self._update_anthropic(meta.get("usage"))
                return
            if event_type == "message_stop":
                self._flush_anthropic()
                return

        # Handle usage repeated for the same ID
        if isinstance(chunk, ChatCompletion):
            self._update_completion(chunk)
            return

        # Count regular usage
        raw = getattr(chunk, "usage", None)
        if not raw and isinstance(meta, dict):
            raw = meta.get("usage")
        self._total = _add_usage(self._total, _normalize_usage(raw))

    def pop(self) -> dict[str, Any] | None:
        """Return and clear the accumulated usage, including an unfinished message."""
        self._flush_anthropic()
        self._flush_completion()
        total, self._total = self._total, None
        return total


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


def _is_usage_only_chunk(chunk: Any, content: str, finish_reason: str | None) -> bool:
    if content != "" or finish_reason is not None or getattr(chunk, "start", False):
        return False
    meta = getattr(chunk, "meta", None)
    return (
        isinstance(meta, dict)
        and meta.get("usage") is not None
        and getattr(chunk, "reasoning", None) is None
        and getattr(chunk, "tool_call_result", None) is None
    )


class _StreamState:
    """Track usage and formatting state shared by synchronous and asynchronous streams."""

    def __init__(self, resp_id: str, model_name: str, chunk_mapper: ChunkMapper, include_usage: bool) -> None:
        self.resp_id = resp_id
        self.model_name = model_name
        self.chunk_mapper = chunk_mapper
        self.created = int(time.time())
        self.usage = _UsageTracker() if include_usage else None
        self.has_non_completion_chunks = False
        self.has_explicit_finish = False
        self._id_locked = False

    def _completion(self, chunk: ChatCompletion) -> Generator[str, None, None]:
        if not self._id_locked:
            self.resp_id = chunk.id
            self.model_name = chunk.model
            self.created = chunk.created
        if not chunk.choices and chunk.usage is not None:
            return
        self._id_locked = True
        yield _completion_to_sse(chunk.model_copy(update={"usage": None}))

    def process(self, chunk: Any) -> Generator[str, None, None]:
        if self.usage is not None:
            self.usage.add(chunk)

        if isinstance(chunk, ChatCompletion):
            yield from self._completion(chunk)
        elif _is_custom_event(chunk):
            yield event_to_sse_msg(chunk.to_event_dict())
        elif (reasoning_text := _extract_reasoning_text(chunk)) is not None:
            self._id_locked = True
            yield _reasoning_chunk_to_sse(reasoning_text, self.resp_id, self.model_name, created=self.created)
            self.has_non_completion_chunks = True
        elif _has_tool_calls(chunk):
            self._id_locked = True
            yield _tool_calls_chunk_to_sse(chunk, self.resp_id, self.model_name, created=self.created)
            self.has_non_completion_chunks = True
            if _get_finish_reason(chunk) is not None:
                self.has_explicit_finish = True
        else:
            finish_reason = _get_finish_reason(chunk)
            content = self.chunk_mapper(chunk)
            if _is_usage_only_chunk(chunk, content, finish_reason):
                return
            self._id_locked = True
            yield create_sse_data_msg(
                resp_id=self.resp_id,
                model_name=self.model_name,
                chunk_content=content,
                finish_reason=finish_reason,
                created=self.created,
            )
            self.has_non_completion_chunks = True
            if finish_reason is not None:
                self.has_explicit_finish = True

    def finish(self) -> Generator[str, None, None]:
        """Emit any required stop and final usage chunks."""
        needs_stop = self.has_non_completion_chunks and not self.has_explicit_finish
        usage = self.usage.pop() if self.usage is not None else None
        if needs_stop:
            yield create_sse_data_msg(
                resp_id=self.resp_id, model_name=self.model_name, finish_reason="stop", created=self.created
            )
        if usage is not None:
            yield create_sse_usage_msg(usage, self.resp_id, self.model_name, created=self.created)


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
        state = _StreamState(resp_id, model_name, chunk_mapper, include_usage)
        for chunk in result:
            yield from state.process(chunk)
        yield from state.finish()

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
        state = _StreamState(resp_id, model_name, chunk_mapper, include_usage)
        async for chunk in result:
            for message in state.process(chunk):
                yield message
        for message in state.finish():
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
