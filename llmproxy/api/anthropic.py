"""Anthropic Messages API compatibility surface (``/v1/messages``).

Exposes ``POST /v1/messages`` and ``POST /v1/messages/count_tokens`` so
Anthropic-protocol clients (Claude Code, the Agent SDK, ``claude -p`` with an
API key) can connect to LLMProxy directly. Requests are translated into the
internal OpenAI-compatible ``ChatCompletionRequest`` and executed through the
same model resolution, rule overrides, account selection, failover, proxy
pools, usage, and request logging machinery as ``/v1/chat/completions``;
responses are translated back into Anthropic Messages format, including the
full SSE event stream (``message_start``, ``content_block_*``,
``message_delta``, ``message_stop``).

Assistant thinking is surfaced as ``thinking`` content blocks without a
signature. Clients that round-trip unsigned blocks back are still safe: the
Anthropic provider templates filter non-replayable blocks and replay the signed
blocks they cached on the proxy side for the current tool loop.
"""

from __future__ import annotations

import json
import time
import uuid
from typing import Any, AsyncIterator, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from llmproxy.api.router import (
    _authenticate_local_api_key,
    _calc_prompt_tokens,
    _close_stream,
    _execute_non_streaming,
    _open_primed_stream,
    _record_stream_error,
    _record_success,
    _resolve_execution_target,
    _safe_float,
    _sse_headers,
    _usage_cache_tokens,
)
from llmproxy.core.multimodal import drop_empty_assistant_messages, normalize_message_content
from llmproxy.schemas import (
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
)

router = APIRouter(prefix="/v1")

# HTTP status -> Anthropic error type mapping.
_ERROR_TYPES = {
    400: "invalid_request_error",
    401: "authentication_error",
    403: "permission_error",
    404: "invalid_request_error",
    413: "invalid_request_error",
    422: "invalid_request_error",
    429: "rate_limit_error",
    500: "api_error",
    502: "api_error",
    503: "overloaded_error",
    504: "api_error",
}

# OpenAI finish_reason -> Anthropic stop_reason.
_STOP_REASONS = {
    "stop": "end_turn",
    "length": "max_tokens",
    "tool_calls": "tool_use",
    "function_call": "tool_use",
    "content_filter": "end_turn",
}

_THINKING_BUDGET_LEVELS: List[tuple[int, str]] = [
    (32768, "xhigh"),
    (16384, "high"),
    (4096, "medium"),
    (0, "low"),
]


# ---------------------------------------------------------------------------
# Request translation: Anthropic Messages -> internal ChatCompletionRequest
# ---------------------------------------------------------------------------


def _text_part(block: Dict[str, Any]) -> Dict[str, Any]:
    """Convert an Anthropic text block into an OpenAI text part."""
    part: Dict[str, Any] = {"type": "text", "text": str(block.get("text") or "")}
    if block.get("cache_control"):
        part["cache_control"] = block["cache_control"]
    return part


def _image_part(block: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Convert an Anthropic image block into an OpenAI image_url part."""
    source = block.get("source") or {}
    url: Optional[str] = None
    if source.get("type") == "url":
        url = source.get("url")
    elif source.get("type") == "base64" and source.get("data"):
        media_type = source.get("media_type") or "image/png"
        url = f"data:{media_type};base64,{source['data']}"
    if not url:
        return None
    part: Dict[str, Any] = {"type": "image_url", "image_url": {"url": url}}
    if block.get("cache_control"):
        part["cache_control"] = block["cache_control"]
    return part


def _tool_result_message(block: Dict[str, Any]) -> ChatMessage:
    """Convert an Anthropic ``tool_result`` block into an OpenAI tool message."""
    tool_use_id = str(block.get("tool_use_id") or "call_unknown")
    raw = block.get("content")
    out: Any = ""
    if isinstance(raw, str):
        out = raw
    elif isinstance(raw, list):
        parts: List[Dict[str, Any]] = []
        for item in raw:
            if isinstance(item, str):
                parts.append({"type": "text", "text": item})
            elif isinstance(item, dict):
                item_type = str(item.get("type") or "").lower()
                if item_type == "text":
                    parts.append(_text_part(item))
                elif item_type == "image":
                    part = _image_part(item)
                    if part:
                        parts.append(part)
        out = parts or ""
    if block.get("is_error"):
        prefix = "Tool call failed: "
        if isinstance(out, str):
            out = prefix + out
        elif isinstance(out, list) and out and out[0].get("type") == "text":
            out[0]["text"] = prefix + str(out[0].get("text") or "")
    return ChatMessage(role="tool", tool_call_id=tool_use_id, content=out)


def _translate_messages(payload: Dict[str, Any]) -> List[ChatMessage]:
    """Translate the Anthropic ``system`` and ``messages`` fields."""
    messages: List[ChatMessage] = []

    system = payload.get("system")
    if isinstance(system, str) and system:
        messages.append(ChatMessage(role="system", content=system))
    elif isinstance(system, list):
        blocks = [_text_part(b) for b in system if isinstance(b, dict)]
        if blocks:
            messages.append(ChatMessage(role="system", content=blocks))

    for msg in payload.get("messages") or []:
        if not isinstance(msg, dict):
            continue
        role = "assistant" if msg.get("role") == "assistant" else "user"
        content = msg.get("content")

        if not isinstance(content, list):
            text = content if isinstance(content, str) else ""
            if text:
                messages.append(ChatMessage(role=role, content=text))
            continue

        text_parts: List[Dict[str, Any]] = []
        thinking_blocks: List[Dict[str, Any]] = []
        tool_calls: List[Dict[str, Any]] = []
        tool_messages: List[ChatMessage] = []

        for block in content:
            if isinstance(block, str):
                text_parts.append({"type": "text", "text": block})
                continue
            if not isinstance(block, dict):
                continue
            block_type = str(block.get("type") or "").lower()
            if block_type == "text":
                text_parts.append(_text_part(block))
            elif block_type == "image":
                part = _image_part(block)
                if part:
                    text_parts.append(part)
            elif block_type in ("thinking", "redacted_thinking"):
                thinking_blocks.append(dict(block))
            elif block_type == "tool_use":
                tool_calls.append(
                    {
                        "id": str(block.get("id") or f"toolu_{uuid.uuid4().hex[:12]}"),
                        "type": "function",
                        "function": {
                            "name": str(block.get("name") or ""),
                            "arguments": json.dumps(block.get("input") or {}),
                        },
                    }
                )
            elif block_type == "tool_result":
                tool_messages.append(_tool_result_message(block))

        if role == "assistant":
            assistant = ChatMessage(
                role="assistant",
                content=text_parts or "",
                tool_calls=tool_calls or None,
            )
            if thinking_blocks:
                # Extra field: the Anthropic provider templates replay signed
                # blocks from here and filter out non-replayable ones.
                assistant.thinking_blocks = thinking_blocks
            if text_parts or tool_calls or thinking_blocks:
                messages.append(assistant)
        else:
            if text_parts:
                messages.append(ChatMessage(role="user", content=text_parts))
            messages.extend(tool_messages)

    return messages


def anthropic_tools_to_openai(tools: Any) -> List[Dict[str, Any]]:
    """Convert Anthropic ``tools`` entries into OpenAI function tools."""
    converted: List[Dict[str, Any]] = []
    for tool in tools or []:
        if not isinstance(tool, dict):
            continue
        if "input_schema" in tool or tool.get("type") in ("custom", "text"):
            function: Dict[str, Any] = {
                "name": str(tool.get("name") or ""),
                "parameters": tool.get("input_schema")
                or {"type": "object", "properties": {}},
            }
            if tool.get("description"):
                function["description"] = tool["description"]
            entry: Dict[str, Any] = {"type": "function", "function": function}
            if tool.get("cache_control"):
                entry["cache_control"] = tool["cache_control"]
            converted.append(entry)
        else:
            converted.append(tool)
    return converted


def _translate_tool_choice(raw: Any) -> Optional[Any]:
    """Convert an Anthropic ``tool_choice`` into the OpenAI equivalent."""
    if isinstance(raw, dict):
        choice_type = str(raw.get("type") or "").lower()
        if choice_type == "auto":
            return "auto"
        if choice_type == "any":
            return "required"
        if choice_type in ("none", "disabled"):
            return "none"
        if choice_type == "tool" and raw.get("name"):
            return {"type": "function", "function": {"name": raw["name"]}}
        return "auto"
    if isinstance(raw, str):
        return raw
    return None


def _thinking_to_effort(thinking: Any) -> Optional[str]:
    """Map an Anthropic ``thinking`` config onto a reasoning effort level."""
    if not isinstance(thinking, dict):
        return None
    if thinking.get("type") == "enabled":
        try:
            budget = int(thinking.get("budget_tokens") or 0)
        except (TypeError, ValueError):
            budget = 0
        for minimum, level in _THINKING_BUDGET_LEVELS:
            if budget >= minimum:
                return level
        return "low"
    if thinking.get("type") == "disabled":
        return "none"
    return None


def anthropic_request_to_chat(payload: Dict[str, Any]) -> ChatCompletionRequest:
    """Build the internal chat request from a raw Anthropic Messages payload."""
    chat: Dict[str, Any] = {
        "model": str(payload.get("model") or ""),
        "messages": _translate_messages(payload),
        "max_tokens": payload.get("max_tokens") or 4096,
        "stream": bool(payload.get("stream")),
    }
    if payload.get("temperature") is not None:
        chat["temperature"] = payload["temperature"]
    if payload.get("top_p") is not None:
        chat["top_p"] = payload["top_p"]
    if payload.get("stop_sequences"):
        chat["stop"] = payload["stop_sequences"]
    if chat["stream"]:
        # Always ask upstream for usage so token counts reach the dashboard
        # even though Anthropic clients never send OpenAI stream options.
        chat["stream_options"] = {"include_usage": True}
    metadata = payload.get("metadata")
    if isinstance(metadata, dict) and metadata.get("user_id"):
        chat["user"] = str(metadata["user_id"])
    tools = anthropic_tools_to_openai(payload.get("tools"))
    if tools:
        chat["tools"] = tools
    choice = _translate_tool_choice(payload.get("tool_choice"))
    if choice is not None:
        chat["tool_choice"] = choice
    effort = _thinking_to_effort(payload.get("thinking"))
    if effort:
        chat["reasoning_effort"] = effort
    return ChatCompletionRequest.model_validate(chat)


# ---------------------------------------------------------------------------
# Response translation: ChatCompletionResponse -> Anthropic message
# ---------------------------------------------------------------------------


def _map_stop_reason(finish_reason: Optional[str]) -> str:
    if not finish_reason:
        return "end_turn"
    return _STOP_REASONS.get(finish_reason, "end_turn")


def _assistant_content_blocks(message: ChatMessage) -> List[Dict[str, Any]]:
    """Build Anthropic content blocks from an internal assistant message."""
    blocks: List[Dict[str, Any]] = []
    if isinstance(message.content, list):
        for part in message.content:
            if isinstance(part, dict):
                if part.get("type") == "text" or "text" in part:
                    blocks.append({"type": "text", "text": str(part.get("text") or "")})
    elif isinstance(message.content, str) and message.content:
        blocks.append({"type": "text", "text": message.content})
    elif message.content is None and not getattr(message, "tool_calls", None):
        blocks.append({"type": "text", "text": ""})
    for tool_call in getattr(message, "tool_calls", None) or []:
        function = tool_call.get("function") or {}
        raw_args = function.get("arguments")
        if isinstance(raw_args, str):
            try:
                args: Dict[str, Any] = json.loads(raw_args)
            except (TypeError, ValueError):
                args = {}
        else:
            args = raw_args or {}
        blocks.append(
            {
                "type": "tool_use",
                "id": tool_call.get("id") or f"toolu_{uuid.uuid4().hex[:12]}",
                "name": function.get("name", ""),
                "input": args,
            }
        )
    return blocks


def chat_response_to_anthropic(
    response: ChatCompletionResponse,
    model: str,
) -> Dict[str, Any]:
    """Translate a chat completion response into an Anthropic message object."""
    choice = response.choices[0] if response.choices else None
    message = choice.message if choice else ChatMessage(role="assistant", content="")
    usage = response.usage
    usage_obj: Dict[str, Any] = {
        "input_tokens": int(usage.prompt_tokens or 0) if usage else 0,
        "output_tokens": int(usage.completion_tokens or 0) if usage else 0,
    }
    if usage:
        if usage.cache_read_input_tokens is not None:
            usage_obj["cache_read_input_tokens"] = int(usage.cache_read_input_tokens)
        if usage.cache_creation_input_tokens is not None:
            usage_obj["cache_creation_input_tokens"] = int(
                usage.cache_creation_input_tokens
            )
    return {
        "id": response.id,
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": _assistant_content_blocks(message),
        "stop_reason": _map_stop_reason(choice.finish_reason if choice else None),
        "stop_sequence": None,
        "usage": usage_obj,
    }


# ---------------------------------------------------------------------------
# Streaming translation: ChatCompletionChunk iterator -> Anthropic SSE
# ---------------------------------------------------------------------------


class _BlockTracker:
    """Track open Anthropic content blocks while streaming."""

    def __init__(self) -> None:
        self.next_index = 0
        self.open_type: Optional[str] = None
        self.open_index: Optional[int] = None
        self.tool_blocks: Dict[int, int] = {}

    def start(self, block: Dict[str, Any]) -> int:
        index = self.next_index
        self.next_index += 1
        self.open_type = block.get("type")
        self.open_index = index
        return index

    def close(self, index: int) -> str:
        self.open_type = None
        self.open_index = None
        return _sse("content_block_stop", {"type": "content_block_stop", "index": index})


def _sse(event: str, data: Dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


async def stream_chat_chunks_to_anthropic_sse(
    model: str,
    iterator: AsyncIterator[Any],
    buffered: List[Any],
    initial_prompt_tokens: int,
    estimate_tokens_fn=None,
    usage_cache_tokens_fn=None,
    close_stream_fn=None,
    on_success=None,
    on_error=None,
) -> AsyncIterator[str]:
    """Yield an Anthropic Messages SSE stream from internal chat chunks."""
    message_id = f"msg_{uuid.uuid4().hex[:24]}"
    tracker = _BlockTracker()
    completion_tokens = 0
    prompt_tokens = initial_prompt_tokens
    cache_read_tokens = 0
    cache_creation_tokens = 0
    stop_reason: Optional[str] = None
    started = False

    def _usage_payload() -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "input_tokens": int(prompt_tokens or 0),
            "cache_read_input_tokens": cache_read_tokens,
            "cache_creation_input_tokens": cache_creation_tokens,
            "output_tokens": int(completion_tokens or 0),
        }
        return payload

    def _message_start() -> str:
        return _sse(
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": message_id,
                    "type": "message",
                    "role": "assistant",
                    "model": model,
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": _usage_payload(),
                },
            },
        )

    def _start_block(block: Dict[str, Any]) -> str:
        index = tracker.start(block)
        return _sse(
            "content_block_start",
            {"type": "content_block_start", "index": index, "content_block": block},
        )

    def _delta(index: int, delta: Dict[str, Any]) -> str:
        return _sse(
            "content_block_delta",
            {"type": "content_block_delta", "index": index, "delta": delta},
        )

    def handle_chunk(chunk: Any) -> List[str]:
        nonlocal completion_tokens, prompt_tokens, cache_read_tokens
        nonlocal cache_creation_tokens, stop_reason
        events: List[str] = []
        if not isinstance(chunk, ChatCompletionChunk):
            return events
        if chunk.usage is not None:
            if chunk.usage.prompt_tokens:
                prompt_tokens = chunk.usage.prompt_tokens
            if chunk.usage.completion_tokens:
                completion_tokens = chunk.usage.completion_tokens
            if usage_cache_tokens_fn:
                read_tok, created_tok = usage_cache_tokens_fn(chunk.usage)
                cache_read_tokens = max(cache_read_tokens, read_tok)
                cache_creation_tokens = max(cache_creation_tokens, created_tok)
        for choice in chunk.choices:
            delta = choice.delta or {}
            finish = choice.finish_reason
            if finish is not None:
                stop_reason = _map_stop_reason(finish)

            reasoning = delta.get("reasoning_content")
            if reasoning:
                if tracker.open_type != "thinking":
                    if tracker.open_index is not None:
                        events.append(tracker.close(tracker.open_index))
                    events.append(
                        _start_block({"type": "thinking", "thinking": ""})
                    )
                events.append(
                    _delta(
                        tracker.open_index,
                        {"type": "thinking_delta", "thinking": reasoning},
                    )
                )
                completion_tokens += (
                    estimate_tokens_fn(reasoning) if estimate_tokens_fn else 1
                )

            content = delta.get("content")
            if content:
                if tracker.open_type not in (None, "text"):
                    if tracker.open_index is not None:
                        events.append(tracker.close(tracker.open_index))
                if tracker.open_type != "text":
                    events.append(_start_block({"type": "text", "text": ""}))
                events.append(
                    _delta(tracker.open_index, {"type": "text_delta", "text": content})
                )
                completion_tokens += (
                    estimate_tokens_fn(content) if estimate_tokens_fn else 1
                )

            for tool_delta in delta.get("tool_calls") or []:
                tool_index = int(tool_delta.get("index") or 0)
                block_index = tracker.tool_blocks.get(tool_index)
                if block_index is None:
                    if tracker.open_index is not None:
                        events.append(tracker.close(tracker.open_index))
                    function = tool_delta.get("function") or {}
                    events.append(
                        _start_block(
                            {
                                "type": "tool_use",
                                "id": tool_delta.get("id")
                                or f"toolu_{uuid.uuid4().hex[:12]}",
                                "name": function.get("name") or "",
                                "input": {},
                            }
                        )
                    )
                    block_index = tracker.open_index
                    tracker.tool_blocks[tool_index] = block_index
                arguments = (tool_delta.get("function") or {}).get("arguments")
                if arguments:
                    events.append(
                        _delta(
                            block_index,
                            {"type": "input_json_delta", "partial_json": arguments},
                        )
                    )
                    completion_tokens += (
                        estimate_tokens_fn(arguments) if estimate_tokens_fn else 1
                    )
        return events

    error: Optional[Exception] = None
    try:
        for chunk in buffered:
            if not started:
                started = True
                yield _message_start()
            for event in handle_chunk(chunk):
                yield event

        async for chunk in iterator:
            if not started:
                started = True
                yield _message_start()
            for event in handle_chunk(chunk):
                yield event

        if not started:
            yield _message_start()

        # Close any open block before finishing the message.
        if tracker.open_index is not None:
            yield tracker.close(tracker.open_index)
        yield _sse(
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": stop_reason or "end_turn", "stop_sequence": None},
                "usage": _usage_payload(),
            },
        )
        yield _sse("message_stop", {"type": "message_stop"})

        if on_success:
            on_success(
                message_id,
                prompt_tokens,
                completion_tokens,
                cache_read_tokens,
                cache_creation_tokens,
            )
    except Exception as exc:  # noqa: BLE001 - surfaced as an Anthropic error event
        error = exc
        yield _sse(
            "error",
            {
                "type": "error",
                "error": {"type": "api_error", "message": str(exc)},
            },
        )
        if on_error:
            on_error(message_id, exc, prompt_tokens, completion_tokens,
                     cache_read_tokens, cache_creation_tokens)
    finally:
        if close_stream_fn:
            await close_stream_fn(iterator)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


def _anthropic_http_error(status_code: int, message: str) -> JSONResponse:
    error_type = _ERROR_TYPES.get(status_code, "api_error")
    return JSONResponse(
        status_code=status_code,
        content={
            "type": "error",
            "error": {"type": error_type, "message": message},
        },
    )


def _anthropic_error_from_exception(exc: HTTPException) -> JSONResponse:
    detail = exc.detail
    message = str(detail)
    if isinstance(detail, dict):
        err = detail.get("error")
        if isinstance(err, dict):
            message = str(err.get("message") or detail)
    return _anthropic_http_error(exc.status_code, message)


async def _parse_payload(http_request: Request) -> Dict[str, Any]:
    body = await http_request.body()
    try:
        payload = json.loads(body.decode("utf-8"))
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON body")
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="Request body must be a JSON object")
    return payload


@router.post("/messages")
async def anthropic_messages(http_request: Request):
    """Anthropic Messages API compatible endpoint backed by all configured plugins."""
    start_time = time.time()
    try:
        matched_api_key = _authenticate_local_api_key(http_request)
        payload = await _parse_payload(http_request)
        chat_req = anthropic_request_to_chat(payload)
    except HTTPException as exc:
        return _anthropic_error_from_exception(exc)
    except Exception as exc:  # noqa: BLE001 - malformed Anthropic request
        return _anthropic_http_error(400, str(exc))

    for message in chat_req.messages:
        normalize_message_content(message)
    chat_req.messages, _ = drop_empty_assistant_messages(chat_req.messages)
    prompt_tokens = _calc_prompt_tokens(chat_req.messages, tools=chat_req.tools)
    log_model = chat_req.model

    try:
        chat_req, model_config, plugin, variables, log_model, candidates = (
            _resolve_execution_target(chat_req, start_time, prompt_tokens, matched_api_key)
        )
    except HTTPException as exc:
        return _anthropic_error_from_exception(exc)

    cooldown_sec = _safe_float(variables.get("account_switch_cooldown"), 10.0)
    switch_wait = _safe_float(variables.get("account_switch_wait"), 0.0)

    if chat_req.stream:
        try:
            iterator, buffered, current_account, current_proxy = await _open_primed_stream(
                plugin,
                chat_req,
                model_config,
                variables,
                candidates,
                cooldown_sec,
                switch_wait,
                start_time,
                log_model,
                prompt_tokens,
                matched_api_key,
            )
        except HTTPException as exc:
            return _anthropic_error_from_exception(exc)
        except Exception as exc:  # noqa: BLE001
            return _anthropic_http_error(500, f"Plugin execution error: {exc}")

        def on_stream_success(
            msg_id: str,
            p_tok: int,
            c_tok: int,
            cr_tok: int,
            cc_tok: int,
        ) -> None:
            latency_ms = round((time.time() - start_time) * 1000, 2)
            _record_success(
                log_id=msg_id,
                log_model=log_model,
                plugin=plugin,
                matched_api_key=matched_api_key,
                account=current_account,
                proxy=current_proxy,
                latency_ms=latency_ms,
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                cache_read_tokens=cr_tok,
                cache_creation_tokens=cc_tok,
            )

        def on_stream_error(
            msg_id: str,
            exc: Exception,
            p_tok: int,
            c_tok: int,
            cr_tok: int,
            cc_tok: int,
        ) -> None:
            latency_ms = round((time.time() - start_time) * 1000, 2)
            _record_stream_error(
                log_id=msg_id,
                log_model=log_model,
                plugin_id=plugin.metadata.id,
                matched_api_key=matched_api_key,
                account=current_account,
                proxy=current_proxy,
                cooldown_sec=cooldown_sec,
                latency_ms=latency_ms,
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                cache_read_tokens=cr_tok,
                cache_creation_tokens=cc_tok,
                exc=exc,
            )

        return StreamingResponse(
            stream_chat_chunks_to_anthropic_sse(
                model=chat_req.model,
                iterator=iterator,
                buffered=buffered,
                initial_prompt_tokens=prompt_tokens,
                estimate_tokens_fn=_estimate_tokens_for_anthropic,
                usage_cache_tokens_fn=_usage_cache_tokens,
                close_stream_fn=_close_stream,
                on_success=on_stream_success,
                on_error=on_stream_error,
            ),
            media_type="text/event-stream",
            headers=_sse_headers(),
        )

    try:
        response, _ = await _execute_non_streaming(
            plugin,
            chat_req,
            model_config,
            variables,
            candidates,
            cooldown_sec,
            switch_wait,
            start_time,
            log_model,
            prompt_tokens,
            matched_api_key,
        )
    except HTTPException as exc:
        return _anthropic_error_from_exception(exc)
    except Exception as exc:  # noqa: BLE001
        return _anthropic_http_error(500, f"Plugin execution error: {exc}")

    if not isinstance(response, ChatCompletionResponse):
        return _anthropic_http_error(500, "Plugin returned an unsupported response type")
    return chat_response_to_anthropic(response, chat_req.model)


def _estimate_tokens_for_anthropic(content: Any) -> int:
    """Local token estimate for streamed content, mirroring the chat surface."""
    if isinstance(content, str):
        return max(1, len(content) // 4)
    if isinstance(content, (list, dict)):
        return max(1, len(json.dumps(content)) // 4)
    return 1


@router.post("/messages/count_tokens")
async def anthropic_count_tokens(http_request: Request):
    """Anthropic token-counting endpoint backed by the local estimator."""
    try:
        _authenticate_local_api_key(http_request)
        payload = await _parse_payload(http_request)
        chat_req = anthropic_request_to_chat(payload)
    except HTTPException as exc:
        return _anthropic_error_from_exception(exc)
    except Exception as exc:  # noqa: BLE001
        return _anthropic_http_error(400, str(exc))

    for message in chat_req.messages:
        normalize_message_content(message)
    chat_req.messages, _ = drop_empty_assistant_messages(chat_req.messages)
    tokens = _calc_prompt_tokens(chat_req.messages, tools=chat_req.tools)
    return {"input_tokens": max(1, tokens)}
