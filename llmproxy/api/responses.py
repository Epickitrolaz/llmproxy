"""OpenAI Responses API (/v1/responses) request/response translation helpers."""

from __future__ import annotations

import json
import time
import uuid
from collections import OrderedDict
from typing import Any, AsyncIterator, Callable, Dict, List, Optional, Tuple

from llmproxy.core.multimodal import content_text, is_image_part, normalize_content
from llmproxy.schemas import (
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    CompletionUsage,
    ResponsesRequest,
)

# Bounded in-memory response store for ``previous_response_id`` and GET /v1/responses/{id}.
_MAX_STORED_RESPONSES = 256
_RESPONSE_STORE: "OrderedDict[str, Tuple[Dict[str, Any], List[ChatMessage]]]" = OrderedDict()


def store_response(
    response_obj: Dict[str, Any],
    messages: List[ChatMessage],
    *,
    store: Optional[bool],
) -> None:
    """Persist a completed response and conversation messages in memory when ``store`` is not False."""
    if store is False:
        return
    resp_id = str(response_obj.get("id") or "")
    if not resp_id:
        return
    assistant_msg = _response_object_to_assistant_message(response_obj)
    full_history = [m.model_copy(deep=True) for m in messages]
    if assistant_msg is not None:
        full_history.append(assistant_msg)
    _RESPONSE_STORE[resp_id] = (response_obj, full_history)
    _RESPONSE_STORE.move_to_end(resp_id)
    while len(_RESPONSE_STORE) > _MAX_STORED_RESPONSES:
        _RESPONSE_STORE.popitem(last=False)


def get_stored_response(response_id: str) -> Optional[Dict[str, Any]]:
    """Return a stored Responses object by ID, or None if missing."""
    entry = _RESPONSE_STORE.get(response_id)
    return entry[0] if entry is not None else None


def get_previous_messages(previous_response_id: Optional[str]) -> List[ChatMessage]:
    """Return stored conversation history for ``previous_response_id`` if available."""
    if not previous_response_id:
        return []
    entry = _RESPONSE_STORE.get(previous_response_id)
    if entry is None:
        return []
    return [m.model_copy(deep=True) for m in entry[1]]


def _response_object_to_assistant_message(response_obj: Dict[str, Any]) -> Optional[ChatMessage]:
    """Convert a completed Responses object back into an assistant ChatMessage for multi-turn replay."""
    output_items = response_obj.get("output") or []
    text_parts: List[str] = []
    tool_calls: List[Dict[str, Any]] = []
    for item in output_items:
        if not isinstance(item, dict):
            continue
        itype = item.get("type")
        if itype == "message":
            for part in item.get("content") or []:
                if isinstance(part, dict) and part.get("text"):
                    text_parts.append(str(part["text"]))
        elif itype == "function_call":
            tool_calls.append(
                {
                    "id": item.get("call_id") or item.get("id") or f"call_{uuid.uuid4().hex[:8]}",
                    "type": "function",
                    "function": {
                        "name": item.get("name", ""),
                        "arguments": item.get("arguments", "{}"),
                    },
                }
            )
    text = "".join(text_parts)
    if not text and not tool_calls:
        return None
    return ChatMessage(
        role="assistant",
        content=text if text else None,
        tool_calls=tool_calls or None,
    )


def _normalize_responses_content(raw_content: Any, *, flatten_plain_text: bool = False) -> Any:
    """Normalize Responses API message content into canonical Chat Completions content."""
    if raw_content is None:
        return ""
    if isinstance(raw_content, str):
        return raw_content
    if not isinstance(raw_content, list):
        return str(raw_content)

    normalized = normalize_content(raw_content)
    if not isinstance(normalized, list):
        return normalized

    has_special = any(
        not isinstance(part, dict)
        or is_image_part(part)
        or part.get("type") != "text"
        or "cache_control" in part
        for part in normalized
    )
    if flatten_plain_text and not has_special:
        return "".join(str(part.get("text") or "") for part in normalized if isinstance(part, dict))
    return normalized


def _flatten_responses_tools(tools: Optional[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    """Expand nested ``namespace`` tool groups and convert Responses tools into Chat Completions shape."""
    if not tools:
        return []
    converted: List[Dict[str, Any]] = []
    for tool in tools:
        if not isinstance(tool, dict):
            converted.append(tool)
            continue
        ttype = str(tool.get("type") or "").strip().lower()
        if ttype == "namespace" and isinstance(tool.get("tools"), list):
            converted.extend(_flatten_responses_tools(tool["tools"]))
            continue
        if ttype == "function" and "function" not in tool:
            fn_def: Dict[str, Any] = {
                "name": tool.get("name", ""),
                "description": tool.get("description", ""),
                "parameters": tool.get("parameters") or {"type": "object", "properties": {}},
            }
            if "strict" in tool:
                fn_def["strict"] = tool["strict"]
            converted.append({"type": "function", "function": fn_def})
            continue
        if ttype == "custom":
            converted.append(
                {
                    "type": "function",
                    "function": {
                        "name": tool.get("name", ""),
                        "description": tool.get("description", ""),
                        "parameters": {
                            "type": "object",
                            "properties": {"input": {"type": "string"}},
                            "required": ["input"],
                        },
                    },
                }
            )
            continue
        converted.append(tool)
    return converted


def _normalize_responses_tools(tools: Optional[List[Dict[str, Any]]]) -> Optional[List[Dict[str, Any]]]:
    """Convert flat/namespaced Responses API tools to nested Chat Completions format."""
    converted = _flatten_responses_tools(tools)
    return converted or None


def _normalize_responses_tool_choice(
    tool_choice: Optional[Union[str, Dict[str, Any]]],
) -> Optional[Union[str, Dict[str, Any]]]:
    """Convert Responses API ``tool_choice`` into Chat Completions shape."""
    if isinstance(tool_choice, dict) and tool_choice.get("type") == "function" and "function" not in tool_choice:
        name = tool_choice.get("name")
        if name:
            return {"type": "function", "function": {"name": name}}
    return tool_choice


def _normalize_response_format(text_cfg: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Map Responses API ``text.format`` into Chat Completions ``response_format``."""
    if not isinstance(text_cfg, dict):
        return None
    fmt = text_cfg.get("format")
    if not isinstance(fmt, dict):
        return None
    fmt_type = fmt.get("type")
    if fmt_type == "json_object":
        return {"type": "json_object"}
    if fmt_type == "json_schema":
        if "json_schema" in fmt:
            return fmt
        return {
            "type": "json_schema",
            "json_schema": {k: v for k, v in fmt.items() if k != "type"},
        }
    return None


def _append_input_item(messages: List[ChatMessage], item: Any) -> None:
    """Append a single Responses API input item to ``messages``."""
    if isinstance(item, str):
        messages.append(ChatMessage(role="user", content=item))
        return
    if not isinstance(item, dict):
        return

    item_type = str(item.get("type") or "").strip().lower()
    if item_type == "message" or ("role" in item and not item_type):
        raw_role = str(item.get("role") or "user").strip().lower()
        role = "system" if raw_role == "developer" else raw_role
        if role not in ("system", "user", "assistant", "function", "tool"):
            role = "user"
        flatten = role in ("system", "assistant")
        content = _normalize_responses_content(item.get("content", ""), flatten_plain_text=flatten)
        messages.append(ChatMessage(role=role, content=content, name=item.get("name")))
        return

    if item_type == "additional_tools":
        return

    if item_type in ("function_call", "custom_tool_call"):
        call_id = str(item.get("call_id") or item.get("id") or f"call_{uuid.uuid4().hex[:8]}")
        name = str(item.get("name") or "")
        if item_type == "custom_tool_call":
            raw_args = item.get("input", "")
            args_str = raw_args if isinstance(raw_args, str) else json.dumps(raw_args)
        else:
            raw_args = item.get("arguments", "{}")
            args_str = raw_args if isinstance(raw_args, str) else json.dumps(raw_args)
        tc_entry = {
            "id": call_id,
            "type": "function",
            "function": {"name": name, "arguments": args_str},
        }
        if messages and messages[-1].role == "assistant" and not messages[-1].content:
            existing = list(messages[-1].tool_calls or [])
            existing.append(tc_entry)
            messages[-1].tool_calls = existing
        else:
            messages.append(ChatMessage(role="assistant", content=None, tool_calls=[tc_entry]))
        return

    if item_type in ("function_call_output", "custom_tool_call_output"):
        call_id = str(item.get("call_id") or item.get("id") or "")
        raw_output = item.get("output", "")
        if isinstance(raw_output, list):
            output_val = _normalize_responses_content(raw_output, flatten_plain_text=True)
        elif isinstance(raw_output, dict):
            output_val = json.dumps(raw_output)
        else:
            output_val = "" if raw_output is None else str(raw_output)
        messages.append(ChatMessage(role="tool", tool_call_id=call_id, content=output_val))
        return

    if item_type in ("input_text", "input_image", "image_url", "text"):
        parts = normalize_content([item])
        if messages and messages[-1].role == "user" and isinstance(messages[-1].content, list):
            messages[-1].content.extend(parts)
        else:
            messages.append(ChatMessage(role="user", content=parts))
        return

    # Skip reasoning items in replay; unknown role-bearing dicts handled above.


def responses_request_to_chat_request(req: ResponsesRequest) -> ChatCompletionRequest:
    """Translate an OpenAI Responses API request into a ChatCompletionRequest."""
    messages: List[ChatMessage] = []
    history = get_previous_messages(req.previous_response_id)

    if req.instructions:
        messages.append(ChatMessage(role="system", content=req.instructions))
        history = [m for m in history if m.role != "system"]

    if history:
        messages.extend(history)

    raw_input = req.input
    extra_input_tools: List[Dict[str, Any]] = []
    if isinstance(raw_input, str):
        if raw_input or not messages:
            messages.append(ChatMessage(role="user", content=raw_input))
    elif isinstance(raw_input, list):
        for item in raw_input:
            if (
                isinstance(item, dict)
                and str(item.get("type") or "").strip().lower() == "additional_tools"
                and isinstance(item.get("tools"), list)
            ):
                extra_input_tools.extend(item["tools"])
                continue
            _append_input_item(messages, item)

    if not messages:
        messages.append(ChatMessage(role="user", content=""))

    combined_tools = list(req.tools or []) + extra_input_tools

    reasoning_effort = req.reasoning_effort
    if not reasoning_effort and isinstance(req.reasoning, dict):
        raw_eff = req.reasoning.get("effort")
        if isinstance(raw_eff, str) and raw_eff.strip():
            reasoning_effort = raw_eff.strip()

    extra_body = dict(req.extra_body or {})
    if req.reasoning is not None and "reasoning" not in extra_body:
        extra_body["reasoning"] = req.reasoning
    if req.prompt_cache_key is not None:
        extra_body.setdefault("prompt_cache_key", req.prompt_cache_key)
    if req.prompt_cache_retention is not None:
        extra_body.setdefault("prompt_cache_retention", req.prompt_cache_retention)

    max_tokens = req.max_output_tokens if req.max_output_tokens is not None else req.max_tokens

    return ChatCompletionRequest(
        model=req.model,
        messages=messages,
        temperature=1.0 if req.temperature is None else req.temperature,
        top_p=1.0 if req.top_p is None else req.top_p,
        stream=bool(req.stream),
        stop=req.stop,
        max_tokens=max_tokens,
        max_completion_tokens=req.max_output_tokens,
        user=req.user,
        tools=_normalize_responses_tools(combined_tools),
        tool_choice=_normalize_responses_tool_choice(req.tool_choice),
        parallel_tool_calls=req.parallel_tool_calls,
        response_format=_normalize_response_format(req.text),
        reasoning_effort=reasoning_effort,
        extra_body=extra_body or None,
        stream_options={"include_usage": True} if req.stream else None,
    )


def build_responses_usage(
    usage: Optional[CompletionUsage],
    *,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    cache_read_tokens: int = 0,
) -> Dict[str, Any]:
    """Format token usage & cache/reasoning breakdowns in OpenAI Responses API shape."""
    in_tokens = int(usage.prompt_tokens) if (usage and usage.prompt_tokens) else int(prompt_tokens or 0)
    out_tokens = int(usage.completion_tokens) if (usage and usage.completion_tokens) else int(completion_tokens or 0)
    total_tokens = int(usage.total_tokens) if (usage and usage.total_tokens) else (in_tokens + out_tokens)

    cached = cache_read_tokens
    if usage is not None:
        if usage.cache_read_input_tokens is not None:
            cached = max(cached, int(usage.cache_read_input_tokens))
        elif isinstance(usage.prompt_tokens_details, dict) and usage.prompt_tokens_details.get("cached_tokens") is not None:
            cached = max(cached, int(usage.prompt_tokens_details["cached_tokens"] or 0))

    reasoning_tokens = 0
    if usage is not None:
        comp_details = getattr(usage, "completion_tokens_details", None)
        if comp_details is None and isinstance(usage.model_extra, dict):
            comp_details = usage.model_extra.get("completion_tokens_details")
        if isinstance(comp_details, dict) and comp_details.get("reasoning_tokens") is not None:
            try:
                reasoning_tokens = max(0, int(comp_details["reasoning_tokens"]))
            except (TypeError, ValueError):
                reasoning_tokens = 0

    return {
        "input_tokens": in_tokens,
        "input_tokens_details": {"cached_tokens": max(0, int(cached))},
        "output_tokens": out_tokens,
        "output_tokens_details": {"reasoning_tokens": reasoning_tokens},
        "total_tokens": total_tokens,
    }


def _response_envelope(
    req: ResponsesRequest,
    *,
    response_id: str,
    created_at: int,
    status: str,
    output: List[Dict[str, Any]],
    output_text: str,
    usage: Optional[Dict[str, Any]] = None,
    incomplete_details: Optional[Dict[str, Any]] = None,
    error: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build the canonical OpenAI Responses API payload."""
    reasoning_cfg = req.reasoning
    if reasoning_cfg is None:
        reasoning_cfg = {"effort": req.reasoning_effort, "summary": None}
    return {
        "id": response_id,
        "object": "response",
        "created_at": created_at,
        "status": status,
        "error": error,
        "incomplete_details": incomplete_details,
        "instructions": req.instructions,
        "max_output_tokens": req.max_output_tokens,
        "model": req.model,
        "output": output,
        "output_text": output_text,
        "parallel_tool_calls": True if req.parallel_tool_calls is None else req.parallel_tool_calls,
        "previous_response_id": req.previous_response_id,
        "reasoning": reasoning_cfg,
        "store": True if req.store is None else req.store,
        "temperature": 1.0 if req.temperature is None else req.temperature,
        "text": req.text or {"format": {"type": "text"}},
        "tool_choice": req.tool_choice if req.tool_choice is not None else "auto",
        "tools": req.tools or [],
        "top_p": 1.0 if req.top_p is None else req.top_p,
        "truncation": req.truncation or "disabled",
        "usage": usage,
        "metadata": req.metadata or {},
    }


def chat_response_to_responses_object(
    chat_resp: ChatCompletionResponse,
    req: ResponsesRequest,
    *,
    response_id: Optional[str] = None,
    prompt_tokens: int = 0,
) -> Dict[str, Any]:
    """Convert a non-streaming ChatCompletionResponse into a Responses API object."""
    choice = chat_resp.choices[0] if chat_resp.choices else None
    message = choice.message if choice else None
    finish_reason = choice.finish_reason if choice else "stop"

    text = content_text(message.content) if (message and message.content is not None) else ""
    reasoning_text = None
    if message is not None:
        extra = message.model_extra if isinstance(message.model_extra, dict) else {}
        reasoning_text = (
            getattr(message, "reasoning_content", None)
            or extra.get("reasoning_content")
            or extra.get("reasoning")
        )
    tool_calls = (message.tool_calls or []) if message else []

    output: List[Dict[str, Any]] = []
    if reasoning_text:
        output.append(
            {
                "id": f"rs_{uuid.uuid4().hex[:12]}",
                "type": "reasoning",
                "status": "completed",
                "summary": [{"type": "summary_text", "text": str(reasoning_text)}],
            }
        )

    if text or not tool_calls:
        output.append(
            {
                "id": f"msg_{uuid.uuid4().hex[:12]}",
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }
        )

    for tc in tool_calls:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") or {}
        call_id = str(tc.get("id") or f"call_{uuid.uuid4().hex[:12]}")
        raw_args = fn.get("arguments", "{}")
        args_str = raw_args if isinstance(raw_args, str) else json.dumps(raw_args)
        output.append(
            {
                "id": f"fc_{uuid.uuid4().hex[:12]}",
                "type": "function_call",
                "status": "completed",
                "call_id": call_id,
                "name": str(fn.get("name") or ""),
                "arguments": args_str,
            }
        )

    status = "incomplete" if finish_reason == "length" else "completed"
    incomplete_details = {"reason": "max_output_tokens"} if finish_reason == "length" else None

    resp_id = response_id or f"resp_{uuid.uuid4().hex[:16]}"
    if chat_resp.id and chat_resp.id.startswith("resp_"):
        resp_id = chat_resp.id

    usage_dict = build_responses_usage(chat_resp.usage, prompt_tokens=prompt_tokens)
    return _response_envelope(
        req,
        response_id=resp_id,
        created_at=int(chat_resp.created or time.time()),
        status=status,
        output=output,
        output_text=text,
        usage=usage_dict,
        incomplete_details=incomplete_details,
    )


def _format_sse(event_type: str, payload: Dict[str, Any]) -> str:
    return f"event: {event_type}\ndata: {json.dumps(payload)}\n\n"


async def stream_chat_chunks_to_responses_sse(
    *,
    req: ResponsesRequest,
    iterator: Any,
    buffered: List[Any],
    initial_prompt_tokens: int,
    estimate_tokens_fn: Callable[[Any], int],
    usage_cache_tokens_fn: Callable[[Optional[CompletionUsage]], Tuple[int, int]],
    close_stream_fn: Callable[[Any], Any],
    on_success: Callable[[str, int, int, int, int, Dict[str, Any]], None],
    on_error: Callable[[str, Exception, int, int, int, int], None],
) -> AsyncIterator[str]:
    """Translate an async ChatCompletionChunk stream into OpenAI Responses SSE events."""
    response_id = f"resp_{uuid.uuid4().hex[:16]}"
    created_at = int(time.time())
    seq = 0

    def next_seq() -> int:
        nonlocal seq
        val = seq
        seq += 1
        return val

    def emit(event_type: str, body: Dict[str, Any]) -> str:
        payload = {"type": event_type, "sequence_number": next_seq(), **body}
        return _format_sse(event_type, payload)

    prompt_tokens = initial_prompt_tokens
    completion_tokens = 0
    cache_read_tokens = 0
    cache_creation_tokens = 0
    last_usage: Optional[CompletionUsage] = None
    finish_reason: Optional[str] = None

    output_items: List[Dict[str, Any]] = []

    # Reasoning item state
    rs_id: Optional[str] = None
    rs_output_index: Optional[int] = None
    rs_closed = False
    rs_parts: List[str] = []

    # Assistant message item state
    msg_id: Optional[str] = None
    msg_output_index: Optional[int] = None
    msg_closed = False
    text_parts: List[str] = []

    # Tool call items keyed by tool call index
    tool_states: Dict[int, Dict[str, Any]] = {}

    def close_reasoning_events() -> List[str]:
        nonlocal rs_closed
        if rs_id is None or rs_closed or rs_output_index is None:
            return []
        rs_closed = True
        full_rs = "".join(rs_parts)
        item = {
            "id": rs_id,
            "type": "reasoning",
            "status": "completed",
            "summary": [{"type": "summary_text", "text": full_rs}],
        }
        output_items.append(item)
        return [
            emit(
                "response.reasoning_summary_text.done",
                {
                    "item_id": rs_id,
                    "output_index": rs_output_index,
                    "summary_index": 0,
                    "text": full_rs,
                },
            ),
            emit(
                "response.reasoning_summary_part.done",
                {
                    "item_id": rs_id,
                    "output_index": rs_output_index,
                    "summary_index": 0,
                    "part": {"type": "summary_text", "text": full_rs},
                },
            ),
            emit(
                "response.output_item.done",
                {"output_index": rs_output_index, "item": item},
            ),
        ]

    def close_message_events() -> List[str]:
        nonlocal msg_closed
        if msg_id is None or msg_closed or msg_output_index is None:
            return []
        msg_closed = True
        full_text = "".join(text_parts)
        item = {
            "id": msg_id,
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": full_text, "annotations": []}],
        }
        output_items.append(item)
        return [
            emit(
                "response.output_text.done",
                {
                    "item_id": msg_id,
                    "output_index": msg_output_index,
                    "content_index": 0,
                    "text": full_text,
                },
            ),
            emit(
                "response.content_part.done",
                {
                    "item_id": msg_id,
                    "output_index": msg_output_index,
                    "content_index": 0,
                    "part": {"type": "output_text", "text": full_text, "annotations": []},
                },
            ),
            emit(
                "response.output_item.done",
                {"output_index": msg_output_index, "item": item},
            ),
        ]

    next_out_idx = 0

    def alloc_output_index() -> int:
        nonlocal next_out_idx
        idx = next_out_idx
        next_out_idx += 1
        return idx

    def process_chunk(chunk: Any) -> List[str]:
        nonlocal response_id, prompt_tokens, completion_tokens, last_usage
        nonlocal cache_read_tokens, cache_creation_tokens, finish_reason
        nonlocal rs_id, rs_output_index, msg_id, msg_output_index

        events: List[str] = []
        if not isinstance(chunk, ChatCompletionChunk):
            return events

        if chunk.usage is not None:
            last_usage = chunk.usage
            if chunk.usage.prompt_tokens:
                prompt_tokens = chunk.usage.prompt_tokens
            if chunk.usage.completion_tokens:
                completion_tokens = chunk.usage.completion_tokens
            chunk_cr, chunk_cc = usage_cache_tokens_fn(chunk.usage)
            cache_read_tokens = max(cache_read_tokens, chunk_cr)
            cache_creation_tokens = max(cache_creation_tokens, chunk_cc)
        else:
            for choice in chunk.choices:
                if choice.delta.get("content"):
                    completion_tokens += estimate_tokens_fn(choice.delta["content"])
                if choice.delta.get("tool_calls"):
                    completion_tokens += estimate_tokens_fn(choice.delta["tool_calls"])

        for choice in chunk.choices:
            if choice.finish_reason is not None:
                finish_reason = choice.finish_reason
            delta = choice.delta or {}

            reasoning_delta = delta.get("reasoning_content") or delta.get("reasoning")
            if reasoning_delta:
                r_str = str(reasoning_delta)
                if rs_id is None:
                    rs_id = f"rs_{uuid.uuid4().hex[:12]}"
                    rs_output_index = alloc_output_index()
                    events.append(
                        emit(
                            "response.output_item.added",
                            {
                                "output_index": rs_output_index,
                                "item": {
                                    "id": rs_id,
                                    "type": "reasoning",
                                    "status": "in_progress",
                                    "summary": [],
                                },
                            },
                        )
                    )
                    events.append(
                        emit(
                            "response.reasoning_summary_part.added",
                            {
                                "item_id": rs_id,
                                "output_index": rs_output_index,
                                "summary_index": 0,
                                "part": {"type": "summary_text", "text": ""},
                            },
                        )
                    )
                rs_parts.append(r_str)
                events.append(
                    emit(
                        "response.reasoning_summary_text.delta",
                        {
                            "item_id": rs_id,
                            "output_index": rs_output_index,
                            "summary_index": 0,
                            "delta": r_str,
                        },
                    )
                )

            content_delta = delta.get("content")
            if content_delta:
                events.extend(close_reasoning_events())
                c_str = str(content_delta)
                if msg_id is None:
                    msg_id = f"msg_{uuid.uuid4().hex[:12]}"
                    msg_output_index = alloc_output_index()
                    events.append(
                        emit(
                            "response.output_item.added",
                            {
                                "output_index": msg_output_index,
                                "item": {
                                    "id": msg_id,
                                    "type": "message",
                                    "status": "in_progress",
                                    "role": "assistant",
                                    "content": [],
                                },
                            },
                        )
                    )
                    events.append(
                        emit(
                            "response.content_part.added",
                            {
                                "item_id": msg_id,
                                "output_index": msg_output_index,
                                "content_index": 0,
                                "part": {"type": "output_text", "text": "", "annotations": []},
                            },
                        )
                    )
                text_parts.append(c_str)
                events.append(
                    emit(
                        "response.output_text.delta",
                        {
                            "item_id": msg_id,
                            "output_index": msg_output_index,
                            "content_index": 0,
                            "delta": c_str,
                        },
                    )
                )

            tc_deltas = delta.get("tool_calls")
            if isinstance(tc_deltas, list) and tc_deltas:
                events.extend(close_reasoning_events())
                events.extend(close_message_events())
                for tc in tc_deltas:
                    if not isinstance(tc, dict):
                        continue
                    tc_idx = int(tc.get("index", 0))
                    fn = tc.get("function") or {}
                    if tc_idx not in tool_states:
                        fc_id = f"fc_{uuid.uuid4().hex[:12]}"
                        call_id = str(tc.get("id") or f"call_{uuid.uuid4().hex[:12]}")
                        name = str(fn.get("name") or "")
                        out_idx = alloc_output_index()
                        tool_states[tc_idx] = {
                            "id": fc_id,
                            "call_id": call_id,
                            "name": name,
                            "output_index": out_idx,
                            "arguments": [],
                        }
                        events.append(
                            emit(
                                "response.output_item.added",
                                {
                                    "output_index": out_idx,
                                    "item": {
                                        "id": fc_id,
                                        "type": "function_call",
                                        "status": "in_progress",
                                        "call_id": call_id,
                                        "name": name,
                                        "arguments": "",
                                    },
                                },
                            )
                        )
                    state = tool_states[tc_idx]
                    if fn.get("name") and not state["name"]:
                        state["name"] = str(fn["name"])
                    arg_delta = fn.get("arguments")
                    if arg_delta:
                        arg_str = str(arg_delta)
                        state["arguments"].append(arg_str)
                        events.append(
                            emit(
                                "response.function_call_arguments.delta",
                                {
                                    "item_id": state["id"],
                                    "output_index": state["output_index"],
                                    "delta": arg_str,
                                },
                            )
                        )

        return events

    in_progress_envelope = _response_envelope(
        req,
        response_id=response_id,
        created_at=created_at,
        status="in_progress",
        output=[],
        output_text="",
        usage=None,
    )
    yield emit("response.created", {"response": in_progress_envelope})
    yield emit("response.in_progress", {"response": in_progress_envelope})

    try:
        for chunk in buffered:
            for ev in process_chunk(chunk):
                yield ev

        async for chunk in iterator:
            for ev in process_chunk(chunk):
                yield ev

        for ev in close_reasoning_events():
            yield ev

        if msg_id is None and not tool_states and not rs_id:
            msg_id = f"msg_{uuid.uuid4().hex[:12]}"
            msg_output_index = alloc_output_index()
            yield emit(
                "response.output_item.added",
                {
                    "output_index": msg_output_index,
                    "item": {
                        "id": msg_id,
                        "type": "message",
                        "status": "in_progress",
                        "role": "assistant",
                        "content": [],
                    },
                },
            )
            yield emit(
                "response.content_part.added",
                {
                    "item_id": msg_id,
                    "output_index": msg_output_index,
                    "content_index": 0,
                    "part": {"type": "output_text", "text": "", "annotations": []},
                },
            )

        for ev in close_message_events():
            yield ev

        for tc_idx in sorted(tool_states):
            state = tool_states[tc_idx]
            full_args = "".join(state["arguments"])
            item = {
                "id": state["id"],
                "type": "function_call",
                "status": "completed",
                "call_id": state["call_id"],
                "name": state["name"],
                "arguments": full_args,
            }
            output_items.append(item)
            yield emit(
                "response.function_call_arguments.done",
                {
                    "item_id": state["id"],
                    "output_index": state["output_index"],
                    "arguments": full_args,
                },
            )
            yield emit(
                "response.output_item.done",
                {"output_index": state["output_index"], "item": item},
            )

        full_text = "".join(text_parts)
        usage_dict = build_responses_usage(
            last_usage,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cache_read_tokens=cache_read_tokens,
        )
        is_incomplete = finish_reason == "length"
        final_status = "incomplete" if is_incomplete else "completed"
        incomplete_details = {"reason": "max_output_tokens"} if is_incomplete else None
        final_response = _response_envelope(
            req,
            response_id=response_id,
            created_at=created_at,
            status=final_status,
            output=output_items,
            output_text=full_text,
            usage=usage_dict,
            incomplete_details=incomplete_details,
        )
        terminal_event = "response.incomplete" if is_incomplete else "response.completed"
        yield emit(terminal_event, {"response": final_response})

        on_success(
            response_id,
            prompt_tokens,
            completion_tokens,
            cache_read_tokens,
            cache_creation_tokens,
            final_response,
        )
    except Exception as exc:
        on_error(
            response_id,
            exc,
            prompt_tokens,
            completion_tokens,
            cache_read_tokens,
            cache_creation_tokens,
        )
        failed_response = _response_envelope(
            req,
            response_id=response_id,
            created_at=created_at,
            status="failed",
            output=output_items,
            output_text="".join(text_parts),
            usage=None,
            error={"code": "server_error", "message": str(exc)},
        )
        yield emit("response.failed", {"response": failed_response})
    finally:
        await close_stream_fn(iterator)
