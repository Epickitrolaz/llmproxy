"""Tests for the Anthropic Messages API provider template."""

from __future__ import annotations

import asyncio
import json

import pytest

from llmproxy.schemas import (
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    PluginModelConfig,
)
from templates import anthropic_proxy as anthropic_module
from templates.anthropic_proxy import AnthropicProxyPlugin


@pytest.fixture(autouse=True)
def clear_thinking_block_cache():
    """Keep the signed-thinking replay cache isolated between tests."""
    anthropic_module._THINKING_BLOCKS.clear()
    yield
    anthropic_module._THINKING_BLOCKS.clear()


SAMPLE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather in a given location",
            "parameters": {
                "type": "object",
                "properties": {"location": {"type": "string"}},
                "required": ["location"],
            },
        },
    }
]


def _model(model_id: str = "claude-sonnet-5-5") -> PluginModelConfig:
    plugin = AnthropicProxyPlugin()
    return next(
        m
        for m in plugin.metadata.models
        if m.id == model_id or m.id.endswith(f"/{model_id}")
    )


BASE_MODEL_IDS = {
    "ap/claude-haiku-5-5",
    "ap/claude-sonnet-5-5",
    "ap/claude-opus-5-5",
    "ap/claude-fable-5-2",
}

REASONING_LEVELS = ("none", "low", "medium", "high", "xhigh", "max")


def test_metadata_preloads_expected_models_and_reasoning_levels():
    plugin = AnthropicProxyPlugin()
    models = {m.id: m for m in plugin.metadata.models}

    # Every base model stays available under its unsuffixed ID.
    assert BASE_MODEL_IDS <= set(models)
    for model_id in BASE_MODEL_IDS:
        assert models[model_id].upstream_model == model_id.split("/", 1)[1]

    # Reasoning levels belong to the base model instead of separate model IDs.
    assert len(models) == len(BASE_MODEL_IDS)
    assert not any(":" in model_id for model_id in models)
    for model_id in BASE_MODEL_IDS:
        assert models[model_id].reasoning_levels == list(REASONING_LEVELS)

    variables = {v.name: v for v in plugin.metadata.variables}
    assert variables["reasoning_effort"].type == "select"
    assert variables["reasoning_effort"].default == "medium"
    assert set(variables["reasoning_effort"].options) == set(REASONING_LEVELS)


def test_reasoning_suffixes_are_handled_internally():
    plugin = AnthropicProxyPlugin()
    model = _model("claude-sonnet-5-5")
    for level in REASONING_LEVELS:
        request = ChatCompletionRequest(
            model=f"claude-sonnet-5-5:{level}",
            messages=[ChatMessage(role="user", content="hi")],
        )
        target, effort = plugin._resolve_reasoning(request, model, {})
        assert target == "claude-sonnet-5-5"
        assert effort == level


def test_base_model_with_effort_builds_expected_thinking_payload():
    plugin = AnthropicProxyPlugin()
    model = _model("claude-sonnet-5-5")
    for level in REASONING_LEVELS:
        request = ChatCompletionRequest(
            model="claude-sonnet-5-5",
            messages=[ChatMessage(role="user", content="hi")],
            max_tokens=64000,
            reasoning_effort=level,
        )
        payload = plugin._build_payload(request, model, {})
        assert payload["model"] == "claude-sonnet-5-5"
        if level == "none":
            assert "thinking" not in payload
            assert "output_config" not in payload
        else:
            assert payload["thinking"] == {
                "type": "adaptive",
                "display": "summarized",
            }
            assert payload["output_config"] == {"effort": level}


def test_reasoning_resolution_precedence_and_suffixes():
    plugin = AnthropicProxyPlugin()
    model = _model()

    request_high = ChatCompletionRequest(
        model="claude-sonnet-5-5",
        messages=[ChatMessage(role="user", content="hi")],
        reasoning_effort="high",
    )
    target, effort = plugin._resolve_reasoning(request_high, model, {"reasoning_effort": "low"})
    assert target == "claude-sonnet-5-5"
    assert effort == "high"

    request_suffix = ChatCompletionRequest(
        model="claude-opus-5-5:max",
        messages=[ChatMessage(role="user", content="hi")],
    )
    model_opus = _model("claude-opus-5-5")
    target, effort = plugin._resolve_reasoning(request_suffix, model_opus, {})
    assert target == "claude-opus-5-5"
    assert effort == "max"

    request_default = ChatCompletionRequest(
        model="claude-haiku-5-5",
        messages=[ChatMessage(role="user", content="hi")],
    )
    target, effort = plugin._resolve_reasoning(
        request_default, _model("claude-haiku-5-5"), {"reasoning_effort": "low"}
    )
    assert target == "claude-haiku-5-5"
    assert effort == "low"

    request_none = ChatCompletionRequest(
        model="claude-sonnet-5-5",
        messages=[ChatMessage(role="user", content="hi")],
        reasoning_effort="off",
    )
    _, effort = plugin._resolve_reasoning(request_none, model, {"reasoning_effort": "high"})
    assert effort == "none"


def test_thinking_budget_respects_max_tokens():
    plugin = AnthropicProxyPlugin()
    assert plugin._thinking_budget("high", 64000) == 16384
    assert plugin._thinking_budget("max", 64000) == 60000
    assert plugin._thinking_budget("high", 8192) == 7168
    assert plugin._thinking_budget("high", 1500) is None
    assert plugin._thinking_budget("none", 64000) is None


def test_adaptive_thinking_detection_and_legacy_budget_path():
    plugin = AnthropicProxyPlugin()
    assert plugin._uses_adaptive_thinking("claude-opus-5-5")
    assert plugin._uses_adaptive_thinking("claude-sonnet-4-6")
    assert plugin._uses_adaptive_thinking("claude-fable-5-2")
    assert not plugin._uses_adaptive_thinking("claude-opus-4-5")
    assert not plugin._uses_adaptive_thinking("claude-3-5-sonnet-20241022")

    legacy = PluginModelConfig(
        id="claude-3-5-sonnet",
        name="Claude 3.5 Sonnet",
        upstream_model="claude-3-5-sonnet-20241022",
        max_tokens=8192,
    )
    request = ChatCompletionRequest(
        model="claude-3-5-sonnet",
        messages=[ChatMessage(role="user", content="hi")],
        max_tokens=8192,
        reasoning_effort="high",
    )
    payload = plugin._build_payload(request, legacy, {})
    assert payload["thinking"] == {"type": "enabled", "budget_tokens": 7168}
    assert "output_config" not in payload


def test_payload_enables_thinking_and_omits_sampling():
    plugin = AnthropicProxyPlugin()
    request = ChatCompletionRequest(
        model="claude-sonnet-5-5",
        messages=[ChatMessage(role="user", content="hi")],
        max_tokens=20000,
        temperature=0.2,
        reasoning_effort="high",
    )
    payload = plugin._build_payload(request, _model(), {"reasoning_effort": "medium"})
    assert payload["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert payload["output_config"] == {"effort": "high"}
    assert "temperature" not in payload
    assert "top_p" not in payload

    request_none = ChatCompletionRequest(
        model="claude-sonnet-5-5",
        messages=[ChatMessage(role="user", content="hi")],
        temperature=0.2,
        reasoning_effort="none",
    )
    payload_none = plugin._build_payload(request_none, _model(), {"reasoning_effort": "high"})
    assert "thinking" not in payload_none
    assert payload_none["temperature"] == 0.2


def test_thinking_relaxes_forced_tool_choice():
    plugin = AnthropicProxyPlugin()
    request = ChatCompletionRequest(
        model="claude-sonnet-5-5",
        messages=[ChatMessage(role="user", content="hi")],
        tools=SAMPLE_TOOLS,
        tool_choice="required",
        reasoning_effort="high",
    )
    payload = plugin._build_payload(request, _model(), {})
    assert payload["tool_choice"] == {"type": "auto"}

    no_thinking = ChatCompletionRequest(
        model="claude-sonnet-5-5",
        messages=[ChatMessage(role="user", content="hi")],
        tools=SAMPLE_TOOLS,
        tool_choice="required",
        reasoning_effort="none",
    )
    payload_none = plugin._build_payload(no_thinking, _model(), {})
    assert payload_none["tool_choice"] == {"type": "any"}


def test_cache_control_is_preserved_and_applied():
    plugin = AnthropicProxyPlugin()
    request = ChatCompletionRequest(
        model="claude-sonnet-5-5",
        messages=[
            ChatMessage(
                role="system",
                content=[
                    {
                        "type": "text",
                        "text": "Cached system prompt",
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            ),
            ChatMessage(
                role="user",
                content=[
                    {
                        "type": "text",
                        "text": "Cached user prompt",
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            ),
        ],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "lookup",
                    "description": "Lookup",
                    "parameters": {"type": "object", "properties": {}},
                },
                "cache_control": {"type": "ephemeral"},
            }
        ],
        reasoning_effort="none",
    )
    payload = plugin._build_payload(request, _model(), {})
    assert payload["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert payload["messages"][0]["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert payload["tools"][0]["cache_control"] == {"type": "ephemeral"}

    convenience = ChatCompletionRequest(
        model="claude-sonnet-5-5",
        messages=[ChatMessage(role="user", content="Cache this prefix")],
        reasoning_effort="none",
        extra_body={"cache_control": {"type": "ephemeral"}},
    )
    convenience_payload = plugin._build_payload(convenience, _model(), {})
    assert convenience_payload["messages"][0]["content"][0]["cache_control"] == {
        "type": "ephemeral"
    }


def test_tools_and_messages_are_translated_for_anthropic():
    plugin = AnthropicProxyPlugin()
    anthropic_tools = plugin._format_anthropic_tools(SAMPLE_TOOLS)
    assert anthropic_tools is not None
    assert anthropic_tools[0]["name"] == "get_weather"
    assert anthropic_tools[0]["input_schema"]["type"] == "object"

    messages = [
        ChatMessage(role="system", content="System instruction"),
        ChatMessage(role="user", content="Call tool"),
        ChatMessage(
            role="assistant",
            content=None,
            tool_calls=[
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"location": "Rome"}'},
                }
            ],
        ),
        ChatMessage(role="tool", tool_call_id="call_1", content="25C"),
    ]
    system_blocks, anthropic_messages = plugin._build_anthropic_messages(messages)
    assert system_blocks == [{"type": "text", "text": "System instruction"}]
    assert len(anthropic_messages) == 3
    assert anthropic_messages[0]["role"] == "user"
    assert anthropic_messages[1]["role"] == "assistant"
    assert anthropic_messages[1]["content"][0]["type"] == "tool_use"
    assert anthropic_messages[2]["role"] == "user"
    assert anthropic_messages[2]["content"][0]["type"] == "tool_result"


def test_test_mode_returns_simulated_response_and_stream():
    plugin = AnthropicProxyPlugin()
    model = _model()
    request = ChatCompletionRequest(
        model=model.id,
        messages=[ChatMessage(role="user", content="hi")],
        stream=False,
    )
    response = asyncio.run(plugin.chat_completion(request, model, {"api_key": "test-key"}))
    assert isinstance(response, ChatCompletionResponse)
    assert "Anthropic" in response.choices[0].message.content

    stream_request = ChatCompletionRequest(
        model=model.id,
        messages=[ChatMessage(role="user", content="hi")],
        stream=True,
    )

    async def collect():
        stream = await plugin.chat_completion(stream_request, model, {"api_key": "test-key"})
        return [chunk async for chunk in stream]

    chunks = asyncio.run(collect())
    assert chunks
    assert all(isinstance(chunk, ChatCompletionChunk) for chunk in chunks)
    assert chunks[-1].choices[0].finish_reason == "stop"


def test_real_anthropic_response_is_translated(monkeypatch):
    captured = {}

    class FakeResponse:
        status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return {
                "id": "msg_123",
                "content": [
                    {"type": "thinking", "thinking": "Let me think."},
                    {"type": "text", "text": "Hello from Claude."},
                ],
                "stop_reason": "end_turn",
                "usage": {
                    "input_tokens": 7,
                    "output_tokens": 5,
                    "cache_read_input_tokens": 4,
                    "cache_creation_input_tokens": 2,
                },
            }

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, headers=None, json=None):
            captured["url"] = url
            captured["headers"] = headers
            captured["json"] = json
            return FakeResponse()

    monkeypatch.setattr(anthropic_module.httpx, "AsyncClient", FakeClient)

    plugin = AnthropicProxyPlugin()
    request = ChatCompletionRequest(
        model="claude-opus-5-5",
        messages=[ChatMessage(role="user", content="hi")],
        max_tokens=20000,
        reasoning_effort="high",
    )
    response = asyncio.run(
        plugin.chat_completion(request, _model("claude-opus-5-5"), {"api_key": "sk-live-123"})
    )

    assert captured["url"] == "https://api.anthropic.com/v1/messages"
    assert captured["headers"]["x-api-key"] == "sk-live-123"
    assert captured["json"]["thinking"] == {
        "type": "adaptive",
        "display": "summarized",
    }
    assert captured["json"]["output_config"] == {"effort": "high"}
    assert response.choices[0].message.content == "Hello from Claude."
    assert response.choices[0].message.reasoning_content == "Let me think."
    assert response.usage.prompt_tokens == 13  # 7 input + 4 read + 2 written
    assert response.usage.total_tokens == 18
    assert response.usage.cache_read_input_tokens == 4
    assert response.usage.cache_creation_input_tokens == 2
    assert response.usage.prompt_tokens_details == {"cached_tokens": 4}


STREAM_THINKING_WITH_TOOL = [
    'event: message_start',
    'data: {"type":"message_start","message":{"id":"msg_stream","usage":{"input_tokens":9,"output_tokens":1}}}',
    '',
    'event: content_block_start',
    'data: {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}',
    '',
    'event: content_block_delta',
    'data: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"Need the "}}',
    '',
    'event: content_block_delta',
    'data: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"weather tool."}}',
    '',
    'event: content_block_delta',
    'data: {"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"SIG=="}}',
    '',
    'event: content_block_stop',
    'data: {"type":"content_block_stop","index":0}',
    '',
    'event: content_block_start',
    'data: {"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"toolu_stream","name":"get_weather","input":{}}}',
    '',
    'event: content_block_delta',
    'data: {"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\\"location\\":\\"Paris\\"}"}}',
    '',
    'event: content_block_stop',
    'data: {"type":"content_block_stop","index":1}',
    '',
    'event: message_delta',
    'data: {"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":6}}',
    '',
    'event: message_stop',
    'data: {"type":"message_stop"}',
    '',
]


def _fake_httpx_client(monkeypatch, *, payload=None, sse_lines=None, captured=None):
    """Install a fake AsyncClient that serves one non-stream or stream response."""

    class FakeResponse:
        status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return payload

        async def aiter_lines(self):
            for line in sse_lines or []:
                yield line

    class StreamContext:
        async def __aenter__(self):
            return FakeResponse()

        async def __aexit__(self, *args):
            return False

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, headers=None, json=None):
            if captured is not None:
                captured.update(url=url, headers=headers, json=json)
            return FakeResponse()

        def stream(self, method, url, headers=None, json=None):
            if captured is not None:
                captured.update(url=url, headers=headers, json=json)
            return StreamContext()

    monkeypatch.setattr(anthropic_module.httpx, "AsyncClient", FakeClient)


def _stream_request(model):
    return ChatCompletionRequest(
        model=model,
        messages=[ChatMessage(role="user", content="weather in Paris?")],
        tools=SAMPLE_TOOLS,
        reasoning_effort="high",
        max_tokens=8000,
        stream=True,
    )


def _collect_stream(plugin, request, model):
    async def collect():
        stream = await plugin.chat_completion(
            request, model, {"api_key": "sk-live-123"}
        )
        return [chunk async for chunk in stream]

    return asyncio.run(collect())


def _assistant_tool_call_message(tool_id: str) -> ChatMessage:
    return ChatMessage(
        role="assistant",
        content=None,
        tool_calls=[
            {
                "id": tool_id,
                "type": "function",
                "function": {"name": "get_weather", "arguments": '{"location": "Paris"}'},
            }
        ],
    )


def test_streaming_emits_reasoning_before_tool_calls(monkeypatch):
    _fake_httpx_client(monkeypatch, sse_lines=STREAM_THINKING_WITH_TOOL)
    plugin = AnthropicProxyPlugin()
    model = _model()

    chunks = _collect_stream(plugin, _stream_request(model.id), model)

    reasoning = "".join(
        chunk.choices[0].delta.get("reasoning_content", "")
        for chunk in chunks
        if chunk.choices
    )
    assert reasoning == "Need the weather tool."

    reasoning_index = next(
        i
        for i, chunk in enumerate(chunks)
        if chunk.choices and chunk.choices[0].delta.get("reasoning_content")
    )
    tool_index = next(
        i
        for i, chunk in enumerate(chunks)
        if chunk.choices and chunk.choices[0].delta.get("tool_calls")
    )
    assert reasoning_index < tool_index
    assert chunks[-1].choices[0].finish_reason == "tool_calls"


def test_streamed_signed_thinking_is_replayed_for_tool_results(monkeypatch):
    _fake_httpx_client(monkeypatch, sse_lines=STREAM_THINKING_WITH_TOOL)
    plugin = AnthropicProxyPlugin()
    model = _model()
    _collect_stream(plugin, _stream_request(model.id), model)

    follow_up = ChatCompletionRequest(
        model=model.id,
        messages=[
            ChatMessage(role="user", content="weather in Paris?"),
            _assistant_tool_call_message("toolu_stream"),
            ChatMessage(role="tool", tool_call_id="toolu_stream", content="Sunny, 21C"),
        ],
        tools=SAMPLE_TOOLS,
        reasoning_effort="high",
        max_tokens=8000,
    )
    payload = plugin._build_payload(follow_up, model, {})
    assistant_blocks = payload["messages"][1]["content"]

    # Anthropic requires the assistant turn that issued a tool call to start
    # with the exact signed thinking block from the original response.
    assert assistant_blocks[0] == {
        "type": "thinking",
        "thinking": "Need the weather tool.",
        "signature": "SIG==",
    }
    assert assistant_blocks[1]["type"] == "tool_use"
    assert assistant_blocks[1]["id"] == "toolu_stream"


def test_non_streaming_signed_thinking_is_replayed_for_tool_results(monkeypatch):
    payload = {
        "id": "msg_1",
        "content": [
            {"type": "thinking", "thinking": "Call the tool.", "signature": "SIG2=="},
            {"type": "tool_use", "id": "toolu_nonstream", "name": "get_weather", "input": {}},
        ],
        "stop_reason": "tool_use",
        "usage": {"input_tokens": 4, "output_tokens": 2},
    }
    _fake_httpx_client(monkeypatch, payload=payload)
    plugin = AnthropicProxyPlugin()
    model = _model()

    request = ChatCompletionRequest(
        model=model.id,
        messages=[ChatMessage(role="user", content="weather?")],
        tools=SAMPLE_TOOLS,
        reasoning_effort="high",
        max_tokens=8000,
    )
    response = asyncio.run(
        plugin.chat_completion(request, model, {"api_key": "sk-live-123"})
    )
    assert response.choices[0].message.reasoning_content == "Call the tool."

    follow_up = ChatCompletionRequest(
        model=model.id,
        messages=[
            ChatMessage(role="user", content="weather?"),
            _assistant_tool_call_message("toolu_nonstream"),
            ChatMessage(role="tool", tool_call_id="toolu_nonstream", content="Rain"),
        ],
        tools=SAMPLE_TOOLS,
        reasoning_effort="high",
        max_tokens=8000,
    )
    follow_payload = plugin._build_payload(follow_up, model, {})
    assert follow_payload["messages"][1]["content"][0] == {
        "type": "thinking",
        "thinking": "Call the tool.",
        "signature": "SIG2==",
    }


def test_thinking_blocks_are_not_replayed_when_reasoning_is_disabled(monkeypatch):
    _fake_httpx_client(
        monkeypatch,
        sse_lines=STREAM_THINKING_WITH_TOOL,
    )
    plugin = AnthropicProxyPlugin()
    model = _model()
    _collect_stream(plugin, _stream_request(model.id), model)

    follow_up = ChatCompletionRequest(
        model=model.id,
        messages=[
            ChatMessage(role="user", content="weather in Paris?"),
            _assistant_tool_call_message("toolu_stream"),
            ChatMessage(role="tool", tool_call_id="toolu_stream", content="Sunny"),
        ],
        tools=SAMPLE_TOOLS,
        reasoning_effort="none",
        max_tokens=8000,
    )
    payload = plugin._build_payload(follow_up, model, {})
    assert "thinking" not in payload
    assert all(
        block["type"] != "thinking"
        for block in payload["messages"][1]["content"]
    )


def test_simulation_emits_reasoning_content():
    plugin = AnthropicProxyPlugin()
    model = _model()

    request = ChatCompletionRequest(
        model=model.id,
        messages=[ChatMessage(role="user", content="hi")],
        reasoning_effort="high",
    )
    response = plugin._mock_response(request, model, variables={"reasoning_effort": "high"})
    assert response.choices[0].message.reasoning_content.startswith(
        f"Simulated reasoning for {model.id} at high effort"
    )

    disabled = ChatCompletionRequest(
        model=model.id,
        messages=[ChatMessage(role="user", content="hi")],
        reasoning_effort="none",
    )
    response_none = plugin._mock_response(
        disabled, model, variables={"reasoning_effort": "high"}
    )
    assert getattr(response_none.choices[0].message, "reasoning_content", None) is None


def test_simulation_stream_emits_reasoning_before_content():
    plugin = AnthropicProxyPlugin()
    model = _model()

    request = ChatCompletionRequest(
        model=model.id,
        messages=[ChatMessage(role="user", content="hi")],
        reasoning_effort="high",
        stream=True,
    )

    async def collect():
        stream = await plugin.chat_completion(
            request, model, {"api_key": "test-key", "reasoning_effort": "high"}
        )
        return [chunk async for chunk in stream]

    chunks = asyncio.run(collect())
    reasoning_index = next(
        i
        for i, chunk in enumerate(chunks)
        if chunk.choices and chunk.choices[0].delta.get("reasoning_content")
    )
    content_index = next(
        i
        for i, chunk in enumerate(chunks)
        if chunk.choices and chunk.choices[0].delta.get("content")
    )
    assert reasoning_index < content_index
    assert chunks[-1].choices[0].finish_reason == "stop"


def test_simulation_tool_turn_emits_reasoning():
    plugin = AnthropicProxyPlugin()
    model = _model()
    request = ChatCompletionRequest(
        model=model.id,
        messages=[ChatMessage(role="user", content="weather?")],
        tools=SAMPLE_TOOLS,
        reasoning_effort="high",
        stream=True,
    )

    async def collect():
        stream = await plugin.chat_completion(
            request, model, {"api_key": "test-key", "reasoning_effort": "high"}
        )
        return [chunk async for chunk in stream]

    chunks = asyncio.run(collect())
    reasoning = "".join(
        chunk.choices[0].delta.get("reasoning_content", "")
        for chunk in chunks
        if chunk.choices
    )
    assert "get_weather" in reasoning
    assert chunks[-1].choices[0].finish_reason == "tool_calls"


def test_extra_body_reasoning_object_is_resolved():
    plugin = AnthropicProxyPlugin()
    model = _model()
    request = ChatCompletionRequest(
        model=model.id,
        messages=[ChatMessage(role="user", content="hi")],
        extra_body={"reasoning": {"effort": "max"}},
    )
    target, effort = plugin._resolve_reasoning(request, model, {})
    assert target == model.upstream_model
    assert effort == "max"


def test_payload_asks_for_summarized_thinking_and_can_opt_out():
    plugin = AnthropicProxyPlugin()
    model = _model()
    request = ChatCompletionRequest(
        model=model.id,
        messages=[ChatMessage(role="user", content="hi")],
        max_tokens=20000,
        reasoning_effort="high",
    )

    # Current Anthropic models omit thinking text unless display is summarized.
    assert plugin._build_payload(request, model, {})["thinking"] == {
        "type": "adaptive",
        "display": "summarized",
    }
    assert plugin._build_payload(
        request, model, {"thinking_display": "omitted"}
    )["thinking"] == {"type": "adaptive", "display": "omitted"}

    # A client-supplied thinking.display wins over the provider default.
    override = ChatCompletionRequest(
        model=model.id,
        messages=[ChatMessage(role="user", content="hi")],
        max_tokens=20000,
        reasoning_effort="high",
        extra_body={"thinking": {"display": "summarized"}},
    )
    assert plugin._build_payload(
        override, model, {"thinking_display": "omitted"}
    )["thinking"] == {"type": "adaptive", "display": "summarized"}


def test_payload_forwards_fallbacks_and_beta_header(monkeypatch):
    captured = {}
    _fake_httpx_client(
        monkeypatch,
        payload={
            "id": "msg_1",
            "model": "claude-opus-5-5",
            "content": [{"type": "text", "text": "Hi"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 1, "output_tokens": 1},
        },
        captured=captured,
    )
    plugin = AnthropicProxyPlugin()
    request = ChatCompletionRequest(
        model="claude-opus-5-5",
        messages=[ChatMessage(role="user", content="hi")],
        extra_body={"fallbacks": "default"},
    )
    asyncio.run(
        plugin.chat_completion(
            request,
            _model("claude-opus-5-5"),
            {"api_key": "sk-live-123"},
        )
    )

    assert captured["json"]["fallbacks"] == "default"
    assert "server-side-fallback-2026-07-01" in captured["headers"]["anthropic-beta"]


def test_non_streaming_fallback_prepends_downgrade_notice(monkeypatch):
    payload = {
        "id": "msg_fb",
        "model": "claude-opus-4-8",
        "content": [
            {
                "type": "fallback",
                "from": {"model": "claude-fable-5-2"},
                "to": {"model": "claude-opus-4-8"},
                "trigger": {"type": "refusal", "category": "cyber"},
            },
            {"type": "text", "text": "Hi! How can I help?"},
        ],
        "stop_reason": "end_turn",
        "usage": {
            "input_tokens": 535,
            "output_tokens": 264,
            "iterations": [
                {
                    "type": "message",
                    "model": "claude-fable-5-2",
                    "input_tokens": 535,
                    "output_tokens": 0,
                },
                {
                    "type": "fallback_message",
                    "model": "claude-opus-4-8",
                    "input_tokens": 412,
                    "output_tokens": 264,
                },
            ],
        },
    }
    _fake_httpx_client(monkeypatch, payload=payload)
    plugin = AnthropicProxyPlugin()
    model = _model("claude-fable-5-2")
    request = ChatCompletionRequest(
        model=model.id,
        messages=[ChatMessage(role="user", content="hi")],
    )

    response = asyncio.run(
        plugin.chat_completion(request, model, {"api_key": "sk-live-123"})
    )

    assert response.choices[0].message.content == (
        "The model has been downgraded to claude-opus-4-8\n\nHi! How can I help?"
    )


def test_sticky_fallback_is_detected_without_fallback_block(monkeypatch):
    payload = {
        "id": "msg_sticky",
        "model": "claude-opus-4-8",
        "content": [{"type": "text", "text": "Continuing."}],
        "stop_reason": "end_turn",
        "usage": {
            "input_tokens": 10,
            "output_tokens": 2,
            "iterations": [
                {
                    "type": "fallback_message",
                    "model": "claude-opus-4-8",
                    "input_tokens": 10,
                    "output_tokens": 2,
                }
            ],
        },
    }
    _fake_httpx_client(monkeypatch, payload=payload)
    plugin = AnthropicProxyPlugin()
    model = _model("claude-fable-5-2")
    request = ChatCompletionRequest(
        model=model.id,
        messages=[ChatMessage(role="user", content="hi")],
    )

    response = asyncio.run(
        plugin.chat_completion(request, model, {"api_key": "sk-live-123"})
    )

    assert response.choices[0].message.content.startswith(
        "The model has been downgraded to claude-opus-4-8"
    )


def test_dated_snapshot_model_does_not_trigger_notice(monkeypatch):
    payload = {
        "id": "msg_alias",
        "model": "claude-opus-5-5-20260101",
        "content": [{"type": "text", "text": "Same model."}],
        "stop_reason": "end_turn",
        "usage": {
            "input_tokens": 10,
            "output_tokens": 2,
            "iterations": [
                {
                    "type": "message",
                    "model": "claude-opus-5-5",
                    "input_tokens": 10,
                    "output_tokens": 2,
                }
            ],
        },
    }
    _fake_httpx_client(monkeypatch, payload=payload)
    plugin = AnthropicProxyPlugin()
    model = _model("claude-opus-5-5")
    request = ChatCompletionRequest(
        model=model.id,
        messages=[ChatMessage(role="user", content="hi")],
    )

    response = asyncio.run(
        plugin.chat_completion(request, model, {"api_key": "sk-live-123"})
    )

    assert response.choices[0].message.content == "Same model."


def test_streaming_fallback_notice_is_in_first_chunk(monkeypatch):
    sse_lines = [
        'event: message_start',
        'data: {"type":"message_start","message":{"id":"msg_stream","model":"claude-opus-4-8","usage":{"input_tokens":9,"output_tokens":0,"iterations":[{"type":"fallback_message","model":"claude-opus-4-8"}]}}}',
        '',
        'event: content_block_start',
        'data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}',
        '',
        'event: content_block_delta',
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hello"}}',
        '',
        'event: content_block_stop',
        'data: {"type":"content_block_stop","index":0}',
        '',
        'event: message_delta',
        'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":2}}',
        '',
        'event: message_stop',
        'data: {"type":"message_stop"}',
        '',
    ]
    _fake_httpx_client(monkeypatch, sse_lines=sse_lines)
    plugin = AnthropicProxyPlugin()
    model = _model("claude-fable-5-2")
    request = ChatCompletionRequest(
        model=model.id,
        messages=[ChatMessage(role="user", content="hi")],
        stream=True,
    )

    chunks = _collect_stream(plugin, request, model)

    assert chunks[0].choices[0].delta["content"] == (
        "The model has been downgraded to claude-opus-4-8\n\n"
    )
    answer = "".join(
        chunk.choices[0].delta.get("content", "")
        for chunk in chunks
        if chunk.choices
    )
    assert answer.endswith("Hello")


def test_thinking_summaries_are_exposed_as_reasoning(monkeypatch):
    payload = {
        "id": "msg_summary",
        "model": "claude-opus-5-5",
        "content": [
            {
                "type": "thinking",
                "thinking": "",
                "signature": "SIG==",
                "summaries": [
                    {"type": "summary_text", "text": "Checked the units first. "},
                    {"type": "summary_text", "text": "Then rounded."},
                ],
            },
            {"type": "text", "text": "The answer is 42."},
        ],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 5, "output_tokens": 3},
    }
    _fake_httpx_client(monkeypatch, payload=payload)
    plugin = AnthropicProxyPlugin()
    model = _model("claude-opus-5-5")
    request = ChatCompletionRequest(
        model=model.id,
        messages=[ChatMessage(role="user", content="hi")],
        reasoning_effort="high",
    )

    response = asyncio.run(
        plugin.chat_completion(request, model, {"api_key": "sk-live-123"})
    )

    assert response.choices[0].message.reasoning_content == (
        "Checked the units first. Then rounded."
    )


def test_streaming_thinking_summaries_are_exposed_as_reasoning(monkeypatch):
    sse_lines = [
        'event: message_start',
        'data: {"type":"message_start","message":{"id":"msg_summary","model":"claude-opus-5-5","usage":{"input_tokens":5,"output_tokens":0}}}',
        '',
        'event: content_block_start',
        'data: {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"","signature":""}}',
        '',
        'event: content_block_delta',
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"","summaries":[{"type":"summary_text","text":"Step one."}]}}',
        '',
        'event: content_block_stop',
        'data: {"type":"content_block_stop","index":0}',
        '',
        'event: content_block_start',
        'data: {"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}',
        '',
        'event: content_block_delta',
        'data: {"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"Done."}}',
        '',
        'event: content_block_stop',
        'data: {"type":"content_block_stop","index":1}',
        '',
        'event: message_delta',
        'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":2}}',
        '',
        'event: message_stop',
        'data: {"type":"message_stop"}',
        '',
    ]
    _fake_httpx_client(monkeypatch, sse_lines=sse_lines)
    plugin = AnthropicProxyPlugin()
    model = _model("claude-opus-5-5")
    request = ChatCompletionRequest(
        model=model.id,
        messages=[ChatMessage(role="user", content="hi")],
        reasoning_effort="high",
        stream=True,
    )

    chunks = _collect_stream(plugin, request, model)
    reasoning = "".join(
        chunk.choices[0].delta.get("reasoning_content", "")
        for chunk in chunks
        if chunk.choices
    )
    assert reasoning == "Step one."


def test_streaming_same_model_has_no_downgrade_notice(monkeypatch):
    sse_lines = [
        'event: message_start',
        'data: {"type":"message_start","message":{"id":"msg_ok","model":"claude-sonnet-5-5","usage":{"input_tokens":5,"output_tokens":0}}}',
        '',
        'event: content_block_start',
        'data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}',
        '',
        'event: content_block_delta',
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"All good."}}',
        '',
        'event: content_block_stop',
        'data: {"type":"content_block_stop","index":0}',
        '',
        'event: message_delta',
        'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":2}}',
        '',
        'event: message_stop',
        'data: {"type":"message_stop"}',
        '',
    ]
    _fake_httpx_client(monkeypatch, sse_lines=sse_lines)
    plugin = AnthropicProxyPlugin()
    model = _model()
    request = ChatCompletionRequest(
        model=model.id,
        messages=[ChatMessage(role="user", content="hi")],
        stream=True,
    )

    chunks = _collect_stream(plugin, request, model)

    assert "downgraded" not in "".join(
        chunk.choices[0].delta.get("content", "")
        for chunk in chunks
        if chunk.choices
    )


def test_upstream_error_surfaces_status_and_body_excerpt(monkeypatch):
    """Upstream 4xx/5xx failures raise with the status code and body text."""

    class ErrorResponse:
        status_code = 400

        async def aread(self):
            return (
                b'{"type":"error","error":{"type":"invalid_request_error",'
                b'"message":"Your credit balance is too low to access the '
                b'Anthropic API."}}'
            )

        @property
        def text(self):
            return (
                '{"type":"error","error":{"type":"invalid_request_error",'
                '"message":"Your credit balance is too low to access the '
                'Anthropic API."}}'
            )

    class StreamContext:
        async def __aenter__(self):
            return ErrorResponse()

        async def __aexit__(self, *args):
            return False

    class FailingClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, headers=None, json=None):
            return ErrorResponse()

        def stream(self, method, url, headers=None, json=None):
            return StreamContext()

    monkeypatch.setattr(anthropic_module.httpx, "AsyncClient", FailingClient)

    plugin = AnthropicProxyPlugin()
    model = _model()

    request = ChatCompletionRequest(
        model=model.id,
        messages=[ChatMessage(role="user", content="hi")],
        stream=False,
    )
    with pytest.raises(RuntimeError) as exc_info:
        asyncio.run(plugin.chat_completion(request, model, {"api_key": "sk-live-123"}))
    assert "400" in str(exc_info.value)
    assert "credit balance is too low" in str(exc_info.value)

    stream_request = ChatCompletionRequest(
        model=model.id,
        messages=[ChatMessage(role="user", content="hi")],
        stream=True,
    )
    with pytest.raises(RuntimeError) as stream_exc:
        asyncio.run(_collect_stream(plugin, stream_request, model))
    assert "400" in str(stream_exc.value)
    assert "credit balance is too low" in str(stream_exc.value)
