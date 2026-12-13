"""Tests for the Anthropic Messages API surface (/v1/messages)."""

from __future__ import annotations

import json
from typing import Any, AsyncIterator, Dict, List

import pytest
from fastapi.testclient import TestClient

from llmproxy.api.anthropic import (
    anthropic_request_to_chat,
    chat_response_to_anthropic,
)
from llmproxy.core.manager import plugin_manager
from llmproxy.main import app
from llmproxy.schemas import (
    ChatChoice,
    ChatCompletionResponse,
    ChatMessage,
    CompletionUsage,
)


@pytest.fixture(autouse=True)
def setup_messages_env():
    original_keys = dict(plugin_manager.api_keys)
    original_accounts = dict(plugin_manager.accounts)
    original_logs = list(plugin_manager.logs)
    original_req_count = plugin_manager.total_requests_count

    plugin_manager.discover_and_load_all()
    plugin_manager.accounts.clear()
    plugin_manager.api_keys.clear()
    plugin_manager.logs.clear()
    plugin_manager.total_requests_count = 0
    plugin_manager._save_api_keys()
    plugin_manager._save_accounts()
    plugin_manager._save_logs()
    plugin_manager.update_plugin_config(
        "anthropic_proxy", enabled=True, variables={"api_key": "test-key", "timeout": 60}
    )
    yield
    plugin_manager.accounts = original_accounts
    plugin_manager.api_keys = original_keys
    plugin_manager.logs = original_logs
    plugin_manager.total_requests_count = original_req_count
    plugin_manager._save_api_keys()
    plugin_manager._save_accounts()
    plugin_manager._save_logs()


def _parse_anthropic_sse(raw_text: str) -> List[Dict[str, Any]]:
    events: List[Dict[str, Any]] = []
    for block in raw_text.strip().split("\n\n"):
        if not block.strip():
            continue
        ev_name = None
        data_line = None
        for line in block.splitlines():
            if line.startswith("event:"):
                ev_name = line[6:].strip()
            elif line.startswith("data:"):
                data_line = line[5:].strip()
        if data_line is not None:
            events.append({"event": ev_name, "data": json.loads(data_line)})
    return events


# ---------------------------------------------------------------------------
# Request translation
# ---------------------------------------------------------------------------


def test_simple_string_request_translation():
    chat = anthropic_request_to_chat(
        {
            "model": "cu/claude-sonnet-5-5",
            "max_tokens": 1024,
            "system": "Be concise.",
            "messages": [{"role": "user", "content": "Hello"}],
        }
    )
    assert chat.model == "cu/claude-sonnet-5-5"
    assert chat.max_tokens == 1024
    assert [m.role for m in chat.messages] == ["system", "user"]
    assert chat.messages[0].content == "Be concise."
    assert chat.messages[1].content == "Hello"
    assert chat.stream is False


def test_system_blocks_and_cache_control_preserved():
    chat = anthropic_request_to_chat(
        {
            "model": "m",
            "max_tokens": 100,
            "system": [
                {
                    "type": "text",
                    "text": "cached instructions",
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "see attachment"},
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": "aGk=",
                            },
                        },
                    ],
                }
            ],
        }
    )
    system = chat.messages[0].content
    assert isinstance(system, list)
    assert system[0]["text"] == "cached instructions"
    assert system[0]["cache_control"] == {"type": "ephemeral"}
    user = chat.messages[1].content
    assert user[0]["type"] == "text"
    assert user[1]["type"] == "image_url"
    assert user[1]["image_url"]["url"].startswith("data:image/png;base64,")


def test_tool_use_and_tool_result_translation():
    chat = anthropic_request_to_chat(
        {
            "model": "m",
            "max_tokens": 100,
            "tools": [
                {
                    "name": "get_weather",
                    "description": "Get weather",
                    "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}},
                }
            ],
            "tool_choice": {"type": "tool", "name": "get_weather"},
            "messages": [
                {"role": "user", "content": "Weather?"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "Let me check."},
                        {
                            "type": "tool_use",
                            "id": "toolu_01",
                            "name": "get_weather",
                            "input": {"city": "Warsaw"},
                        },
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_01",
                            "content": "20C sunny",
                        }
                    ],
                },
            ],
        }
    )
    assert chat.tools[0]["function"]["name"] == "get_weather"
    assert chat.tools[0]["function"]["parameters"]["type"] == "object"
    assert chat.tool_choice == {"type": "function", "function": {"name": "get_weather"}}

    tool_msg = chat.messages[2]
    assert tool_msg.role == "tool"
    assert tool_msg.tool_call_id == "toolu_01"
    assert tool_msg.content == "20C sunny"
    assert chat.messages[1].role == "assistant"


def test_thinking_blocks_kept_for_replay_and_effort_mapping():
    chat = anthropic_request_to_chat(
        {
            "model": "m",
            "max_tokens": 100,
            "thinking": {"type": "enabled", "budget_tokens": 20000},
            "messages": [
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "thinking",
                            "thinking": "step by step",
                            "signature": "sig",
                        },
                        {"type": "text", "text": "Answer"},
                    ],
                },
                {"role": "user", "content": "continue"},
            ],
        }
    )
    assert chat.reasoning_effort == "high"
    assistant = chat.messages[0]
    assert getattr(assistant, "thinking_blocks", None) == [
        {"type": "thinking", "thinking": "step by step", "signature": "sig"}
    ]
    assert assistant.content == [{"type": "text", "text": "Answer"}]


def test_thinking_disabled_maps_to_none_effort():
    chat = anthropic_request_to_chat(
        {
            "model": "m",
            "max_tokens": 100,
            "thinking": {"type": "disabled"},
            "messages": [{"role": "user", "content": "hi"}],
        }
    )
    assert chat.reasoning_effort == "none"


def test_tool_choice_variants_and_metadata_user():
    chat = anthropic_request_to_chat(
        {
            "model": "m",
            "max_tokens": 50,
            "tool_choice": {"type": "any"},
            "metadata": {"user_id": "user_abc"},
            "messages": [{"role": "user", "content": "hi"}],
        }
    )
    assert chat.tool_choice == "required"
    assert chat.user == "user_abc"


# ---------------------------------------------------------------------------
# Response translation
# ---------------------------------------------------------------------------


def test_chat_response_to_anthropic_text_and_usage():
    resp = ChatCompletionResponse(
        id="chatcmpl-abc",
        model="ap/claude-sonnet-5-5",
        choices=[
            ChatChoice(
                index=0,
                message=ChatMessage(role="assistant", content="Hello there"),
                finish_reason="stop",
            )
        ],
        usage=CompletionUsage(
            prompt_tokens=12,
            completion_tokens=5,
            total_tokens=17,
            cache_read_input_tokens=4,
        ),
    )
    msg = chat_response_to_anthropic(resp, "cu/claude-sonnet-5-5")
    assert msg["type"] == "message"
    assert msg["role"] == "assistant"
    assert msg["model"] == "cu/claude-sonnet-5-5"
    assert msg["stop_reason"] == "end_turn"
    assert msg["content"] == [{"type": "text", "text": "Hello there"}]
    assert msg["usage"]["input_tokens"] == 12
    assert msg["usage"]["output_tokens"] == 5
    assert msg["usage"]["cache_read_input_tokens"] == 4


def test_chat_response_tool_use_translation():
    resp = ChatCompletionResponse(
        id="chatcmpl-abc",
        model="m",
        choices=[
            ChatChoice(
                index=0,
                message=ChatMessage(
                    role="assistant",
                    content=None,
                    tool_calls=[
                        {
                            "id": "toolu_02",
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "arguments": '{"city": "Paris"}',
                            },
                        }
                    ],
                ),
                finish_reason="tool_calls",
            )
        ],
        usage=CompletionUsage(prompt_tokens=10, completion_tokens=8, total_tokens=18),
    )
    msg = chat_response_to_anthropic(resp, "m")
    assert msg["stop_reason"] == "tool_use"
    assert msg["content"] == [
        {
            "type": "tool_use",
            "id": "toolu_02",
            "name": "get_weather",
            "input": {"city": "Paris"},
        }
    ]


# ---------------------------------------------------------------------------
# End-to-end via TestClient against the simulated Anthropic provider
# ---------------------------------------------------------------------------


def test_messages_non_streaming_end_to_end():
    with TestClient(app, headers={"X-Admin-Token": "test-admin-token"}) as client:
        resp = client.post(
            "/v1/messages",
            json={
                "model": "ap/claude-sonnet-5-5",
                "max_tokens": 256,
                "system": "Be concise.",
                "messages": [{"role": "user", "content": "Say hi"}],
            },
        )
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["type"] == "message"
        assert data["role"] == "assistant"
        assert data["stop_reason"] == "end_turn"
        assert data["usage"]["input_tokens"] > 0
        assert data["usage"]["output_tokens"] > 0
        assert any(b["type"] == "text" for b in data["content"])


def test_messages_streaming_event_sequence():
    with TestClient(app, headers={"X-Admin-Token": "test-admin-token"}) as client:
        with client.stream(
            "POST",
            "/v1/messages",
            json={
                "model": "ap/claude-sonnet-5-5",
                "max_tokens": 256,
                "stream": True,
                "messages": [{"role": "user", "content": "Stream this"}],
            },
        ) as resp:
            assert resp.status_code == 200
            assert "text/event-stream" in resp.headers.get("content-type", "")
            body = resp.read().decode("utf-8")

    events = _parse_anthropic_sse(body)
    types = [ev["data"]["type"] for ev in events]
    assert types[0] == "message_start"
    assert "content_block_delta" in types
    assert types[-1] == "message_stop"
    # Every block must be a named SSE event with both an event: and data: line.
    assert all(ev["event"] for ev in events)
    assert "content_block_stop" in types
    # message_delta with usage precedes message_stop
    assert types[-2] == "message_delta"
    final = events[-2]["data"]
    assert final["usage"]["output_tokens"] > 0
    assert final["delta"]["stop_reason"] in ("end_turn", "max_tokens", "tool_use")

    text = "".join(
        ev["data"]["delta"].get("text", "")
        for ev in events
        if ev["data"]["type"] == "content_block_delta"
    )
    assert text  # streamed text reached the client


def test_messages_model_not_found_returns_anthropic_error():
    with TestClient(app, headers={"X-Admin-Token": "test-admin-token"}) as client:
        resp = client.post(
            "/v1/messages",
            json={
                "model": "no/such-model",
                "max_tokens": 10,
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert resp.status_code == 404
        data = resp.json()
        assert data["type"] == "error"
        assert data["error"]["type"] == "invalid_request_error"


def test_messages_count_tokens():
    with TestClient(app, headers={"X-Admin-Token": "test-admin-token"}) as client:
        resp = client.post(
            "/v1/messages/count_tokens",
            json={
                "model": "ap/claude-sonnet-5-5",
                "max_tokens": 10,
                "messages": [{"role": "user", "content": "Count these tokens please"}],
            },
        )
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["input_tokens"] > 1


def test_messages_tools_round_trip_reaches_plugin():
    """A tool-use loop through /v1/messages produces a tool_use block."""
    with TestClient(app, headers={"X-Admin-Token": "test-admin-token"}) as client:
        # First turn: ask with a tool; the simulated provider returns a tool_use.
        resp = client.post(
            "/v1/messages",
            json={
                "model": "ap/claude-sonnet-5-5",
                "max_tokens": 128,
                "tools": [
                    {
                        "name": "get_weather",
                        "description": "Weather lookup",
                        "input_schema": {
                            "type": "object",
                            "properties": {"city": {"type": "string"}},
                        },
                    }
                ],
                "messages": [{"role": "user", "content": "Weather in Paris?"}],
            },
        )
        assert resp.status_code == 200, resp.text
        data = resp.json()
        tool_blocks = [b for b in data["content"] if b["type"] == "tool_use"]
        assert tool_blocks, data
        assert tool_blocks[0]["name"] in ("get_weather", "test_tool")
