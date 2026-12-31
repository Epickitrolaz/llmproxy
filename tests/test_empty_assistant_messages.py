"""Regression tests for empty assistant turns in chat history.

A model call can finish with zero completion tokens, leaving an assistant
message with ``content: null`` and no tool calls in the client history. Strict
upstreams (NanoGPT, for example) reject the next request with
``invalid_assistant_message``. LLMProxy should drop only those no-op turns
before forwarding so the session can continue.
"""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from llmproxy.core.manager import plugin_manager
from llmproxy.core.multimodal import drop_empty_assistant_messages
from llmproxy.main import app
from llmproxy.schemas import (
    ChatChoice,
    ChatCompletionResponse,
    ChatMessage,
    CompletionUsage,
)

client = TestClient(app, headers={"X-Admin-Token": "test-admin-token"})


@pytest.fixture(autouse=True)
def clean_state():
    original_logs = list(plugin_manager.logs)
    original_requests = plugin_manager.total_requests_count
    original_configs = json.loads(json.dumps(plugin_manager.configs))
    plugin_manager.logs.clear()
    plugin_manager.total_requests_count = 0
    yield
    plugin_manager.logs = original_logs
    plugin_manager.total_requests_count = original_requests
    plugin_manager.configs = original_configs
    plugin_manager._save_logs()
    plugin_manager._save_configs()


def _msg(role: str, content, **extra):
    return ChatMessage(role=role, content=content, **extra)


def test_drops_empty_assistant_variants():
    messages = [
        _msg("system", "You are helpful."),
        _msg("user", "Find me a download link."),
        _msg("assistant", None),
        _msg("assistant", ""),
        _msg("assistant", "   \n"),
        _msg("assistant", []),
        _msg("assistant", [{"type": "text", "text": "  "}]),
        _msg("user", "Continue"),
    ]

    cleaned, removed = drop_empty_assistant_messages(messages)

    assert removed == 5
    assert [m.role for m in cleaned] == ["system", "user", "user"]
    assert cleaned[-1].content == "Continue"


def test_keeps_meaningful_assistant_turns():
    tool_call = {
        "id": "call_1",
        "type": "function",
        "function": {"name": "web_search", "arguments": "{}"},
    }
    messages = [
        _msg("user", "hi"),
        _msg("assistant", None, tool_calls=[tool_call]),
        _msg("assistant", None, reasoning_content="thinking..."),
        _msg("assistant", None, reasoning="thinking..."),
        _msg("assistant", "hello"),
        _msg("assistant", [{"type": "text", "text": "hello"}]),
        _msg("tool", "result", tool_call_id="call_1"),
    ]

    cleaned, removed = drop_empty_assistant_messages(messages)

    assert removed == 0
    assert cleaned == messages


def test_dict_messages_are_supported():
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": None},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "x"}]},
        {"role": "user", "content": "Continue"},
    ]

    cleaned, removed = drop_empty_assistant_messages(messages)

    assert removed == 1
    assert len(cleaned) == 3
    assert cleaned[1]["tool_calls"] == [{"id": "x"}]


def test_all_empty_assistant_history_is_left_unchanged():
    messages = [_msg("assistant", None)]
    cleaned, removed = drop_empty_assistant_messages(messages)
    assert removed == 0
    assert cleaned == messages


def test_chat_completions_removes_empty_assistant_turn_before_upstream(monkeypatch):
    plugin = plugin_manager.get_plugin("mock_provider")
    if plugin is None:
        pytest.skip("mock provider is not loaded")

    plugin_manager.update_plugin_config("mock_provider", enabled=True, variables={})
    captured = {}

    async def fake_chat_completion(request, model_config, variables, account=None):
        captured["messages"] = [m.model_dump(exclude_none=True) for m in request.messages]
        return ChatCompletionResponse(
            id="chatcmpl-empty-assistant-test",
            model=model_config.id,
            choices=[
                ChatChoice(
                    index=0,
                    message=ChatMessage(role="assistant", content="Continuing."),
                    finish_reason="stop",
                )
            ],
            usage=CompletionUsage(prompt_tokens=10, completion_tokens=2, total_tokens=12),
        )

    monkeypatch.setattr(plugin, "chat_completion", fake_chat_completion)

    payload = {
        "model": "mock/mock-gpt-4o",
        "messages": [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Find me a download link."},
            {"role": "assistant", "content": None},
            {"role": "user", "content": "Continue"},
        ],
    }
    response = client.post("/v1/chat/completions", json=payload)

    assert response.status_code == 200, response.text
    assert response.json()["choices"][0]["message"]["content"] == "Continuing."
    forwarded = captured["messages"]
    assert [m["role"] for m in forwarded] == ["system", "user", "user"]
    assert forwarded[-1]["content"] == "Continue"
    assert all(not (m["role"] == "assistant" and not m.get("content")) for m in forwarded)


def test_chat_completions_keeps_reasoning_and_tool_call_assistant_turns(monkeypatch):
    plugin = plugin_manager.get_plugin("mock_provider")
    if plugin is None:
        pytest.skip("mock provider is not loaded")

    plugin_manager.update_plugin_config("mock_provider", enabled=True, variables={})
    captured = {}

    async def fake_chat_completion(request, model_config, variables, account=None):
        captured["messages"] = [m.model_dump(exclude_none=True) for m in request.messages]
        return ChatCompletionResponse(
            id="chatcmpl-reasoning-test",
            model=model_config.id,
            choices=[
                ChatChoice(
                    index=0,
                    message=ChatMessage(role="assistant", content="OK"),
                    finish_reason="stop",
                )
            ],
        )

    monkeypatch.setattr(plugin, "chat_completion", fake_chat_completion)

    payload = {
        "model": "mock/mock-gpt-4o",
        "messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": None, "reasoning_content": "thinking..."},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "web_search", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "result"},
        ],
    }
    response = client.post("/v1/chat/completions", json=payload)

    assert response.status_code == 200, response.text
    forwarded = captured["messages"]
    assert len(forwarded) == 4
    assert forwarded[1]["reasoning_content"] == "thinking..."
    assert forwarded[2]["tool_calls"][0]["id"] == "call_1"
