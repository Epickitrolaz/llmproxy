"""Tests for OpenAI Responses API (/v1/responses) and graph crosshair alignment."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List

import pytest
from fastapi.testclient import TestClient

from llmproxy.core.manager import plugin_manager
from llmproxy.main import app
from llmproxy.schemas import (
    Account,
    APIKeyCreate,
    ChatChoice,
    ChatChoiceDelta,
    ChatCompletionChunk,
    ChatCompletionResponse,
    ChatMessage,
    CompletionUsage,
)


@pytest.fixture(autouse=True)
def setup_responses_env():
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
    plugin_manager.update_plugin_config("antigravity", enabled=True, variables={"api_key": "test-key", "timeout": 60})
    plugin_manager.update_plugin_config("codex", enabled=True, variables={"api_key": "test-key"})
    plugin_manager.update_plugin_config("anthropic_proxy", enabled=True, variables={"api_key": "test-key"})
    plugin_manager.update_plugin_config("openrouter", enabled=True, variables={"api_key": "test-key"})
    plugin_manager.update_plugin_config("openai_compatible", enabled=True, variables={"api_key": ""})
    yield
    plugin_manager.accounts = original_accounts
    plugin_manager.api_keys = original_keys
    plugin_manager.logs = original_logs
    plugin_manager.total_requests_count = original_req_count
    plugin_manager._save_api_keys()
    plugin_manager._save_accounts()
    plugin_manager._save_logs()


def _parse_responses_sse(raw_text: str) -> List[Dict[str, Any]]:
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
            payload = json.loads(data_line)
            events.append({"event": ev_name, "data": payload})
    return events


def test_responses_non_streaming_test_model_and_plugins():
    with TestClient(app, headers={"X-Admin-Token": "test-admin-token"}) as client:
        for model in ("test-model", "cx/gpt-4o", "ag/gemini-3.8-flash", "ap/claude-sonnet-5-5"):
            resp = client.post(
                "/v1/responses",
                json={
                    "model": model,
                    "instructions": "Be concise.",
                    "input": "Hello Responses API",
                },
            )
            assert resp.status_code == 200, f"{model} failed: {resp.text}"
            data = resp.json()
            assert data["object"] == "response"
            assert data["status"] == "completed"
            assert data["id"].startswith("resp_")
            assert data["model"] == model
            assert data["output_text"]
            assert any(item["type"] == "message" for item in data["output"])
            assert data["usage"]["input_tokens"] > 0
            assert data["usage"]["output_tokens"] > 0
            assert data["usage"]["total_tokens"] == (
                data["usage"]["input_tokens"] + data["usage"]["output_tokens"]
            )


def test_responses_streaming_sse_sequence_and_usage():
    with TestClient(app, headers={"X-Admin-Token": "test-admin-token"}) as client:
        with client.stream(
            "POST",
            "/v1/responses",
            json={
                "model": "ag/gemini-3.8-flash",
                "input": "Stream this response",
                "stream": True,
            },
        ) as resp:
            assert resp.status_code == 200
            assert "text/event-stream" in resp.headers.get("content-type", "")
            body = resp.read().decode("utf-8")

        assert "data: [DONE]" not in body
        events = _parse_responses_sse(body)
        types = [ev["data"]["type"] for ev in events]
        assert types[0] == "response.created"
        assert types[1] == "response.in_progress"
        assert "response.output_text.delta" in types
        assert "response.output_text.done" in types
        assert "response.output_item.done" in types
        assert types[-1] == "response.completed"
        seqs = [ev["data"]["sequence_number"] for ev in events]
        assert seqs == list(range(len(events)))

        completed = events[-1]["data"]["response"]
        assert completed["status"] == "completed"
        assert completed["output_text"]
        assert completed["usage"]["total_tokens"] > 0


def test_responses_tools_non_streaming_and_streaming():
    tools = [
        {
            "type": "function",
            "name": "get_weather",
            "description": "Get weather for a city",
            "parameters": {
                "type": "object",
                "properties": {"location": {"type": "string"}},
                "required": ["location"],
            },
        }
    ]
    with TestClient(app, headers={"X-Admin-Token": "test-admin-token"}) as client:
        resp = client.post(
            "/v1/responses",
            json={
                "model": "cx/gpt-4o",
                "input": "What is the weather in Tokyo?",
                "tools": tools,
                "tool_choice": {"type": "function", "name": "get_weather"},
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        fc_items = [item for item in data["output"] if item["type"] == "function_call"]
        assert len(fc_items) >= 1
        assert fc_items[0]["name"] == "get_weather"
        assert fc_items[0]["call_id"]
        assert "location" in fc_items[0]["arguments"]

        with client.stream(
            "POST",
            "/v1/responses",
            json={
                "model": "cx/gpt-4o",
                "input": "What is the weather in Tokyo?",
                "tools": tools,
                "stream": True,
            },
        ) as sresp:
            assert sresp.status_code == 200
            events = _parse_responses_sse(sresp.read().decode("utf-8"))

        types = [ev["data"]["type"] for ev in events]
        assert "response.function_call_arguments.delta" in types
        assert "response.function_call_arguments.done" in types
        assert types[-1] == "response.completed"
        fc_out = [
            item
            for item in events[-1]["data"]["response"]["output"]
            if item["type"] == "function_call"
        ]
        assert len(fc_out) >= 1
        assert fc_out[0]["name"] == "get_weather"


def test_responses_input_translation_multimodal_tools_reasoning_and_cache(monkeypatch):
    captured: Dict[str, Any] = {}

    async def fake_chat_completion(request, model_config, variables, account=None):
        captured["request"] = request
        if request.stream:
            async def gen() -> AsyncIterator[ChatCompletionChunk]:
                yield ChatCompletionChunk(
                    id="chatcmpl-test",
                    model=request.model,
                    choices=[ChatChoiceDelta(index=0, delta={"role": "assistant", "content": ""})],
                )
                yield ChatCompletionChunk(
                    id="chatcmpl-test",
                    model=request.model,
                    choices=[ChatChoiceDelta(index=0, delta={"reasoning_content": "Thinking step."})],
                )
                yield ChatCompletionChunk(
                    id="chatcmpl-test",
                    model=request.model,
                    choices=[ChatChoiceDelta(index=0, delta={"content": "Final answer."})],
                )
                yield ChatCompletionChunk(
                    id="chatcmpl-test",
                    model=request.model,
                    choices=[ChatChoiceDelta(index=0, delta={}, finish_reason="stop")],
                    usage=CompletionUsage(
                        prompt_tokens=100,
                        completion_tokens=20,
                        total_tokens=120,
                        prompt_tokens_details={"cached_tokens": 64},
                        completion_tokens_details={"reasoning_tokens": 12},
                    ),
                )

            return gen()

        return ChatCompletionResponse(
            id="chatcmpl-test",
            model=request.model,
            choices=[
                ChatChoice(
                    index=0,
                    message=ChatMessage(
                        role="assistant",
                        content="Final answer.",
                        reasoning_content="Thinking step.",
                    ),
                    finish_reason="stop",
                )
            ],
            usage=CompletionUsage(
                prompt_tokens=100,
                completion_tokens=20,
                total_tokens=120,
                prompt_tokens_details={"cached_tokens": 64},
                completion_tokens_details={"reasoning_tokens": 12},
            ),
        )

    payload = {
        "model": "ag/gemini-3.8-flash",
        "instructions": "System rule.",
        "reasoning": {"effort": "high"},
        "prompt_cache_key": "cache-key-123",
        "text": {"format": {"type": "json_object"}},
        "input": [
            {"type": "message", "role": "developer", "content": "Dev hint."},
            {
                "type": "message",
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "Inspect this image", "cache_control": {"type": "ephemeral"}},
                    {"type": "input_image", "image_url": "data:image/png;base64,AAAA", "detail": "low"},
                ],
            },
            {
                "type": "function_call",
                "call_id": "call_abc",
                "name": "lookup",
                "arguments": '{"id": 1}',
            },
            {
                "type": "function_call_output",
                "call_id": "call_abc",
                "output": '{"ok": true}',
            },
        ],
    }

    with TestClient(app, headers={"X-Admin-Token": "test-admin-token"}) as client:
        plugin = plugin_manager.get_plugin("antigravity")
        monkeypatch.setattr(plugin, "chat_completion", fake_chat_completion)

        resp = client.post("/v1/responses", json=payload)
        assert resp.status_code == 200
        data = resp.json()

        sent = captured["request"]
        assert sent.reasoning_effort == "high"
        assert sent.extra_body["prompt_cache_key"] == "cache-key-123"
        assert sent.response_format == {"type": "json_object"}
        assert [m.role for m in sent.messages] == ["system", "system", "user", "assistant", "tool"]
        assert sent.messages[2].content[0] == {
            "type": "text",
            "text": "Inspect this image",
            "cache_control": {"type": "ephemeral"},
        }
        assert sent.messages[2].content[1] == {
            "type": "image_url",
            "image_url": {"url": "data:image/png;base64,AAAA", "detail": "low"},
        }
        assert sent.messages[3].tool_calls[0]["id"] == "call_abc"
        assert sent.messages[4].tool_call_id == "call_abc"

        assert data["output"][0]["type"] == "reasoning"
        assert data["output"][0]["summary"][0]["text"] == "Thinking step."
        assert data["output"][1]["type"] == "message"
        assert data["output_text"] == "Final answer."
        assert data["usage"]["input_tokens_details"]["cached_tokens"] == 64
        assert data["usage"]["output_tokens_details"]["reasoning_tokens"] == 12
        assert plugin_manager.logs[-1].cache_read_input_tokens == 64

        # Also test streaming reasoning + cache telemetry
        with client.stream("POST", "/v1/responses", json={**payload, "stream": True}) as sresp:
            assert sresp.status_code == 200
            events = _parse_responses_sse(sresp.read().decode("utf-8"))

        types = [ev["data"]["type"] for ev in events]
        assert "response.reasoning_summary_text.delta" in types
        assert "response.reasoning_summary_part.done" in types
        assert "response.output_text.delta" in types
        assert types[-1] == "response.completed"
        final_resp = events[-1]["data"]["response"]
        assert final_resp["usage"]["input_tokens_details"]["cached_tokens"] == 64
        assert final_resp["usage"]["output_tokens_details"]["reasoning_tokens"] == 12


def test_responses_previous_response_id_get_and_auth(monkeypatch):
    seen_histories: List[List[str]] = []

    async def fake_chat(request, model_config, variables, account=None):
        seen_histories.append([f"{m.role}:{m.content}" for m in request.messages])
        return ChatCompletionResponse(
            id="chatcmpl-hist",
            model=request.model,
            choices=[ChatChoice(index=0, message=ChatMessage(role="assistant", content=f"Reply {len(seen_histories)}"))],
            usage=CompletionUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        )

    api_key = plugin_manager.add_api_key(APIKeyCreate(name="test-client"))

    with TestClient(app, headers={"X-Admin-Token": "test-admin-token"}) as client:
        plugin = plugin_manager.get_plugin("antigravity")
        monkeypatch.setattr(plugin, "chat_completion", fake_chat)

        # Missing auth -> 401
        unauth = client.post("/v1/responses", json={"model": "ag/gemini-3.8-flash", "input": "Hi"})
        assert unauth.status_code == 401

        auth_headers = {"Authorization": f"Bearer {api_key.key}"}
        r1 = client.post(
            "/v1/responses",
            headers=auth_headers,
            json={"model": "ag/gemini-3.8-flash", "instructions": "Sys", "input": "Turn 1"},
        )
        assert r1.status_code == 200
        resp1 = r1.json()

        fetched = client.get(f"/v1/responses/{resp1['id']}", headers=auth_headers)
        assert fetched.status_code == 200
        assert fetched.json()["id"] == resp1["id"]

        r2 = client.post(
            "/v1/responses",
            headers=auth_headers,
            json={
                "model": "ag/gemini-3.8-flash",
                "previous_response_id": resp1["id"],
                "input": "Turn 2",
            },
        )
        assert r2.status_code == 200
        assert seen_histories[1] == ["system:Sys", "user:Turn 1", "assistant:Reply 1", "user:Turn 2"]

        # store=False skips persistence
        r3 = client.post(
            "/v1/responses",
            headers=auth_headers,
            json={"model": "ag/gemini-3.8-flash", "input": "Ephemeral", "store": False},
        )
        assert r3.status_code == 200
        assert client.get(f"/v1/responses/{r3.json()['id']}", headers=auth_headers).status_code == 404


def test_responses_account_failover(monkeypatch):
    acc1 = Account(id="acc_1", provider_id="antigravity", name="First", api_key="key-1", priority=1)
    acc2 = Account(id="acc_2", provider_id="antigravity", name="Second", api_key="key-2", priority=2)
    plugin_manager.accounts[acc1.id] = acc1
    plugin_manager.accounts[acc2.id] = acc2

    attempted: List[str] = []

    async def fake_chat(request, model_config, variables, account=None):
        attempted.append(account.id if account else "none")
        if account and account.id == "acc_1":
            raise RuntimeError("429 Too Many Requests")
        return ChatCompletionResponse(
            id="chatcmpl-failover",
            model=request.model,
            choices=[ChatChoice(index=0, message=ChatMessage(role="assistant", content="Recovered"))],
            usage=CompletionUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        )

    with TestClient(app, headers={"X-Admin-Token": "test-admin-token"}) as client:
        plugin = plugin_manager.get_plugin("antigravity")
        monkeypatch.setattr(plugin, "chat_completion", fake_chat)

        resp = client.post(
            "/v1/responses",
            json={"model": "ag/gemini-3.8-flash", "input": "Test failover"},
        )
        assert resp.status_code == 200
        assert resp.json()["output_text"] == "Recovered"
        assert set(attempted) == {"acc_1", "acc_2"}


def test_codex_native_responses_preserves_additional_tools_and_custom_tool_calls(monkeypatch):
    codex_acc = Account(
        id="acc_codex_live_mock",
        provider_id="codex",
        name="Codex OAuth",
        api_key="real-oauth-token",
        base_url="https://chatgpt.com/backend-api",
    )
    plugin_manager.accounts[codex_acc.id] = codex_acc

    captured_payloads: List[Dict[str, Any]] = []

    codex_cli_payload = {
        "model": "cx/gpt-6-luna",
        "stream": True,
        "tool_choice": "auto",
        "parallel_tool_calls": False,
        "reasoning": {"effort": "medium", "context": "all_turns"},
        "store": False,
        "include": ["reasoning.encrypted_content"],
        "prompt_cache_key": "sess-abc",
        "text": {"verbosity": "low"},
        "input": [
            {
                "type": "additional_tools",
                "id": "at_1",
                "role": "developer",
                "tools": [
                    {
                        "type": "namespace",
                        "name": "functions",
                        "description": "",
                        "tools": [
                            {
                                "type": "custom",
                                "name": "exec",
                                "description": "Run JS orchestrating tools",
                            },
                            {
                                "type": "function",
                                "name": "wait",
                                "description": "Wait",
                                "strict": False,
                                "parameters": {"type": "object", "properties": {}},
                            },
                        ],
                    }
                ],
            },
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "Run pwd"}],
            },
        ],
    }

    with TestClient(app, headers={"X-Admin-Token": "test-admin-token"}) as client:
        plugin = plugin_manager.get_plugin("codex")
        plugin_manager.accounts[codex_acc.id] = codex_acc

        async def fake_stream_events(url, headers, payload, timeout, account, proxy=None):
            captured_payloads.append(payload)
            yield {
                "type": "response.created",
                "sequence_number": 0,
                "response": {"id": "resp_codex_1", "object": "response", "status": "in_progress", "output": []},
            }
            yield {
                "type": "response.output_item.added",
                "sequence_number": 1,
                "output_index": 0,
                "item": {
                    "type": "custom_tool_call",
                    "id": "ctc_1",
                    "call_id": "call_exec_1",
                    "name": "exec",
                    "input": "",
                    "status": "in_progress",
                },
            }
            yield {
                "type": "response.custom_tool_call_input.delta",
                "sequence_number": 2,
                "output_index": 0,
                "item_id": "ctc_1",
                "delta": "await tools.exec_command({cmd:'pwd'});",
            }
            yield {
                "type": "response.output_item.done",
                "sequence_number": 3,
                "output_index": 0,
                "item": {
                    "type": "custom_tool_call",
                    "id": "ctc_1",
                    "call_id": "call_exec_1",
                    "name": "exec",
                    "input": "await tools.exec_command({cmd:'pwd'});",
                    "status": "completed",
                },
            }
            yield {
                "type": "response.completed",
                "sequence_number": 4,
                "response": {
                    "id": "resp_codex_1",
                    "object": "response",
                    "status": "completed",
                    "model": "gpt-6-luna",
                    "output": [
                        {
                            "type": "custom_tool_call",
                            "id": "ctc_1",
                            "call_id": "call_exec_1",
                            "name": "exec",
                            "input": "await tools.exec_command({cmd:'pwd'});",
                            "status": "completed",
                        }
                    ],
                    "usage": {
                        "input_tokens": 120,
                        "input_tokens_details": {"cached_tokens": 80},
                        "output_tokens": 15,
                        "total_tokens": 135,
                    },
                },
            }

        monkeypatch.setattr(plugin, "_stream_native_responses_events", fake_stream_events)

        with client.stream("POST", "/v1/responses", json=codex_cli_payload) as sresp:
            assert sresp.status_code == 200
            events = _parse_responses_sse(sresp.read().decode("utf-8"))

        assert len(captured_payloads) == 1
        sent = captured_payloads[0]
        assert sent["model"] == "gpt-6-luna"
        assert "temperature" not in sent
        assert "truncation" not in sent
        assert sent["tool_choice"] == "auto"
        assert sent["parallel_tool_calls"] is False
        assert sent["include"] == ["reasoning.encrypted_content"]
        assert sent["text"] == {"verbosity": "low"}
        assert sent["input"][0]["type"] == "additional_tools"
        assert sent["input"][0]["tools"][0]["type"] == "namespace"

        ev_types = [ev["data"]["type"] for ev in events]
        assert "response.custom_tool_call_input.delta" in ev_types
        assert ev_types[-1] == "response.completed"
        assert events[-1]["data"]["response"]["output"][0]["type"] == "custom_tool_call"
        assert plugin_manager.logs[-1].model == "cx/gpt-6-luna"
        assert plugin_manager.logs[-1].prompt_tokens == 120
        assert plugin_manager.logs[-1].completion_tokens == 15
        assert plugin_manager.logs[-1].cache_read_input_tokens == 80

        # Non-streaming native Responses passthrough
        non_stream_resp = client.post(
            "/v1/responses",
            json={**codex_cli_payload, "stream": False},
        )
        assert non_stream_resp.status_code == 200
        ns_data = non_stream_resp.json()
        assert ns_data["model"] == "cx/gpt-6-luna"
        assert ns_data["output"][0]["type"] == "custom_tool_call"


def test_responses_additional_tools_flattened_for_chat_plugins(monkeypatch):
    captured: Dict[str, Any] = {}

    async def fake_chat(request, model_config, variables, account=None):
        captured["request"] = request
        return ChatCompletionResponse(
            id="chatcmpl-flat",
            model=request.model,
            choices=[ChatChoice(index=0, message=ChatMessage(role="assistant", content="OK"))],
            usage=CompletionUsage(prompt_tokens=10, completion_tokens=2, total_tokens=12),
        )

    with TestClient(app, headers={"X-Admin-Token": "test-admin-token"}) as client:
        plugin = plugin_manager.get_plugin("antigravity")
        monkeypatch.setattr(plugin, "chat_completion", fake_chat)

        resp = client.post(
            "/v1/responses",
            json={
                "model": "ag/gemini-3.8-flash",
                "input": [
                    {
                        "type": "additional_tools",
                        "role": "developer",
                        "tools": [
                            {
                                "type": "namespace",
                                "name": "functions",
                                "tools": [
                                    {"type": "custom", "name": "exec", "description": "Run code"},
                                    {"type": "function", "name": "read_file", "description": "Read", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}},
                                ],
                            }
                        ],
                    },
                    {"type": "message", "role": "user", "content": "Hello"},
                ],
            },
        )
        assert resp.status_code == 200
        tool_names = [t["function"]["name"] for t in captured["request"].tools]
        assert tool_names == ["exec", "read_file"]


def test_graph_crosshair_uses_svg_screen_ctm_coordinates():
    app_js = Path("llmproxy/static/app.js").read_text(encoding="utf-8")
    style_css = Path("llmproxy/static/style.css").read_text(encoding="utf-8")

    assert "clientToSvgX" in app_js
    assert "getScreenCTM" in app_js
    assert "matrixTransform(ctm.inverse())" in app_js
    assert '"pointer-events": "none"' in app_js

    graph_svg_block = style_css.split(".graph-svg {", 1)[1].split("}", 1)[0]
    assert "height: auto" in graph_svg_block
