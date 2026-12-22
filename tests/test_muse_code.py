"""Tests for Muse Code 1.5.1 compatibility endpoints."""

from __future__ import annotations

import json
from typing import Any, Dict, List

import httpx
import pytest
from fastapi.testclient import TestClient

from llmproxy.core.manager import plugin_manager
from llmproxy.main import app
from llmproxy.schemas import Account, APIKeyCreate, LoadBalancingRule
from templates.opencode_go import DEFAULT_MODELS


@pytest.fixture(autouse=True)
def setup_muse_env():
    original_keys = dict(plugin_manager.api_keys)
    original_accounts = dict(plugin_manager.accounts)
    original_rules = dict(plugin_manager.rules)
    original_logs = list(plugin_manager.logs)
    original_req_count = plugin_manager.total_requests_count
    original_configs = dict(plugin_manager.configs)

    plugin_manager.discover_and_load_all()
    plugin_manager.accounts.clear()
    plugin_manager.api_keys.clear()
    plugin_manager.rules.clear()
    plugin_manager.logs.clear()
    plugin_manager.total_requests_count = 0
    plugin_manager._save_api_keys()
    plugin_manager._save_accounts()
    plugin_manager._save_logs()
    plugin_manager.update_plugin_config(
        "opencode_go",
        enabled=True,
        variables={"base_url": "https://opencode.ai/inference/go/openai/v1", "timeout": 60},
    )
    yield
    plugin_manager.accounts = original_accounts
    plugin_manager.api_keys = original_keys
    plugin_manager.rules = original_rules
    plugin_manager.logs = original_logs
    plugin_manager.total_requests_count = original_req_count
    plugin_manager.configs = original_configs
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
            events.append({"event": ev_name, "data": json.loads(data_line)})
    return events


def test_opencode_go_includes_muse_ember_metadata():
    ember = next((m for m in DEFAULT_MODELS if m.id == "ocg/muse-ember-1.1"), None)
    assert ember is not None
    assert ember.upstream_model == "muse-ember-1.1"
    assert ember.context_window == 1048576
    assert ember.max_tokens == 270000
    assert ember.supports_vision is True
    assert ember.reasoning_levels == ["minimal", "low", "medium", "high", "xhigh", "max"]


def test_muse_code_models_lists_prefixed_and_bare_muse_aliases():
    plugin_manager.rules["rule_muse"] = LoadBalancingRule(
        id="rule_muse",
        model_id="muse-router",
        name="Muse Router",
        enabled=True,
        targets=["ocg/muse-ember-1.1"],
    )
    with TestClient(app, headers={"X-Admin-Token": "test-admin-token"}) as client:
        resp = client.get("/muse-code/models")
        assert resp.status_code == 200
        body = resp.json()
        assert body["object"] == "list"
        by_id = {m["id"]: m for m in body["data"]}

        assert "muse-router" in by_id
        assert "ocg/muse-ember-1.1" in by_id
        assert "muse-ember-1.1" in by_id
        assert "ocg/muse-spark-1.3-contributor" in by_id
        assert "muse-spark-1.3-contributor" in by_id

        ember = by_id["muse-ember-1.1"]
        assert ember["owned_by"] == "opencode_go"
        assert ember["context_window"] == 1048576
        assert ember["max_tokens"] == 270000
        assert ember["supports_vision"] is True
        assert ember["reasoning_levels"] == ["minimal", "low", "medium", "high", "xhigh", "max"]


def test_muse_code_models_respects_disabled_plugin():
    plugin_manager.update_plugin_config("opencode_go", enabled=False)
    with TestClient(app, headers={"X-Admin-Token": "test-admin-token"}) as client:
        resp = client.get("/muse-code/models")
        assert resp.status_code == 200
        ids = {m["id"] for m in resp.json()["data"]}
        assert "ocg/muse-ember-1.1" not in ids
        assert "muse-ember-1.1" not in ids


def test_muse_code_models_and_responses_enforce_bearer_auth():
    key = plugin_manager.add_api_key(APIKeyCreate(name="Muse CLI", key="sk-muse-local"))
    assert key.key == "sk-muse-local"

    with TestClient(app, headers={"X-Admin-Token": "test-admin-token"}) as client:
        assert client.get("/muse-code/models").status_code == 401
        assert (
            client.get(
                "/muse-code/models",
                headers={"Authorization": "Bearer wrong-key"},
            ).status_code
            == 401
        )
        assert (
            client.get(
                "/muse-code/models",
                headers={"Authorization": "Bearer sk-muse-local"},
            ).status_code
            == 200
        )
        assert (
            client.post(
                "/responses",
                json={"model": "muse-ember-1.1", "input": "hi"},
            ).status_code
            == 401
        )


def test_root_and_v1_responses_route_bare_muse_ember_to_opencode_go(monkeypatch):
    plugin_manager.accounts["acc_go"] = Account(
        id="acc_go",
        provider_id="opencode_go",
        name="Go Key",
        api_key="oc_sk_live_test",
    )
    captured_bodies: List[Dict[str, Any]] = []
    captured_headers: List[Dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_headers.append(dict(request.headers))
        payload = json.loads(request.content.decode("utf-8"))
        captured_bodies.append(payload)
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-go-1",
                "object": "chat.completion",
                "created": 1797959716,
                "model": "muse-ember-1.1",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "4"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 20,
                    "completion_tokens": 2,
                    "total_tokens": 22,
                    "prompt_tokens_details": {"cached_tokens": 5},
                },
            },
        )

    transport = httpx.MockTransport(handler)
    real_async_client = httpx.AsyncClient

    def mock_client(*args, **kwargs):
        kwargs["transport"] = transport
        return real_async_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", mock_client)

    with TestClient(app, headers={"X-Admin-Token": "test-admin-token"}) as client:
        for path in ("/responses", "/v1/responses"):
            resp = client.post(
                path,
                json={
                    "model": "muse-ember-1.1",
                    "instructions": "Be concise.",
                    "input": [
                        {"type": "message", "role": "developer", "content": "Use tools carefully."},
                        {"type": "message", "role": "user", "content": "What is 2 + 2?"},
                    ],
                    "tools": [
                        {
                            "type": "namespace",
                            "name": "fs",
                            "tools": [
                                {
                                    "type": "function",
                                    "name": "read_file",
                                    "description": "Read a file",
                                    "parameters": {"type": "object", "properties": {}},
                                }
                            ],
                        }
                    ],
                    "reasoning": {"effort": "minimal", "summary": "auto"},
                    "prompt_cache_key": "tbh:main:session-1",
                    "store": False,
                },
            )
            assert resp.status_code == 200, f"{path} failed: {resp.text}"
            data = resp.json()
            assert data["object"] == "response"
            assert data["status"] == "completed"
            assert data["model"] == "muse-ember-1.1"
            assert data["output_text"] == "4"
            assert data["usage"]["input_tokens_details"]["cached_tokens"] == 5

    assert len(captured_bodies) == 2
    for sent in captured_bodies:
        assert sent["model"] == "muse-ember-1.1"
        assert sent["reasoning_effort"] == "minimal"
        assert sent["prompt_cache_key"] == "tbh:main:session-1"
        assert sent["messages"][0]["role"] == "system"
        assert sent["messages"][1]["role"] == "system"
        assert sent["tools"][0]["type"] == "function"
        assert sent["tools"][0]["function"]["name"] == "read_file"
    assert captured_headers[0]["authorization"] == "Bearer oc_sk_live_test"
    assert captured_headers[0]["x-opencode-session"]


def test_root_responses_streams_sse_for_bare_muse_ember(monkeypatch):
    plugin_manager.accounts["acc_go"] = Account(
        id="acc_go",
        provider_id="opencode_go",
        name="Go Key",
        api_key="oc_sk_live_test",
    )

    sse_lines = "\n".join(
        [
            'data: {"id":"chatcmpl-s1","object":"chat.completion.chunk","created":1797959716,"model":"muse-ember-1.1","choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}',
            "",
            'data: {"id":"chatcmpl-s1","object":"chat.completion.chunk","created":1797959716,"model":"muse-ember-1.1","choices":[{"index":0,"delta":{"content":"4"},"finish_reason":null}]}',
            "",
            'data: {"id":"chatcmpl-s1","object":"chat.completion.chunk","created":1797959716,"model":"muse-ember-1.1","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":1,"total_tokens":11,"prompt_tokens_details":{"cached_tokens":4}}}',
            "",
            "data: [DONE]",
            "",
        ]
    ).encode("utf-8")

    def handler(request: httpx.Request) -> httpx.Response:
        sent = json.loads(request.content.decode("utf-8"))
        assert sent["stream"] is True
        assert sent["stream_options"]["include_usage"] is True
        assert sent["model"] == "muse-ember-1.1"
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=sse_lines,
        )

    transport = httpx.MockTransport(handler)
    real_async_client = httpx.AsyncClient

    def mock_client(*args, **kwargs):
        kwargs["transport"] = transport
        return real_async_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", mock_client)

    with TestClient(app, headers={"X-Admin-Token": "test-admin-token"}) as client:
        resp = client.post(
            "/responses",
            json={
                "model": "muse-ember-1.1",
                "input": "What is 2 + 2?",
                "stream": True,
                "store": False,
            },
        )
        assert resp.status_code == 200
        events = _parse_responses_sse(resp.text)
        ev_names = [e["event"] for e in events]
        assert "response.created" in ev_names
        assert "response.output_text.delta" in ev_names
        assert ev_names[-1] == "response.completed"
        final = events[-1]["data"]["response"]
        assert final["model"] == "muse-ember-1.1"
        assert final["output_text"] == "4"
        assert final["usage"]["input_tokens_details"]["cached_tokens"] == 4


def test_root_responses_unknown_model_and_get_stored():
    with TestClient(app, headers={"X-Admin-Token": "test-admin-token"}) as client:
        not_found = client.post(
            "/responses",
            json={"model": "does-not-exist", "input": "hi"},
        )
        assert not_found.status_code == 404

        stored = client.post(
            "/responses",
            json={"model": "muse-ember-1.1", "input": "hi", "store": True},
        )
        assert stored.status_code == 200
        resp_id = stored.json()["id"]
        fetched = client.get(f"/responses/{resp_id}")
        assert fetched.status_code == 200
        assert fetched.json()["id"] == resp_id


def test_root_responses_propagates_upstream_error(monkeypatch):
    plugin_manager.accounts["acc_go"] = Account(
        id="acc_go",
        provider_id="opencode_go",
        name="Go Key",
        api_key="oc_sk_live_test",
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(502, json={"error": {"message": "upstream down"}})

    transport = httpx.MockTransport(handler)
    real_async_client = httpx.AsyncClient

    def mock_client(*args, **kwargs):
        kwargs["transport"] = transport
        return real_async_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", mock_client)

    with TestClient(app, headers={"X-Admin-Token": "test-admin-token"}) as client:
        resp = client.post(
            "/responses",
            json={"model": "muse-ember-1.1", "input": "hi"},
        )
        assert resp.status_code == 500
        assert "502" in resp.text
