"""Upstream errors must propagate so the router can fail over to the next account.

A provider plugin that turns an error into a simulated ChatCompletionResponse
makes the router believe the account succeeded, so later accounts are never
tried. These tests exercise the real OpenAI-compatible template, the one that
used to swallow every upstream failure.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any, Dict

import httpx
import pytest
from fastapi.testclient import TestClient

from llmproxy.core.manager import plugin_manager
from llmproxy.main import app
from llmproxy.schemas import Account, AccountCreate, ChatCompletionRequest, PluginModelConfig

client = TestClient(app)

PROVIDER = "openai_compatible"
MODEL = "compat/default-model"


@pytest.fixture
def two_accounts():
    original_accounts = dict(plugin_manager.accounts)
    original_configs = json.loads(json.dumps(plugin_manager.configs))
    for account in list(plugin_manager.get_accounts(PROVIDER)):
        plugin_manager.delete_account(account.id)

    accounts = [
        plugin_manager.add_account(
            AccountCreate(
                provider_id=PROVIDER,
                name=f"Upstream {index}",
                api_key=f"sk-real-{index}",
                base_url="http://upstream.test/v1",
                priority=rank,
            )
        )
        for rank, index in enumerate(("A", "B"), start=1)
    ]
    plugin_manager.update_plugin_config(
        PROVIDER,
        enabled=True,
        variables={
            "base_url": "http://upstream.test/v1",
            "load_balancing_strategy": "fallback",
            "account_switch_wait": 0,
            "account_switch_cooldown": 0,
        },
    )
    yield accounts

    plugin_manager.accounts = original_accounts
    plugin_manager.configs = original_configs
    plugin_manager._save_accounts()


def _http_error(url: str, status: int, message: str) -> httpx.HTTPStatusError:
    request = httpx.Request("POST", url)
    response = httpx.Response(
        status,
        json={"error": {"message": message}},
        request=request,
    )
    return httpx.HTTPStatusError(message, request=request, response=response)


def test_non_streaming_upstream_error_fails_over(monkeypatch, two_accounts):
    attempted = []

    async def fake_post(self, url, headers=None, json=None, **kwargs):
        key = (headers or {}).get("Authorization")
        attempted.append(key)
        if key == "Bearer sk-real-A":
            raise _http_error(url, 400, "image input is not supported")
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-ok",
                "model": MODEL,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "from B"},
                        "finish_reason": "stop",
                    }
                ],
            },
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)

    response = client.post(
        "/v1/chat/completions",
        json={
            "model": MODEL,
            "messages": [{"role": "user", "content": "ping"}],
        },
    )

    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == "from B"
    assert attempted == ["Bearer sk-real-A", "Bearer sk-real-B"]


class _FakeStream:
    def __init__(self, lines, error=None):
        self._lines = lines
        self._error = error

    async def __aenter__(self):
        if self._error is not None:
            raise self._error
        return self

    async def __aexit__(self, *args):
        return False

    def raise_for_status(self):
        return None

    async def aiter_lines(self):
        for line in self._lines:
            yield line


def test_streaming_upstream_error_fails_over(monkeypatch, two_accounts):
    attempted = []

    def fake_stream(self, method, url, headers=None, json_body=None, **kwargs):

        key = (headers or {}).get("Authorization")
        attempted.append(key)
        if key == "Bearer sk-real-A":
            return _FakeStream([], _http_error(url, 403, "temporary terms-of-service lock"))
        chunk = {
            "id": "chatcmpl-ok",
            "model": MODEL,
            "choices": [
                {"index": 0, "delta": {"role": "assistant", "content": "from B"}}
            ],
        }
        final = {
            "id": "chatcmpl-ok",
            "model": MODEL,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        }
        return _FakeStream(
            [
                f"data: {json.dumps(chunk)}\n\n",
                f"data: {json.dumps(final)}\n\n",
                "data: [DONE]\n\n",
            ]
        )

    monkeypatch.setattr(httpx.AsyncClient, "stream", fake_stream)

    response = client.post(
        "/v1/chat/completions",
        json={
            "model": MODEL,
            "messages": [{"role": "user", "content": "ping"}],
            "stream": True,
        },
    )

    assert response.status_code == 200
    assert '"content":"from B"' in response.text
    assert '"error"' not in response.text
    assert attempted == ["Bearer sk-real-A", "Bearer sk-real-B"]


def test_in_stream_error_payload_is_raised(monkeypatch):
    """An in-band SSE error is a failure, not a successful empty response."""
    from llmproxy.core.manager import plugin_manager as manager

    manager.discover_and_load_all()
    plugin = manager.get_plugin(PROVIDER)
    model_config = PluginModelConfig(id=MODEL, name="Default Model", upstream_model=MODEL)
    request = ChatCompletionRequest(
        model=MODEL,
        messages=[{"role": "user", "content": "ping"}],
        stream=True,
    )
    account = Account(
        id="acc-real",
        provider_id=PROVIDER,
        name="real",
        api_key="sk-real-A",
        base_url="http://upstream.test/v1",
    )

    lines = ['data: {"error":{"message":"temporary TOS lock"}}\n\n']
    transport = httpx.MockTransport(lambda req: httpx.Response(200, text="".join(lines)))

    class PatchedClient(httpx.AsyncClient):
        def __init__(self, *args: Any, **kwargs: Dict[str, Any]):
            kwargs.pop("proxy", None)
            kwargs["transport"] = transport
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", PatchedClient)

    async def consume():
        result = await plugin.chat_completion(request, model_config, {}, account=account)
        async for _chunk in result:
            pass

    with pytest.raises(RuntimeError, match="temporary TOS lock"):
        asyncio.run(consume())


@pytest.mark.anyio
async def test_in_stream_limit_error_retries_instead_of_ending_silently(monkeypatch):
    """An in-stream rate limit must not end the SSE stream with no result."""
    from templates.opencode_free import OpenCodeFreePlugin

    plugin = OpenCodeFreePlugin()
    attempts = 0

    def handler(request):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            sse = (
                'data: {"type":"FreeUsageLimitError","message":"rate limited"}\n\n'
                "data: [DONE]\n\n"
            )
        else:
            sse = (
                'data: {"id":"c1","choices":[{"index":0,"delta":{"content":"ok"}}]}\n\n'
                "data: [DONE]\n\n"
            )
        return httpx.Response(200, text=sse)

    transport = httpx.MockTransport(handler)
    original_client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: original_client(transport=transport, **kwargs),
    )

    request = ChatCompletionRequest(
        model="glm-5.3-flash-free",
        messages=[{"role": "user", "content": "ping"}],
        stream=True,
    )
    model_config = PluginModelConfig(
        id="glm-5.3-flash-free", name="GLM Free", upstream_model="glm-5.3-flash-free"
    )
    stream = await plugin.chat_completion(
        request,
        model_config,
        variables={"bypass_rate_limits": True, "max_retries": 1},
    )
    chunks = [chunk async for chunk in stream]

    assert attempts == 2
    assert any(
        "ok" in (chunk.choices[0].delta.get("content") or "") for chunk in chunks
    )
