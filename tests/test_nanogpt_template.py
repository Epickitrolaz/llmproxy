"""Regression tests for the NanoGPT template.

The public ``nano-gpt.com`` host serves every model, while the legacy
``api.nano-gpt.com`` alias returns ``model_not_supported`` for some of them
(for example ``uncensoredlabs/mistral-5-nano-abliterated``). Chat completions
must therefore use the canonical host, and upstream errors must propagate
instead of being replaced by a simulated response.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any, Dict

import httpx
import pytest

from llmproxy.schemas import (
    Account,
    ChatCompletionRequest,
    PluginModelConfig,
)
from templates.nanogpt import (
    DEFAULT_BASE_URL,
    NanoGPTPlugin,
    canonical_chat_base_url,
)

MODEL_ID = "mistral-5-nano-abliterated"
UPSTREAM_MODEL = "uncensoredlabs/mistral-5-nano-abliterated"


def _request(stream: bool = False) -> ChatCompletionRequest:
    return ChatCompletionRequest(
        model=MODEL_ID,
        messages=[{"role": "user", "content": "ping"}],
        stream=stream,
    )


def _model_config() -> PluginModelConfig:
    return PluginModelConfig(
        id=MODEL_ID,
        name="Mistral 5 Nano Abliterated",
        upstream_model=UPSTREAM_MODEL,
    )


def _chat_response() -> Dict[str, Any]:
    return {
        "id": "chatcmpl-ng-test",
        "created": 1798124000,
        "model": UPSTREAM_MODEL,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "Hello!"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
    }


def _patch_transport(monkeypatch, handler) -> None:
    transport = httpx.MockTransport(handler)
    original_client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: original_client(transport=transport, **kwargs),
    )


def test_canonical_chat_base_url_normalizes_legacy_api_host():
    assert canonical_chat_base_url("https://api.nano-gpt.com/api/v1") == (
        "https://nano-gpt.com/api/v1"
    )
    assert canonical_chat_base_url("https://API.NANO-GPT.COM/api/v1/") == (
        "https://nano-gpt.com/api/v1/"
    )
    assert canonical_chat_base_url("https://nano-gpt.com/api/v1") == (
        "https://nano-gpt.com/api/v1"
    )
    assert canonical_chat_base_url("https://gateway.example.test/v1") == (
        "https://gateway.example.test/v1"
    )
    assert canonical_chat_base_url("") == DEFAULT_BASE_URL


@pytest.mark.parametrize(
    "configured_base_url",
    [
        "https://api.nano-gpt.com/api/v1",
        "https://nano-gpt.com/api/v1",
    ],
)
def test_non_streaming_chat_uses_canonical_host(
    monkeypatch, configured_base_url
):
    plugin = NanoGPTPlugin()
    seen: Dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        seen["authorization"] = request.headers.get("Authorization")
        return httpx.Response(200, json=_chat_response())

    _patch_transport(monkeypatch, handler)
    account = Account(
        id="acc_nano_real",
        provider_id="nanogpt",
        name="NanoGPT",
        api_key="sk-nano-live-key",
    )

    response = asyncio.run(
        plugin.chat_completion(
            _request(),
            _model_config(),
            {"base_url": configured_base_url},
            account=account,
        )
    )

    assert seen["url"] == "https://nano-gpt.com/api/v1/chat/completions"
    assert seen["body"]["model"] == UPSTREAM_MODEL
    assert seen["authorization"] == "Bearer sk-nano-live-key"
    assert response.choices[0].message.content == "Hello!"
    assert "Simulated" not in (response.choices[0].message.content or "")


def test_account_base_url_alias_is_also_normalized(monkeypatch):
    plugin = NanoGPTPlugin()
    seen: Dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        return httpx.Response(200, json=_chat_response())

    _patch_transport(monkeypatch, handler)
    account = Account(
        id="acc_nano_real",
        provider_id="nanogpt",
        name="NanoGPT",
        api_key="sk-nano-live-key",
        base_url="https://api.nano-gpt.com/api/v1",
    )

    asyncio.run(
        plugin.chat_completion(
            _request(),
            _model_config(),
            {"base_url": "https://gateway.example.test/v1"},
            account=account,
        )
    )

    assert seen["url"] == "https://nano-gpt.com/api/v1/chat/completions"


def test_non_streaming_upstream_error_propagates_instead_of_simulating(monkeypatch):
    plugin = NanoGPTPlugin()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            json={
                "error": {
                    "message": f"Model {UPSTREAM_MODEL} is not supported on /v1/chat/completions.",
                    "type": "invalid_request_error",
                    "code": "model_not_supported",
                }
            },
        )

    _patch_transport(monkeypatch, handler)
    account = Account(
        id="acc_nano_real",
        provider_id="nanogpt",
        name="NanoGPT",
        api_key="sk-nano-live-key",
    )

    with pytest.raises(httpx.HTTPStatusError, match="NanoGPT upstream returned 400"):
        asyncio.run(
            plugin.chat_completion(
                _request(),
                _model_config(),
                {"base_url": "https://nano-gpt.com/api/v1"},
                account=account,
            )
        )


def test_streaming_upstream_error_propagates_instead_of_simulating(monkeypatch):
    plugin = NanoGPTPlugin()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            json={
                "error": {
                    "message": f"Model {UPSTREAM_MODEL} is not supported on /v1/chat/completions.",
                    "code": "model_not_supported",
                }
            },
        )

    _patch_transport(monkeypatch, handler)
    account = Account(
        id="acc_nano_real",
        provider_id="nanogpt",
        name="NanoGPT",
        api_key="sk-nano-live-key",
    )

    async def consume():
        stream = await plugin.chat_completion(
            _request(stream=True),
            _model_config(),
            {"base_url": "https://api.nano-gpt.com/api/v1"},
            account=account,
        )
        async for _chunk in stream:
            pass

    with pytest.raises(httpx.HTTPStatusError, match="NanoGPT upstream returned 400"):
        asyncio.run(consume())
