from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import httpx
import pytest

from llmproxy.schemas import Account, ChatCompletionRequest, ChatMessage


def _load_agentrouter():
    path = Path(__file__).resolve().parent.parent / "templates" / "agentrouter.py"
    spec = importlib.util.spec_from_file_location("agentrouter_template_test", path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module.plugin


def _model_by_id(plugin, model_id: str):
    return next(m for m in plugin.metadata.models if m.id == model_id)


def _real_account(api_key: str = "sk-ar-real-key", **kwargs) -> Account:
    return Account(
        id="acc-ar-real",
        provider_id="agentrouter",
        name="AgentRouter Real",
        api_key=api_key,
        **kwargs,
    )


def test_agentrouter_metadata_matches_live_pricing_catalog():
    plugin = _load_agentrouter()
    meta = plugin.metadata
    assert meta.id == "agentrouter"
    assert meta.supports_usage_meter is False
    model_ids = [m.id for m in meta.models]
    assert model_ids == [
        "ar/deepseek-v4.1-flash",
        "ar/gpt-6.3-astra",
        "ar/gemini-4-carbon",
        "ar/gemini-4-neon",
        "ar/gemini-4-neon1",
    ]
    ds = _model_by_id(plugin, "ar/deepseek-v4.1-flash")
    assert ds.upstream_model == "deepseek-v4.1-flash"
    assert ds.supports_vision is True
    assert ds.reasoning_levels == ["none", "minimal", "low", "medium", "high", "xhigh", "max"]
    assert ds.parameters["protocol"] == "openai"

    gpt = _model_by_id(plugin, "ar/gpt-6.3-astra")
    assert gpt.parameters["protocol"] == "responses"
    assert gpt.supports_vision is True


def test_agentrouter_gemini_uses_antigravity_user_agent_and_mirror_root():
    plugin = _load_agentrouter()
    assert plugin._root_url("https://ps.air-outer.com/v1") == "https://ps.air-outer.com"

    vars_default = {"user_agent": "opencode/1.0.180"}
    gemini_headers = plugin._headers(
        "openai", "sk-key", vars_default, upstream_model="gemini-4-neon"
    )
    assert gemini_headers["User-Agent"] == "antigravity/1.0.0"

    ds_headers = plugin._headers(
        "openai", "sk-key", vars_default, upstream_model="deepseek-v4.1-flash"
    )
    assert ds_headers["User-Agent"] == "opencode/1.0.180"

    override_account = _real_account(extra_config={"user_agent": "custom-client/2.0"})
    override_headers = plugin._headers(
        "openai",
        "sk-key",
        vars_default,
        account=override_account,
        upstream_model="gemini-4-neon",
    )
    assert override_headers["User-Agent"] == "custom-client/2.0"


@pytest.mark.asyncio
async def test_agentrouter_chat_non_stream_normalizes_max_tokens_and_reports_usage(monkeypatch):
    plugin = _load_agentrouter()
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["ua"] = request.headers.get("user-agent")
        captured["body"] = json.loads(request.content.decode())
        return httpx.Response(
            200,
            json={
                "id": "msg_test_1",
                "model": "deepseek-v4.1-flash",
                "object": "chat.completion",
                "created": 1798230632,
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "ok",
                            "reasoning_content": "Short thought.",
                        },
                        "finish_reason": "max_tokens",
                    }
                ],
                "usage": {
                    "prompt_tokens": 120,
                    "completion_tokens": 15,
                    "total_tokens": 135,
                    "prompt_tokens_details": {"cached_tokens": 64},
                    "completion_tokens_details": {"reasoning_tokens": 10},
                },
            },
        )

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw),
    )

    req = ChatCompletionRequest(
        model="ar/deepseek-v4.1-flash",
        messages=[ChatMessage(role="user", content="Reply ok")],
        reasoning_effort="none",
        tools=[
            {
                "type": "function",
                "function": {"name": "ping", "parameters": {"type": "object", "properties": {}}},
            }
        ],
    )
    resp = await plugin.chat_completion(
        req,
        _model_by_id(plugin, "ar/deepseek-v4.1-flash"),
        {"base_url": "https://ps.air-outer.com/v1"},
        account=_real_account(),
    )

    assert captured["url"] == "https://ps.air-outer.com/v1/chat/completions"
    assert captured["ua"] == "opencode/1.0.180"
    assert captured["body"]["model"] == "deepseek-v4.1-flash"
    assert captured["body"]["reasoning_effort"] == "none"
    assert captured["body"]["tools"][0]["function"]["name"] == "ping"
    assert resp.choices[0].finish_reason == "length"
    assert resp.choices[0].message.reasoning_content == "Short thought."
    assert resp.usage.prompt_tokens == 120
    assert resp.usage.prompt_tokens_details["cached_tokens"] == 64
    assert resp.usage.completion_tokens_details["reasoning_tokens"] == 10


@pytest.mark.asyncio
async def test_agentrouter_chat_stream_requests_usage_and_normalizes_finish_reason(monkeypatch):
    plugin = _load_agentrouter()
    captured = {}

    sse = "\n\n".join(
        [
            'data: {"id":"c1","object":"chat.completion.chunk","created":1,"model":"deepseek-v4.1-flash","choices":[{"index":0,"delta":{"role":"assistant","reasoning_content":"think"}}]}',
            'data: {"id":"c1","object":"chat.completion.chunk","created":1,"model":"deepseek-v4.1-flash","choices":[{"index":0,"delta":{"content":"ok"}}]}',
            'data: {"id":"c1","object":"chat.completion.chunk","created":1,"model":"deepseek-v4.1-flash","choices":[{"index":0,"delta":{},"finish_reason":"max_tokens"}],"usage":{"prompt_tokens":100,"completion_tokens":8,"total_tokens":108,"prompt_tokens_details":{"cached_tokens":50},"completion_tokens_details":{"reasoning_tokens":5}}}',
            "data: [DONE]",
        ]
    ) + "\n\n"

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content.decode())
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=sse.encode(),
        )

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw),
    )

    req = ChatCompletionRequest(
        model="ar/deepseek-v4.1-flash",
        messages=[ChatMessage(role="user", content="hi")],
        stream=True,
    )
    stream = await plugin.chat_completion(
        req,
        _model_by_id(plugin, "ar/deepseek-v4.1-flash"),
        {"base_url": "https://agentrouter.org"},
        account=_real_account(),
    )
    chunks = [chunk async for chunk in stream]
    assert captured["body"]["stream_options"]["include_usage"] is True
    assert chunks[0].choices[0].delta["role"] == "assistant"
    assert any(c.choices[0].finish_reason == "length" for c in chunks if c.choices)
    usage_chunk = next(c for c in chunks if c.usage is not None)
    assert usage_chunk.usage.prompt_tokens_details["cached_tokens"] == 50
    assert usage_chunk.usage.completion_tokens_details["reasoning_tokens"] == 5


@pytest.mark.asyncio
async def test_agentrouter_real_account_errors_propagate_and_missing_key_raises(monkeypatch):
    plugin = _load_agentrouter()

    with pytest.raises(ValueError, match="no API key"):
        await plugin.chat_completion(
            ChatCompletionRequest(
                model="ar/deepseek-v4.1-flash",
                messages=[ChatMessage(role="user", content="hi")],
            ),
            _model_by_id(plugin, "ar/deepseek-v4.1-flash"),
            {},
            account=_real_account(api_key=""),
        )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            503,
            json={"error": {"message": "no channel", "type": "new_api_error"}},
        )

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw),
    )

    with pytest.raises(httpx.HTTPStatusError, match="503"):
        await plugin.chat_completion(
            ChatCompletionRequest(
                model="ar/deepseek-v4.1-flash",
                messages=[ChatMessage(role="user", content="hi")],
            ),
            _model_by_id(plugin, "ar/deepseek-v4.1-flash"),
            {},
            account=_real_account(),
        )
