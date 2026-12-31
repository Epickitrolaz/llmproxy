from __future__ import annotations

import asyncio
import json
import time
import uuid
from typing import Any, AsyncIterator, List, Optional, Set, Tuple

import httpx
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse

from llmproxy.core.manager import (
    DEFAULT_REASONING_LEVEL,
    REASONING_EFFORT_SUFFIXES,
    RULE_REASONING_OVERRIDE_KEY,
    plugin_manager,
    split_reasoning_suffix,
)
from llmproxy.core.multimodal import (
    drop_empty_assistant_messages,
    estimate_content_tokens,
    is_image_part,
    messages_have_images,
    normalize_message_content,
)
from llmproxy.api.responses import (
    get_stored_response,
    responses_request_to_chat_request,
    chat_response_to_responses_object,
    store_response,
    stream_chat_chunks_to_responses_sse,
)
from llmproxy.schemas import (
    Account,
    ChatChoice,
    ChatChoiceDelta,
    ChatMessage,
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatCompletionResponse,
    CompletionUsage,
    ModelCard,
    ModelListResponse,
    RequestLogEntry,
    ResponsesRequest,
)

router = APIRouter(prefix="/v1")


def _estimate_tokens(content: Any) -> int:
    """Estimate tokens, counting image parts instead of their base64 payload."""
    if not content:
        return 0
    if isinstance(content, list):
        return max(1, estimate_content_tokens(content))
    if isinstance(content, str):
        return max(1, len(content) // 4)
    if isinstance(content, dict):
        return max(1, len(json.dumps(content)) // 4)
    return 1


def _calc_prompt_tokens(messages: list, tools: Optional[list] = None) -> int:
    total = 0
    for m in messages:
        if m.content:
            total += _estimate_tokens(m.content)
        if getattr(m, "tool_calls", None):
            total += _estimate_tokens(m.tool_calls)
    if tools:
        total += _estimate_tokens(tools)
    return max(1, total)


def _usage_cache_tokens(usage: Optional[CompletionUsage]) -> tuple[int, int]:
    """Return ``(cache_read, cache_created)`` counters from a usage object.

    Providers expose prompt-cache telemetry in two shapes: Anthropic-style
    ``cache_read_input_tokens`` / ``cache_creation_input_tokens`` fields and
    OpenAI-style ``prompt_tokens_details.cached_tokens``. Both are accepted so
    every plugin reaches the dashboard identically.
    """
    if usage is None:
        return 0, 0
    cache_read = getattr(usage, "cache_read_input_tokens", None)
    cache_created = getattr(usage, "cache_creation_input_tokens", None)
    details = getattr(usage, "prompt_tokens_details", None)
    if cache_read is None and isinstance(details, dict):
        cache_read = details.get("cached_tokens")
    try:
        return max(0, int(cache_read or 0)), max(0, int(cache_created or 0))
    except (TypeError, ValueError):
        return 0, 0


def _request_reasoning_effort(request: ChatCompletionRequest) -> Optional[str]:
    """Return the downstream reasoning level from the standard request fields."""
    if request.reasoning_effort:
        level = str(request.reasoning_effort).strip().lower()
        if level and level not in ("auto", "default"):
            return level
    extra = request.extra_body if isinstance(request.extra_body, dict) else {}
    raw = extra.get("reasoning_effort")
    if raw is None:
        reasoning = extra.get("reasoning")
        if isinstance(reasoning, dict):
            raw = reasoning.get("effort")
        elif isinstance(reasoning, str):
            raw = reasoning
    level = str(raw or "").strip().lower()
    if level and level not in ("auto", "default"):
        return level
    return None


def _safe_float(val: Any, default: float) -> float:
    try:
        if val is None or val == "":
            return default
        return float(val)
    except (ValueError, TypeError):
        return default


def _is_rate_limit_error(exc: Exception) -> bool:
    """Check if exception represents a rate limit / 429 quota error."""
    if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code == 429:
        return True
    msg = str(exc).lower()
    return "rate limit" in msg or "429" in msg or "quota" in msg or "too many requests" in msg


async def _invoke_plugin_completion(plugin, request, model_config, variables, account):
    import inspect
    sig = inspect.signature(plugin.chat_completion)
    if "account" in sig.parameters or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return await plugin.chat_completion(request, model_config, variables, account=account)
    return await plugin.chat_completion(request, model_config, variables)


async def _invoke_plugin_responses(plugin, request, model_config, variables, account):
    responses_fn = getattr(plugin, "responses", None)
    if responses_fn is None:
        return None
    return await responses_fn(request, model_config, variables, account=account)


def _usage_limit_error(provider_id: str) -> HTTPException:
    message = f"Usage limit reached for all accounts of provider '{provider_id}'."
    return HTTPException(
        status_code=429,
        detail={
            "error": {
                "message": message,
                "type": "rate_limit_error",
                "code": "usage_limit_reached",
            }
        },
    )


def _is_meaningful_stream_chunk(chunk: Any) -> bool:
    """Return True once a streamed chunk contains actual output rather than a role-only preamble."""
    if isinstance(chunk, str):
        return True
    if isinstance(chunk, ChatCompletionChunk):
        for choice in chunk.choices:
            delta = choice.delta or {}
            if (
                delta.get("content")
                or delta.get("reasoning_content")
                or delta.get("reasoning")
                or delta.get("tool_calls")
            ):
                return True
            if choice.finish_reason is not None:
                return True
        return False
    return True


async def _single_chunk_stream(chunk: ChatCompletionChunk) -> AsyncIterator[ChatCompletionChunk]:
    yield chunk


async def _prime_stream(result: Any) -> Tuple[Any, List[Any]]:
    """
    Consume a stream until the first meaningful chunk (or the end) so upstream
    failures can be retried on another account before any bytes reach the client.
    """
    if hasattr(result, "__aiter__"):
        iterator = result.__aiter__()
        buffered: List[Any] = []
        try:
            while True:
                try:
                    chunk = await iterator.__anext__()
                except StopAsyncIteration:
                    break
                buffered.append(chunk)
                if _is_meaningful_stream_chunk(chunk):
                    break
        except Exception:
            await _close_stream(iterator)
            raise
        return iterator, buffered

    if isinstance(result, ChatCompletionResponse):
        message = result.choices[0].message if result.choices else None
        chunk = ChatCompletionChunk(
            id=result.id,
            created=result.created,
            model=result.model,
            choices=[
                ChatChoiceDelta(
                    index=0,
                    delta={
                        "role": "assistant",
                        "content": message.content if message else "",
                    },
                    finish_reason="stop",
                )
            ],
            usage=result.usage,
        )
        return _single_chunk_stream(chunk).__aiter__(), [chunk]

    raise TypeError(f"Plugin returned an unsupported streaming result: {type(result)!r}")


async def _close_stream(iterator: Any) -> None:
    aclose = getattr(iterator, "aclose", None)
    if aclose is not None:
        try:
            await aclose()
        except Exception:
            pass


def _prepare_attempt_variables(
    variables: dict,
    account: Account,
    provider_id: str,
    excluded_proxies: Set[str],
) -> Tuple[dict, Optional[Any]]:
    proxy_url, attempt_proxy = plugin_manager.resolve_request_proxy(
        variables=variables,
        account=account,
        exclude_proxy_ids=excluded_proxies,
        provider_id=provider_id,
    )
    attempt_vars = dict(variables)
    if proxy_url:
        attempt_vars["proxy"] = proxy_url
    elif not bool(variables.get("proxy_enabled", False)):
        attempt_vars.pop("proxy", None)
    return attempt_vars, attempt_proxy


def _record_attempt_failure(
    account: Optional[Account],
    proxy: Optional[Any],
    exc: Exception,
    cooldown_sec: float,
) -> bool:
    is_rate_limit = _is_rate_limit_error(exc)
    if account and not account.id.startswith("default-"):
        plugin_manager.mark_account_result(
            account.id,
            success=False,
            is_rate_limit=is_rate_limit,
            cooldown_seconds=cooldown_sec,
        )
    if proxy:
        plugin_manager.mark_proxy_result(
            proxy.id,
            success=False,
            is_rate_limit=is_rate_limit,
            cooldown_seconds=cooldown_sec,
        )
    return is_rate_limit


def _extract_api_key(req: Request) -> Optional[str]:
    """Extract local API key from Authorization header or custom headers."""
    auth = req.headers.get("authorization", "")
    if auth.startswith("Bearer "):
        return auth[7:].strip()
    if auth.startswith("bearer "):
        return auth[7:].strip()
    x_key = req.headers.get("x-api-key") or req.headers.get("api-key")
    if x_key:
        return x_key.strip()
    return None


def _authenticate_local_api_key(http_request: Request) -> Optional[Any]:
    """Validate optional local API key and return the matched APIKey or None."""
    all_keys = plugin_manager.get_api_keys()
    permanent_active_keys = [k for k in all_keys if k.enabled and k.is_valid() and not k.is_temporary]
    token = _extract_api_key(http_request)

    if token:
        matched = next((k for k in all_keys if k.key == token), None)
        if not matched:
            if permanent_active_keys:
                raise HTTPException(
                    status_code=401,
                    detail={
                        "error": {
                            "message": "Invalid API key or key is disabled.",
                            "type": "invalid_request_error",
                            "code": "invalid_api_key",
                        }
                    },
                )
            return None
        if not matched.is_valid():
            raise HTTPException(
                status_code=401,
                detail={
                    "error": {
                        "message": "API key has expired or reached its maximum request limit.",
                        "type": "invalid_request_error",
                        "code": "api_key_expired",
                    }
                },
            )
        return matched
    if permanent_active_keys:
        raise HTTPException(
            status_code=401,
            detail={
                "error": {
                    "message": "Missing API key. Pass 'Authorization: Bearer <key>' or 'x-api-key'.",
                    "type": "invalid_request_error",
                    "code": "missing_api_key",
                }
            },
        )
    return None


def _sse_headers() -> dict[str, str]:
    return {
        "Cache-Control": "no-cache",
        "Connection": "keep-alive",
        "X-Accel-Buffering": "no",
    }


def _resolve_execution_target(
    request: ChatCompletionRequest,
    start_time: float,
    prompt_tokens: int,
    matched_api_key: Optional[Any],
) -> Tuple[ChatCompletionRequest, Any, Any, dict, str, List[Account]]:
    """Resolve model, apply rule reasoning overrides, validate config, and select account candidates."""
    log_model = request.model
    resolved = plugin_manager.resolve_model(
        request.model,
        require_vision=messages_have_images(request.messages),
        reasoning_effort=_request_reasoning_effort(request),
    )
    if resolved is None:
        latency_ms = round((time.time() - start_time) * 1000, 2)
        plugin_manager.add_log(
            RequestLogEntry(
                id=f"req-{uuid.uuid4().hex[:12]}",
                model=log_model,
                plugin_id=None,
                api_key_id=matched_api_key.id if matched_api_key else None,
                status="error",
                status_code=404,
                latency_ms=latency_ms,
                prompt_tokens=prompt_tokens,
                completion_tokens=0,
                error_message=f"Model '{request.model}' not found",
            )
        )
        raise HTTPException(
            status_code=404,
            detail={
                "error": {
                    "message": f"Model '{request.model}' not found",
                    "type": "invalid_request_error",
                    "code": "model_not_found",
                }
            },
        )

    model_config, plugin, variables = resolved
    variables = dict(variables)
    rule_reasoning = variables.pop(RULE_REASONING_OVERRIDE_KEY, None)
    if rule_reasoning:
        updates: dict[str, Any] = {
            "model": split_reasoning_suffix(request.model)[0],
        }
        if rule_reasoning == DEFAULT_REASONING_LEVEL:
            updates["reasoning_effort"] = None
            extra = request.extra_body if isinstance(request.extra_body, dict) else {}
            if extra:
                updates["extra_body"] = {
                    key: value
                    for key, value in extra.items()
                    if key not in ("reasoning_effort", "reasoning")
                }
        else:
            updates["reasoning_effort"] = rule_reasoning
        request = request.model_copy(update=updates)

    log_model = model_config.id

    var_errors = plugin.validate_variables(variables)
    if var_errors:
        latency_ms = round((time.time() - start_time) * 1000, 2)
        err_msg = "; ".join(var_errors)
        plugin_manager.add_log(
            RequestLogEntry(
                id=f"req-{uuid.uuid4().hex[:12]}",
                model=log_model,
                plugin_id=plugin.metadata.id,
                status="error",
                status_code=400,
                latency_ms=latency_ms,
                prompt_tokens=prompt_tokens,
                completion_tokens=0,
                error_message=err_msg,
            )
        )
        raise HTTPException(
            status_code=400,
            detail={
                "error": {
                    "message": f"Plugin configuration invalid: {err_msg}",
                    "type": "invalid_request_error",
                    "code": "invalid_plugin_config",
                }
            },
        )

    strategy = str(variables.get("load_balancing_strategy", "round_robin"))
    accounts = plugin_manager.get_accounts(plugin.metadata.id)
    default_account = Account(
        id=f"default-{plugin.metadata.id}",
        provider_id=plugin.metadata.id,
        name="Default Account",
        api_key=str(variables.get("api_key", "")),
        base_url=variables.get("base_url"),
    )

    if accounts:
        candidates = plugin_manager.get_account_candidates(
            plugin.metadata.id, strategy=strategy
        )
        if not candidates:
            cooling_down = [
                a for a in accounts
                if a.rate_limited_until and a.rate_limited_until > time.time()
            ]
            if cooling_down:
                min_wait = max(1, int(min(a.rate_limited_until - time.time() for a in cooling_down)))
                latency_ms = round((time.time() - start_time) * 1000, 2)
                plugin_manager.add_log(
                    RequestLogEntry(
                        id=f"req-{uuid.uuid4().hex[:12]}",
                        model=log_model,
                        plugin_id=plugin.metadata.id,
                        api_key_id=matched_api_key.id if matched_api_key else None,
                        status="error",
                        status_code=429,
                        latency_ms=latency_ms,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=0,
                        error_message=f"All accounts for provider '{plugin.metadata.id}' are in cooldown.",
                    )
                )
                raise HTTPException(
                    status_code=429,
                    detail={
                        "error": {
                            "message": f"All accounts for provider '{plugin.metadata.id}' are in cooldown. Retry in {min_wait}s.",
                            "type": "rate_limit_error",
                            "code": "accounts_rate_limited",
                        }
                    },
                    headers={"Retry-After": str(min_wait)},
                )

            latency_ms = round((time.time() - start_time) * 1000, 2)
            plugin_manager.add_log(
                RequestLogEntry(
                    id=f"req-{uuid.uuid4().hex[:12]}",
                    model=log_model,
                    plugin_id=plugin.metadata.id,
                    api_key_id=matched_api_key.id if matched_api_key else None,
                    status="error",
                    status_code=503,
                    latency_ms=latency_ms,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=0,
                    error_message=f"No active accounts available for provider '{plugin.metadata.id}'",
                )
            )
            raise HTTPException(
                status_code=503,
                detail={
                    "error": {
                        "message": f"No active accounts available for provider '{plugin.metadata.id}'",
                        "type": "service_unavailable_error",
                        "code": "no_active_accounts",
                    }
                },
            )
    else:
        candidates = [default_account]

    return request, model_config, plugin, variables, log_model, candidates


async def _open_primed_stream(
    plugin: Any,
    request: ChatCompletionRequest,
    model_config: Any,
    variables: dict,
    candidates: List[Account],
    cooldown_sec: float,
    switch_wait: float,
    start_time: float,
    log_model: str,
    prompt_tokens: int,
    matched_api_key: Optional[Any],
) -> Tuple[Any, List[Any], Account, Optional[Any]]:
    """Prime candidate streams until one emits output, failing over across accounts."""
    excluded_proxies: Set[str] = set()
    last_exception: Optional[Exception] = None
    last_rate_limit = False

    for idx, candidate in enumerate(candidates):
        attempt_vars, attempt_proxy = _prepare_attempt_variables(
            variables, candidate, plugin.metadata.id, excluded_proxies
        )
        iterator = None
        try:
            result = await _invoke_plugin_completion(
                plugin, request, model_config, attempt_vars, candidate
            )
            iterator, buffered = await _prime_stream(result)
            return iterator, buffered, candidate, attempt_proxy
        except Exception as e:
            last_exception = e
            last_rate_limit = _record_attempt_failure(
                candidate, attempt_proxy, e, cooldown_sec
            )
            if attempt_proxy:
                excluded_proxies.add(attempt_proxy.id)
            if iterator is not None:
                await _close_stream(iterator)
            if switch_wait > 0 and not last_rate_limit and idx < len(candidates) - 1:
                await asyncio.sleep(switch_wait)

    latency_ms = round((time.time() - start_time) * 1000, 2)
    status_code = 429 if last_rate_limit else 500
    plugin_manager.add_log(
        RequestLogEntry(
            id=f"req-{uuid.uuid4().hex[:12]}",
            model=log_model,
            plugin_id=plugin.metadata.id,
            api_key_id=matched_api_key.id if matched_api_key else None,
            status="error",
            status_code=status_code,
            latency_ms=latency_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=0,
            error_message=str(last_exception),
        )
    )
    if last_rate_limit:
        raise _usage_limit_error(plugin.metadata.id)
    raise HTTPException(
        status_code=500,
        detail={
            "error": {
                "message": f"Plugin execution error: {last_exception}",
                "type": "server_error",
                "code": "plugin_execution_failed",
            }
        },
    )


def _record_success(
    *,
    log_id: str,
    log_model: str,
    plugin: Optional[Any],
    matched_api_key: Optional[Any],
    account: Optional[Account],
    proxy: Optional[Any],
    latency_ms: float,
    prompt_tokens: int,
    completion_tokens: int,
    cache_read_tokens: int,
    cache_creation_tokens: int,
) -> None:
    plugin_id = plugin.metadata.id if plugin is not None else None
    if account and not account.id.startswith("default-"):
        plugin_manager.mark_account_result(account.id, success=True)
        if (
            plugin is not None
            and getattr(plugin.metadata, "supports_usage_meter", False)
            and isinstance(account.extra_config, dict)
            and account.extra_config.get("usage_limits")
        ):
            plugin_manager.record_stored_provider_usage(plugin.metadata.id)
    if proxy:
        plugin_manager.mark_proxy_result(proxy.id, success=True)
    if matched_api_key:
        plugin_manager.record_api_key_usage(
            matched_api_key.id,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )
    plugin_manager.add_log(
        RequestLogEntry(
            id=log_id,
            model=log_model,
            plugin_id=plugin_id,
            api_key_id=matched_api_key.id if matched_api_key else None,
            status="success",
            status_code=200,
            latency_ms=latency_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cache_read_input_tokens=cache_read_tokens,
            cache_creation_input_tokens=cache_creation_tokens,
        )
    )


def _record_stream_error(
    *,
    log_id: str,
    log_model: str,
    plugin_id: Optional[str],
    matched_api_key: Optional[Any],
    account: Optional[Account],
    proxy: Optional[Any],
    cooldown_sec: float,
    latency_ms: float,
    prompt_tokens: int,
    completion_tokens: int,
    cache_read_tokens: int,
    cache_creation_tokens: int,
    exc: Exception,
) -> None:
    is_rate_limit = _is_rate_limit_error(exc)
    if account and not account.id.startswith("default-"):
        plugin_manager.mark_account_result(
            account.id,
            success=False,
            is_rate_limit=is_rate_limit,
            cooldown_seconds=cooldown_sec,
        )
    if proxy:
        plugin_manager.mark_proxy_result(
            proxy.id,
            success=False,
            is_rate_limit=is_rate_limit,
            cooldown_seconds=cooldown_sec,
        )
    plugin_manager.add_log(
        RequestLogEntry(
            id=log_id,
            model=log_model,
            plugin_id=plugin_id,
            api_key_id=matched_api_key.id if matched_api_key else None,
            status="error",
            status_code=429 if is_rate_limit else 500,
            latency_ms=latency_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cache_read_input_tokens=cache_read_tokens,
            cache_creation_input_tokens=cache_creation_tokens,
            error_message=str(exc),
        )
    )


async def _execute_non_streaming(
    plugin: Any,
    request: ChatCompletionRequest,
    model_config: Any,
    variables: dict,
    candidates: List[Account],
    cooldown_sec: float,
    switch_wait: float,
    start_time: float,
    log_model: str,
    prompt_tokens: int,
    matched_api_key: Optional[Any],
) -> Tuple[Any, int]:
    """Execute a non-streaming completion across account candidates and record telemetry."""
    last_exception: Optional[Exception] = None
    last_rate_limit = False
    excluded_proxies: Set[str] = set()

    for idx, candidate in enumerate(candidates):
        attempt_vars, attempt_proxy = _prepare_attempt_variables(
            variables, candidate, plugin.metadata.id, excluded_proxies
        )
        try:
            response = await _invoke_plugin_completion(
                plugin, request, model_config, attempt_vars, candidate
            )
            latency_ms = round((time.time() - start_time) * 1000, 2)

            completion_tokens = 0
            if isinstance(response, ChatCompletionResponse):
                if response.usage is not None:
                    if response.usage.prompt_tokens:
                        prompt_tokens = response.usage.prompt_tokens
                    completion_tokens = response.usage.completion_tokens
                if not completion_tokens and response.choices:
                    msg = response.choices[0].message
                    if msg.content:
                        completion_tokens += _estimate_tokens(msg.content)
                    if getattr(msg, "tool_calls", None):
                        completion_tokens += _estimate_tokens(msg.tool_calls)
                    if response.usage is None:
                        response.usage = CompletionUsage(
                            prompt_tokens=prompt_tokens,
                            completion_tokens=completion_tokens,
                            total_tokens=prompt_tokens + completion_tokens,
                        )
                    else:
                        response.usage.completion_tokens = completion_tokens
                        response.usage.total_tokens = prompt_tokens + completion_tokens

            cache_read_tokens, cache_creation_tokens = _usage_cache_tokens(
                response.usage if isinstance(response, ChatCompletionResponse) else None
            )

            _record_success(
                log_id=getattr(response, "id", f"req-{uuid.uuid4().hex[:12]}"),
                log_model=log_model,
                plugin=plugin,
                matched_api_key=matched_api_key,
                account=candidate,
                proxy=attempt_proxy,
                latency_ms=latency_ms,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cache_read_tokens=cache_read_tokens,
                cache_creation_tokens=cache_creation_tokens,
            )
            return response, prompt_tokens
        except Exception as e:
            last_exception = e
            last_rate_limit = _record_attempt_failure(
                candidate, attempt_proxy, e, cooldown_sec
            )
            if attempt_proxy:
                excluded_proxies.add(attempt_proxy.id)
            if switch_wait > 0 and not last_rate_limit and idx < len(candidates) - 1:
                await asyncio.sleep(switch_wait)

    latency_ms = round((time.time() - start_time) * 1000, 2)
    status_code = 429 if last_rate_limit else 500
    plugin_manager.add_log(
        RequestLogEntry(
            id=f"req-{uuid.uuid4().hex[:12]}",
            model=log_model,
            plugin_id=plugin.metadata.id,
            api_key_id=matched_api_key.id if matched_api_key else None,
            status="error",
            status_code=status_code,
            latency_ms=latency_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=0,
            error_message=str(last_exception),
        )
    )
    if last_rate_limit:
        raise _usage_limit_error(plugin.metadata.id)
    raise HTTPException(
        status_code=status_code,
        detail={
            "error": {
                "message": f"Plugin execution error: {last_exception}",
                "type": "server_error",
                "code": "plugin_execution_failed",
            }
        },
    )


@router.post("/chat/completions")
async def chat_completions(request: ChatCompletionRequest, http_request: Request):
    start_time = time.time()
    for message in request.messages:
        normalize_message_content(message)
    request.messages, _ = drop_empty_assistant_messages(request.messages)
    prompt_tokens = _calc_prompt_tokens(request.messages, tools=request.tools)
    log_model = request.model

    # 0. Local API Key Authentication & Verification
    matched_api_key = _authenticate_local_api_key(http_request)

    # 1. Check for example test-model (not exposed in /models or provider settings)
    if request.model == "test-model":
        now_str = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
        latency_ms = max(0.5, round((time.time() - start_time) * 1000, 2))
        completion_tokens = 22
        total_tokens = prompt_tokens + completion_tokens

        reply_content = (
            f"Simulated response from LLMProxy (test-model).\n\n---\n"
            f"**Execution Details:**\n"
            f"• **Time taken:** {latency_ms:.2f} ms\n"
            f"• **Timestamp:** {now_str}\n"
            f"• **Model:** test-model\n"
            f"• **Tokens:** {prompt_tokens} prompt, {completion_tokens} completion ({total_tokens} total)\n"
            f"• **Account status:** No account configured (Simulation Mode)"
        )

        if matched_api_key:
            plugin_manager.record_api_key_usage(
                matched_api_key.id,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
            )

        plugin_manager.add_log(
            RequestLogEntry(
                id=f"chatcmpl-{uuid.uuid4().hex[:12]}",
                model=log_model,
                plugin_id=None,
                api_key_id=matched_api_key.id if matched_api_key else None,
                status="success",
                status_code=200,
                latency_ms=latency_ms,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
            )
        )

        if request.stream:
            async def test_model_sse_stream() -> AsyncIterator[str]:
                chunk_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
                created = int(time.time())

                init_chunk = ChatCompletionChunk(
                    id=chunk_id,
                    created=created,
                    model="test-model",
                    choices=[ChatChoiceDelta(index=0, delta={"role": "assistant", "content": ""})],
                )
                yield f"data: {init_chunk.model_dump_json()}\n\n"

                base_words = ["Simulated ", "response ", "from ", "LLMProxy ", "(test-model).\n\n"]
                for w in base_words:
                    c = ChatCompletionChunk(
                        id=chunk_id,
                        created=created,
                        model="test-model",
                        choices=[ChatChoiceDelta(index=0, delta={"content": w})],
                    )
                    yield f"data: {c.model_dump_json()}\n\n"

                details_text = (
                    f"---\n"
                    f"**Execution Details:**\n"
                    f"• **Time taken:** {latency_ms:.2f} ms\n"
                    f"• **Timestamp:** {now_str}\n"
                    f"• **Model:** test-model\n"
                    f"• **Tokens:** {prompt_tokens} prompt, {completion_tokens} completion ({total_tokens} total)\n"
                    f"• **Account status:** No account configured (Simulation Mode)"
                )
                details_chunk = ChatCompletionChunk(
                    id=chunk_id,
                    created=created,
                    model="test-model",
                    choices=[ChatChoiceDelta(index=0, delta={"content": details_text})],
                )
                yield f"data: {details_chunk.model_dump_json()}\n\n"

                final_chunk = ChatCompletionChunk(
                    id=chunk_id,
                    created=created,
                    model="test-model",
                    choices=[ChatChoiceDelta(index=0, delta={}, finish_reason="stop")],
                )
                yield f"data: {final_chunk.model_dump_json()}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(
                test_model_sse_stream(),
                media_type="text/event-stream",
                headers=_sse_headers(),
            )

        return ChatCompletionResponse(
            id=f"chatcmpl-{uuid.uuid4().hex[:12]}",
            created=int(time.time()),
            model="test-model",
            choices=[
                ChatChoice(
                    index=0,
                    message=ChatMessage(role="assistant", content=reply_content),
                    finish_reason="stop",
                )
            ],
            usage=CompletionUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
            ),
        )

    # 2. Resolve model, variables, and account candidates
    request, model_config, plugin, variables, log_model, candidates = _resolve_execution_target(
        request, start_time, prompt_tokens, matched_api_key
    )
    cooldown_sec = _safe_float(variables.get("account_switch_cooldown"), 10.0)
    switch_wait = _safe_float(variables.get("account_switch_wait"), 0.0)

    # 3. Handle Streaming vs Non-Streaming
    if request.stream:
        include_usage = bool((request.stream_options or {}).get("include_usage"))
        iterator, buffered, current_account, current_proxy = await _open_primed_stream(
            plugin,
            request,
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
        log_id = f"chatcmpl-stream-{uuid.uuid4().hex[:12]}"

        async def sse_event_stream() -> AsyncIterator[str]:
            nonlocal log_id, prompt_tokens
            completion_tokens = 0
            cache_read_tokens = 0
            cache_creation_tokens = 0
            last_usage: Optional[CompletionUsage] = None

            def handle_chunk(chunk: Any) -> Optional[str]:
                nonlocal log_id, prompt_tokens, completion_tokens, last_usage
                nonlocal cache_read_tokens, cache_creation_tokens
                if isinstance(chunk, ChatCompletionChunk):
                    if chunk.id:
                        log_id = chunk.id
                    if chunk.usage is not None:
                        last_usage = chunk.usage
                        if chunk.usage.prompt_tokens:
                            prompt_tokens = chunk.usage.prompt_tokens
                        if chunk.usage.completion_tokens:
                            completion_tokens = chunk.usage.completion_tokens
                        chunk_cache_read, chunk_cache_created = _usage_cache_tokens(
                            chunk.usage
                        )
                        cache_read_tokens = max(cache_read_tokens, chunk_cache_read)
                        cache_creation_tokens = max(
                            cache_creation_tokens, chunk_cache_created
                        )
                    else:
                        for choice in chunk.choices:
                            if choice.delta.get("content"):
                                completion_tokens += _estimate_tokens(choice.delta["content"])
                            if choice.delta.get("tool_calls"):
                                completion_tokens += _estimate_tokens(choice.delta["tool_calls"])
                    if chunk.usage is not None:
                        chunk = chunk.model_copy(update={"usage": None})
                    return f"data: {chunk.model_dump_json()}\n\n"
                if isinstance(chunk, str):
                    return f"data: {chunk}\n\n"
                return None

            try:
                for chunk in buffered:
                    event = handle_chunk(chunk)
                    if event:
                        yield event

                async for chunk in iterator:
                    event = handle_chunk(chunk)
                    if event:
                        yield event

                if include_usage:
                    usage_payload = last_usage or CompletionUsage(
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        total_tokens=prompt_tokens + completion_tokens,
                    )
                    usage_chunk = ChatCompletionChunk(
                        id=log_id,
                        model=request.model,
                        choices=[],
                        usage=usage_payload,
                    )
                    yield f"data: {usage_chunk.model_dump_json()}\n\n"

                yield "data: [DONE]\n\n"

                latency_ms = round((time.time() - start_time) * 1000, 2)
                _record_success(
                    log_id=log_id,
                    log_model=log_model,
                    plugin=plugin,
                    matched_api_key=matched_api_key,
                    account=current_account,
                    proxy=current_proxy,
                    latency_ms=latency_ms,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    cache_read_tokens=cache_read_tokens,
                    cache_creation_tokens=cache_creation_tokens,
                )
            except Exception as e:
                latency_ms = round((time.time() - start_time) * 1000, 2)
                _record_stream_error(
                    log_id=log_id,
                    log_model=log_model,
                    plugin_id=plugin.metadata.id,
                    matched_api_key=matched_api_key,
                    account=current_account,
                    proxy=current_proxy,
                    cooldown_sec=cooldown_sec,
                    latency_ms=latency_ms,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    cache_read_tokens=cache_read_tokens,
                    cache_creation_tokens=cache_creation_tokens,
                    exc=e,
                )
                err_payload = json.dumps({"error": {"message": str(e), "type": "server_error"}})
                yield f"data: {err_payload}\n\n"
                yield "data: [DONE]\n\n"
            finally:
                await _close_stream(iterator)

        return StreamingResponse(
            sse_event_stream(),
            media_type="text/event-stream",
            headers=_sse_headers(),
        )

    response, _ = await _execute_non_streaming(
        plugin,
        request,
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
    return response


def _sync_responses_rule_reasoning(
    request: ResponsesRequest,
    chat_req: ChatCompletionRequest,
) -> ResponsesRequest:
    """Propagate load-balancing rule reasoning overrides onto a ResponsesRequest."""
    updates: dict[str, Any] = {}
    if chat_req.model != request.model:
        updates["model"] = chat_req.model
    if chat_req.reasoning_effort is None and request.reasoning_effort is not None:
        updates["reasoning_effort"] = None
        updates["reasoning"] = None
    elif chat_req.reasoning_effort and chat_req.reasoning_effort != request.reasoning_effort:
        updates["reasoning_effort"] = chat_req.reasoning_effort
        if isinstance(request.reasoning, dict):
            updates["reasoning"] = {**request.reasoning, "effort": chat_req.reasoning_effort}
        else:
            updates["reasoning"] = {"effort": chat_req.reasoning_effort}
    return request.model_copy(update=updates) if updates else request


def _extract_native_responses_usage(
    resp_obj: dict,
    fallback_prompt_tokens: int,
) -> Tuple[int, int, int]:
    """Return ``(input_tokens, output_tokens, cached_tokens)`` from a Responses object."""
    usage = resp_obj.get("usage")
    if not isinstance(usage, dict):
        return fallback_prompt_tokens, 0, 0
    in_tok = int(usage.get("input_tokens") or fallback_prompt_tokens or 0)
    out_tok = int(usage.get("output_tokens") or 0)
    details = usage.get("input_tokens_details")
    cached_tok = int(details.get("cached_tokens") or 0) if isinstance(details, dict) else 0
    return in_tok, out_tok, max(0, cached_tok)


async def _try_native_responses(
    *,
    request: ResponsesRequest,
    chat_req: ChatCompletionRequest,
    model_config: Any,
    plugin: Any,
    variables: dict,
    candidates: List[Account],
    cooldown_sec: float,
    switch_wait: float,
    start_time: float,
    log_model: str,
    prompt_tokens: int,
    matched_api_key: Optional[Any],
) -> Optional[Any]:
    """Try the plugin's native ``responses`` hook across account candidates.

    Returns ``None`` when the plugin declines native handling (e.g., simulation
    mode or default ``BasePlugin.responses``), signalling fallback to
    ``chat_completion`` translation.
    """
    effective_req = _sync_responses_rule_reasoning(request, chat_req)
    excluded_proxies: Set[str] = set()
    last_exception: Optional[Exception] = None
    last_rate_limit = False

    for idx, candidate in enumerate(candidates):
        attempt_vars, attempt_proxy = _prepare_attempt_variables(
            variables, candidate, plugin.metadata.id, excluded_proxies
        )
        iterator = None
        try:
            result = await _invoke_plugin_responses(
                plugin, effective_req, model_config, attempt_vars, candidate
            )
            if result is None:
                return None

            if effective_req.stream:
                iterator, buffered = await _prime_stream(result)

                async def native_sse_stream() -> AsyncIterator[str]:
                    log_id = f"resp_{uuid.uuid4().hex[:16]}"
                    in_tok = prompt_tokens
                    out_tok = 0
                    cached_tok = 0
                    final_resp_obj: Optional[dict] = None
                    recorded = False

                    def finalize_success() -> None:
                        nonlocal recorded
                        if recorded:
                            return
                        recorded = True
                        latency_ms = round((time.time() - start_time) * 1000, 2)
                        _record_success(
                            log_id=log_id,
                            log_model=log_model,
                            plugin=plugin,
                            matched_api_key=matched_api_key,
                            account=candidate,
                            proxy=attempt_proxy,
                            latency_ms=latency_ms,
                            prompt_tokens=in_tok,
                            completion_tokens=out_tok,
                            cache_read_tokens=cached_tok,
                            cache_creation_tokens=0,
                        )
                        if final_resp_obj is not None:
                            store_response(final_resp_obj, chat_req.messages, store=request.store)

                    def handle_ev(ev: Any) -> Optional[str]:
                        nonlocal log_id, in_tok, out_tok, cached_tok, final_resp_obj
                        if isinstance(ev, str):
                            return ev if ev.endswith("\n\n") else f"{ev}\n\n"
                        if not isinstance(ev, dict):
                            return None
                        ev_type = str(ev.get("type") or "message")
                        resp_obj = ev.get("response")
                        if isinstance(resp_obj, dict):
                            if resp_obj.get("id"):
                                log_id = str(resp_obj["id"])
                            if ev_type in ("response.completed", "response.incomplete"):
                                final_resp_obj = dict(resp_obj)
                                final_resp_obj["model"] = request.model
                                in_tok, out_tok, cached_tok = _extract_native_responses_usage(
                                    final_resp_obj, in_tok
                                )
                                # Record before yielding terminal event in case client closes on receipt.
                                finalize_success()
                        return f"event: {ev_type}\ndata: {json.dumps(ev)}\n\n"

                    try:
                        for ev in buffered:
                            out = handle_ev(ev)
                            if out:
                                yield out
                        async for ev in iterator:
                            out = handle_ev(ev)
                            if out:
                                yield out
                        finalize_success()
                    except Exception as exc:
                        recorded = True
                        latency_ms = round((time.time() - start_time) * 1000, 2)
                        _record_stream_error(
                            log_id=log_id,
                            log_model=log_model,
                            plugin_id=plugin.metadata.id,
                            matched_api_key=matched_api_key,
                            account=candidate,
                            proxy=attempt_proxy,
                            cooldown_sec=cooldown_sec,
                            latency_ms=latency_ms,
                            prompt_tokens=in_tok,
                            completion_tokens=out_tok,
                            cache_read_tokens=cached_tok,
                            cache_creation_tokens=0,
                            exc=exc,
                        )
                        failed_ev = {
                            "type": "response.failed",
                            "response": {
                                "id": log_id,
                                "object": "response",
                                "status": "failed",
                                "model": request.model,
                                "error": {"code": "server_error", "message": str(exc)},
                            },
                        }
                        yield f"event: response.failed\ndata: {json.dumps(failed_ev)}\n\n"
                    finally:
                        await _close_stream(iterator)

                return StreamingResponse(
                    native_sse_stream(),
                    media_type="text/event-stream",
                    headers=_sse_headers(),
                )

            if not isinstance(result, dict):
                raise TypeError(f"Plugin returned unsupported responses payload: {type(result)!r}")

            resp_obj = dict(result)
            resp_obj["model"] = request.model
            in_tok, out_tok, cached_tok = _extract_native_responses_usage(resp_obj, prompt_tokens)
            latency_ms = round((time.time() - start_time) * 1000, 2)
            _record_success(
                log_id=str(resp_obj.get("id") or f"resp_{uuid.uuid4().hex[:16]}"),
                log_model=log_model,
                plugin=plugin,
                matched_api_key=matched_api_key,
                account=candidate,
                proxy=attempt_proxy,
                latency_ms=latency_ms,
                prompt_tokens=in_tok,
                completion_tokens=out_tok,
                cache_read_tokens=cached_tok,
                cache_creation_tokens=0,
            )
            store_response(resp_obj, chat_req.messages, store=request.store)
            return resp_obj
        except Exception as e:
            last_exception = e
            last_rate_limit = _record_attempt_failure(
                candidate, attempt_proxy, e, cooldown_sec
            )
            if attempt_proxy:
                excluded_proxies.add(attempt_proxy.id)
            if iterator is not None:
                await _close_stream(iterator)
            if switch_wait > 0 and not last_rate_limit and idx < len(candidates) - 1:
                await asyncio.sleep(switch_wait)

    latency_ms = round((time.time() - start_time) * 1000, 2)
    status_code = 429 if last_rate_limit else 500
    plugin_manager.add_log(
        RequestLogEntry(
            id=f"req-{uuid.uuid4().hex[:12]}",
            model=log_model,
            plugin_id=plugin.metadata.id,
            api_key_id=matched_api_key.id if matched_api_key else None,
            status="error",
            status_code=status_code,
            latency_ms=latency_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=0,
            error_message=str(last_exception),
        )
    )
    if last_rate_limit:
        raise _usage_limit_error(plugin.metadata.id)
    raise HTTPException(
        status_code=status_code,
        detail={
            "error": {
                "message": f"Plugin execution error: {last_exception}",
                "type": "server_error",
                "code": "plugin_execution_failed",
            }
        },
    )


def _resolve_upstream_model_alias(model_id: str) -> str:
    """Map an unprefixed ``upstream_model`` ID to its active plugin model ID.

    Clients like Muse Code 1.5.1 send native Meta model IDs (e.g.
    ``muse-ember-1.1``) rather than LLMProxy's prefixed ID
    (``ocg/muse-ember-1.1``). Exact matches on enabled rules or active models
    always win; otherwise we fall back to an active model whose
    ``upstream_model`` matches, preferring ``opencode_go``.
    """
    if not model_id:
        return model_id
    base_id, level = split_reasoning_suffix(model_id)
    for rule in plugin_manager.get_load_balancing_rules():
        if rule.enabled and rule.model_id in (model_id, base_id):
            return model_id

    active_models = plugin_manager.get_all_active_models()
    for model_config, _plugin in active_models:
        if model_config.id in (model_id, base_id):
            return model_id

    preferred: Optional[str] = None
    fallback: Optional[str] = None
    for model_config, plugin in active_models:
        upstream = (getattr(model_config, "upstream_model", None) or "").strip()
        if not upstream or upstream != base_id:
            continue
        if plugin.metadata.id == "opencode_go":
            preferred = model_config.id
            break
        if fallback is None:
            fallback = model_config.id

    matched = preferred or fallback
    if not matched:
        return model_id
    return f"{matched}:{level}" if level else matched


@router.post("/responses")
async def create_response(request: ResponsesRequest, http_request: Request):
    """OpenAI Responses API compatible endpoint backed by all configured provider plugins."""
    start_time = time.time()
    matched_api_key = _authenticate_local_api_key(http_request)

    chat_req = responses_request_to_chat_request(request)
    for message in chat_req.messages:
        normalize_message_content(message)
    chat_req.messages, _ = drop_empty_assistant_messages(chat_req.messages)
    prompt_tokens = _calc_prompt_tokens(chat_req.messages, tools=chat_req.tools)

    # Built-in simulation model support
    if request.model == "test-model":
        now_str = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
        latency_ms = max(0.5, round((time.time() - start_time) * 1000, 2))
        completion_tokens = 22
        total_tokens = prompt_tokens + completion_tokens
        reply_content = (
            f"Simulated response from LLMProxy (test-model).\n\n---\n"
            f"**Execution Details:**\n"
            f"• **Time taken:** {latency_ms:.2f} ms\n"
            f"• **Timestamp:** {now_str}\n"
            f"• **Model:** test-model\n"
            f"• **Tokens:** {prompt_tokens} prompt, {completion_tokens} completion ({total_tokens} total)\n"
            f"• **Account status:** No account configured (Simulation Mode)"
        )

        if request.stream:
            async def test_chunks() -> AsyncIterator[ChatCompletionChunk]:
                cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
                created = int(time.time())
                yield ChatCompletionChunk(
                    id=cid,
                    created=created,
                    model="test-model",
                    choices=[ChatChoiceDelta(index=0, delta={"role": "assistant", "content": ""})],
                )
                for piece in [
                    "Simulated ",
                    "response ",
                    "from ",
                    "LLMProxy ",
                    "(test-model).\n\n",
                    f"---\n**Execution Details:**\n• **Time taken:** {latency_ms:.2f} ms\n"
                    f"• **Timestamp:** {now_str}\n• **Model:** test-model\n"
                    f"• **Tokens:** {prompt_tokens} prompt, {completion_tokens} completion ({total_tokens} total)\n"
                    f"• **Account status:** No account configured (Simulation Mode)",
                ]:
                    yield ChatCompletionChunk(
                        id=cid,
                        created=created,
                        model="test-model",
                        choices=[ChatChoiceDelta(index=0, delta={"content": piece})],
                    )
                yield ChatCompletionChunk(
                    id=cid,
                    created=created,
                    model="test-model",
                    choices=[ChatChoiceDelta(index=0, delta={}, finish_reason="stop")],
                    usage=CompletionUsage(
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        total_tokens=total_tokens,
                    ),
                )

            def on_test_success(resp_id, p_tok, c_tok, cr_tok, cc_tok, final_resp):
                _record_success(
                    log_id=resp_id,
                    log_model="test-model",
                    plugin=None,
                    matched_api_key=matched_api_key,
                    account=None,
                    proxy=None,
                    latency_ms=latency_ms,
                    prompt_tokens=p_tok,
                    completion_tokens=c_tok,
                    cache_read_tokens=cr_tok,
                    cache_creation_tokens=cc_tok,
                )
                store_response(final_resp, chat_req.messages, store=request.store)

            return StreamingResponse(
                stream_chat_chunks_to_responses_sse(
                    req=request,
                    iterator=test_chunks().__aiter__(),
                    buffered=[],
                    initial_prompt_tokens=prompt_tokens,
                    estimate_tokens_fn=_estimate_tokens,
                    usage_cache_tokens_fn=_usage_cache_tokens,
                    close_stream_fn=_close_stream,
                    on_success=on_test_success,
                    on_error=lambda *args: None,
                ),
                media_type="text/event-stream",
                headers=_sse_headers(),
            )

        chat_resp = ChatCompletionResponse(
            id=f"resp_{uuid.uuid4().hex[:16]}",
            created=int(time.time()),
            model="test-model",
            choices=[
                ChatChoice(
                    index=0,
                    message=ChatMessage(role="assistant", content=reply_content),
                    finish_reason="stop",
                )
            ],
            usage=CompletionUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
            ),
        )
        resp_obj = chat_response_to_responses_object(
            chat_resp, request, response_id=chat_resp.id, prompt_tokens=prompt_tokens
        )
        _record_success(
            log_id=resp_obj["id"],
            log_model="test-model",
            plugin=None,
            matched_api_key=matched_api_key,
            account=None,
            proxy=None,
            latency_ms=latency_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cache_read_tokens=0,
            cache_creation_tokens=0,
        )
        store_response(resp_obj, chat_req.messages, store=request.store)
        return resp_obj

    resolved_model_id = _resolve_upstream_model_alias(chat_req.model)
    if resolved_model_id != chat_req.model:
        chat_req = chat_req.model_copy(update={"model": resolved_model_id})

    chat_req, model_config, plugin, variables, log_model, candidates = _resolve_execution_target(
        chat_req, start_time, prompt_tokens, matched_api_key
    )
    cooldown_sec = _safe_float(variables.get("account_switch_cooldown"), 10.0)
    switch_wait = _safe_float(variables.get("account_switch_wait"), 0.0)

    native_result = await _try_native_responses(
        request=request,
        chat_req=chat_req,
        model_config=model_config,
        plugin=plugin,
        variables=variables,
        candidates=candidates,
        cooldown_sec=cooldown_sec,
        switch_wait=switch_wait,
        start_time=start_time,
        log_model=log_model,
        prompt_tokens=prompt_tokens,
        matched_api_key=matched_api_key,
    )
    if native_result is not None:
        return native_result

    if request.stream:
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

        def on_stream_success(
            resp_id: str,
            p_tok: int,
            c_tok: int,
            cr_tok: int,
            cc_tok: int,
            final_resp: dict,
        ) -> None:
            latency_ms = round((time.time() - start_time) * 1000, 2)
            _record_success(
                log_id=resp_id,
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
            store_response(final_resp, chat_req.messages, store=request.store)

        def on_stream_error(
            resp_id: str,
            exc: Exception,
            p_tok: int,
            c_tok: int,
            cr_tok: int,
            cc_tok: int,
        ) -> None:
            latency_ms = round((time.time() - start_time) * 1000, 2)
            _record_stream_error(
                log_id=resp_id,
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
            stream_chat_chunks_to_responses_sse(
                req=request,
                iterator=iterator,
                buffered=buffered,
                initial_prompt_tokens=prompt_tokens,
                estimate_tokens_fn=_estimate_tokens,
                usage_cache_tokens_fn=_usage_cache_tokens,
                close_stream_fn=_close_stream,
                on_success=on_stream_success,
                on_error=on_stream_error,
            ),
            media_type="text/event-stream",
            headers=_sse_headers(),
        )

    chat_resp, final_prompt_tokens = await _execute_non_streaming(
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
    if isinstance(chat_resp, ChatCompletionResponse):
        resp_obj = chat_response_to_responses_object(
            chat_resp, request, prompt_tokens=final_prompt_tokens
        )
        store_response(resp_obj, chat_req.messages, store=request.store)
        return resp_obj
    return chat_resp


@router.get("/responses/{response_id}")
async def get_response(response_id: str, http_request: Request):
    """Retrieve a previously stored /v1/responses object by ID."""
    _authenticate_local_api_key(http_request)
    stored = get_stored_response(response_id)
    if stored is None:
        raise HTTPException(
            status_code=404,
            detail={
                "error": {
                    "message": f"Response '{response_id}' not found",
                    "type": "invalid_request_error",
                    "code": "response_not_found",
                }
            },
        )
    return stored


def _provider_reasoning_levels(plugin: Any) -> List[str]:
    """Return provider-level reasoning options used when a model omits its own."""
    for variable in getattr(plugin.metadata, "variables", []) or []:
        if variable.name != "reasoning_effort" or not variable.options:
            continue
        levels: List[str] = []
        for option in variable.options:
            level = str(option or "").strip().lower()
            if level in REASONING_EFFORT_SUFFIXES and level not in levels:
                levels.append(level)
        return levels
    return []


def _model_card(
    model_config: Any, owned_by: str, plugin: Optional[Any] = None
) -> ModelCard:
    supports_vision = bool(getattr(model_config, "supports_vision", False))
    modalities = ["text", "image"] if supports_vision else ["text"]
    reasoning_levels = [
        str(level).strip().lower()
        for level in (getattr(model_config, "reasoning_levels", []) or [])
        if str(level).strip().lower() in REASONING_EFFORT_SUFFIXES
    ]
    if not reasoning_levels and plugin is not None:
        reasoning_levels = _provider_reasoning_levels(plugin)
    return ModelCard(
        id=model_config.id,
        owned_by=owned_by,
        reasoning_levels=reasoning_levels,
        context_window=getattr(model_config, "context_window", None),
        max_tokens=getattr(model_config, "max_tokens", None),
        supports_vision=supports_vision,
        input_modalities=modalities,
        architecture={
            "input_modalities": modalities,
            "output_modalities": ["text"],
        },
    )


def _rule_model_card(rule: Any, active_models: List[Tuple[Any, Any]]) -> ModelCard:
    """Advertise vision only when every target of a rule accepts images.

    Explicit rule limits win; otherwise the smallest target limit is used so a
    virtual model never advertises more context than one of its backends holds.
    """
    by_id = {model_config.id: model_config for model_config, _ in active_models}
    # Targets may carry a manual ``:<level>`` suffix; the limit lookup needs the
    # underlying model ID.
    targets = [by_id.get(split_reasoning_suffix(target)[0]) for target in rule.targets]
    known_targets = [target for target in targets if target is not None]
    supports_vision = bool(known_targets) and all(
        bool(getattr(target, "supports_vision", False)) for target in known_targets
    )
    target_contexts = [
        target.context_window
        for target in known_targets
        if getattr(target, "context_window", None)
    ]
    target_max_tokens = [
        target.max_tokens
        for target in known_targets
        if getattr(target, "max_tokens", None)
    ]
    context_window = getattr(rule, "context_window", None)
    if context_window is None and target_contexts:
        context_window = min(target_contexts)
    max_tokens = getattr(rule, "max_tokens", None)
    if max_tokens is None and target_max_tokens:
        max_tokens = min(target_max_tokens)
    modalities = ["text", "image"] if supports_vision else ["text"]
    return ModelCard(
        id=rule.model_id,
        owned_by="load_balancer",
        context_window=context_window,
        max_tokens=max_tokens,
        supports_vision=supports_vision,
        reasoning_levels=list(plugin_manager.get_rule_reasoning_levels(rule)),
        input_modalities=modalities,
        architecture={
            "input_modalities": modalities,
            "output_modalities": ["text"],
        },
    )


@router.get("/models", response_model=ModelListResponse)
async def list_models():
    """List all available models from active plugins and load balancing rules in OpenAI format."""
    cards: List[ModelCard] = []
    seen = set()
    active_models = plugin_manager.get_all_active_models()

    # Include custom load balancing rule models
    for rule in plugin_manager.get_load_balancing_rules():
        if rule.enabled and rule.model_id not in seen:
            cards.append(_rule_model_card(rule, active_models))
            seen.add(rule.model_id)

    for model_config, plugin in active_models:
        if model_config.id not in seen:
            cards.append(_model_card(model_config, plugin.metadata.id, plugin))
            seen.add(model_config.id)
    return ModelListResponse(data=cards)


@router.get("/models/{model_id:path}", response_model=ModelCard)
async def get_model(model_id: str):
    """Get information about a specific model."""
    active_models = plugin_manager.get_all_active_models()
    for rule in plugin_manager.get_load_balancing_rules():
        if rule.enabled and rule.model_id == model_id:
            return _rule_model_card(rule, active_models)

    for model_config, plugin in active_models:
        if model_config.id == model_id:
            return _model_card(model_config, plugin.metadata.id, plugin)
    raise HTTPException(
        status_code=404,
        detail={
            "error": {
                "message": f"Model '{model_id}' not found",
                "type": "invalid_request_error",
                "code": "model_not_found",
            }
        },
    )
