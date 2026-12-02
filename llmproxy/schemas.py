from __future__ import annotations

import time
import uuid
from typing import Any, Dict, List, Literal, Optional, Union
from pydantic import BaseModel, ConfigDict, Field, model_validator


# ==========================================
# OpenAI-Compatible Schemas
# ==========================================

class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="allow")

    role: Literal["system", "user", "assistant", "function", "tool"] = "user"
    content: Optional[Union[str, List[Dict[str, Any]]]] = ""
    name: Optional[str] = None
    tool_calls: Optional[List[Dict[str, Any]]] = None
    tool_call_id: Optional[str] = None
    function_call: Optional[Dict[str, Any]] = None


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str
    messages: List[ChatMessage]
    temperature: Optional[float] = 1.0
    top_p: Optional[float] = 1.0
    n: Optional[int] = 1
    stream: Optional[bool] = False
    stop: Optional[Union[str, List[str]]] = None
    max_tokens: Optional[int] = None
    max_completion_tokens: Optional[int] = None
    presence_penalty: Optional[float] = 0.0
    frequency_penalty: Optional[float] = 0.0
    user: Optional[str] = None
    tools: Optional[List[Dict[str, Any]]] = None
    tool_choice: Optional[Union[str, Dict[str, Any]]] = None
    parallel_tool_calls: Optional[bool] = None
    functions: Optional[List[Dict[str, Any]]] = None
    function_call: Optional[Union[str, Dict[str, Any]]] = None
    response_format: Optional[Dict[str, Any]] = None
    reasoning_effort: Optional[str] = None
    extra_body: Optional[Dict[str, Any]] = None
    stream_options: Optional[Dict[str, Any]] = None


class ResponsesRequest(BaseModel):
    """OpenAI Responses API (/v1/responses) request payload."""

    model_config = ConfigDict(extra="allow")

    model: str
    input: Optional[Union[str, List[Any]]] = ""
    instructions: Optional[str] = None
    stream: Optional[bool] = False
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    max_output_tokens: Optional[int] = None
    max_tokens: Optional[int] = None
    tools: Optional[List[Dict[str, Any]]] = None
    tool_choice: Optional[Union[str, Dict[str, Any]]] = None
    parallel_tool_calls: Optional[bool] = None
    reasoning: Optional[Dict[str, Any]] = None
    reasoning_effort: Optional[str] = None
    text: Optional[Dict[str, Any]] = None
    prompt_cache_key: Optional[str] = None
    prompt_cache_retention: Optional[str] = None
    user: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None
    store: Optional[bool] = None
    previous_response_id: Optional[str] = None
    truncation: Optional[str] = None
    include: Optional[List[str]] = None
    stop: Optional[Union[str, List[str]]] = None
    extra_body: Optional[Dict[str, Any]] = None


class ChatChoice(BaseModel):
    model_config = ConfigDict(extra="allow")

    index: int = 0
    message: ChatMessage
    finish_reason: Optional[str] = "stop"
    logprobs: Optional[Any] = None


class ChatChoiceDelta(BaseModel):
    model_config = ConfigDict(extra="allow")

    index: int = 0
    delta: Dict[str, Any]
    finish_reason: Optional[str] = None
    logprobs: Optional[Any] = None


class CompletionUsage(BaseModel):
    model_config = ConfigDict(extra="allow")

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cache_read_input_tokens: Optional[int] = None
    cache_creation_input_tokens: Optional[int] = None
    prompt_tokens_details: Optional[Dict[str, Any]] = None

    @model_validator(mode="after")
    def _normalize_cache_counters(self) -> "CompletionUsage":
        """Expose cache counters in both OpenAI and Anthropic shapes.

        OpenAI-compatible providers report cached prompt tokens as
        ``prompt_tokens_details.cached_tokens`` while Anthropic reports
        ``cache_read_input_tokens``. Normalizing here keeps request logs,
        dashboard statistics, and API clients consistent for every plugin.
        """
        details = self.prompt_tokens_details
        if not isinstance(details, dict):
            details = {}

        cached_tokens = details.get("cached_tokens")
        if cached_tokens is None:
            cached_tokens = details.get("cache_read_input_tokens")

        if self.cache_read_input_tokens is None:
            try:
                if cached_tokens is not None:
                    self.cache_read_input_tokens = max(0, int(cached_tokens))
            except (TypeError, ValueError):
                pass
        else:
            try:
                self.cache_read_input_tokens = max(
                    0, int(self.cache_read_input_tokens)
                )
            except (TypeError, ValueError):
                self.cache_read_input_tokens = None
            if self.cache_read_input_tokens is not None:
                details.setdefault("cached_tokens", self.cache_read_input_tokens)

        if self.cache_creation_input_tokens is None:
            created_tokens = details.get("cache_creation_input_tokens")
            if created_tokens is not None:
                try:
                    self.cache_creation_input_tokens = max(0, int(created_tokens))
                except (TypeError, ValueError):
                    pass

        self.prompt_tokens_details = details or None
        return self


class ChatCompletionResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str
    object: str = "chat.completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: List[ChatChoice]
    usage: Optional[CompletionUsage] = None
    system_fingerprint: Optional[str] = None


class ChatCompletionChunk(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str
    object: str = "chat.completion.chunk"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: List[ChatChoiceDelta]
    usage: Optional[CompletionUsage] = None


class ModelCard(BaseModel):
    id: str
    object: str = "model"
    created: int = Field(default_factory=lambda: int(time.time()))
    owned_by: str = "llmproxy"
    permission: List[Dict[str, Any]] = []
    # Levels accepted through ``reasoning_effort`` (or a ``:<level>`` suffix).
    # Clients may use these to offer a reasoning selector without listing the
    # levels as separate model IDs.
    reasoning_levels: List[str] = Field(default_factory=list)
    # Configured limits, additive to the OpenAI model-card shape. ``None`` when
    # the model has no explicit configuration (for example load-balancer rules).
    context_window: Optional[int] = None
    max_tokens: Optional[int] = None
    # Vision capability advertised to clients. ``input_modalities`` follows the
    # OpenRouter/OpenAI-compatible convention used by model catalogues.
    supports_vision: bool = False
    input_modalities: List[str] = Field(default_factory=lambda: ["text"])
    output_modalities: List[str] = Field(default_factory=lambda: ["text"])
    # OpenRouter-style capability block for clients that read it.
    architecture: Optional[Dict[str, Any]] = None


class ModelListResponse(BaseModel):
    object: str = "list"
    data: List[ModelCard]


# ==========================================
# Plugin & Customization Schemas
# ==========================================

class Account(BaseModel):
    id: str = Field(default_factory=lambda: f"acc_{uuid.uuid4().hex[:8]}")
    provider_id: str
    name: str
    api_key: str = ""
    base_url: Optional[str] = None
    priority: int = 1
    weight: int = 1
    enabled: bool = True
    pinned: bool = False
    # Per-account opt-out for local usage/quota bookkeeping. Used by generic
    # OpenAI/Anthropic-compatible endpoints that have no meaningful quota.
    disable_usage_tracking: bool = False
    rate_limited_until: Optional[float] = None
    error_count: int = 0
    success_count: int = 0
    last_used_at: Optional[float] = None
    proxy_id: Optional[str] = None
    proxy_url: Optional[str] = None
    extra_config: Dict[str, Any] = Field(default_factory=dict)

    def is_available(self, now: Optional[float] = None) -> bool:
        if not self.enabled:
            return False
        current_time = now if now is not None else time.time()
        if self.rate_limited_until is not None and self.rate_limited_until > current_time:
            return False
        return True


class AccountCreate(BaseModel):
    provider_id: str
    name: str
    api_key: str = ""
    base_url: Optional[str] = None
    priority: int = 1
    weight: int = 1
    enabled: bool = True
    pinned: bool = False
    disable_usage_tracking: bool = False
    proxy_id: Optional[str] = None
    proxy_url: Optional[str] = None
    extra_config: Dict[str, Any] = Field(default_factory=dict)


class AccountUpdate(BaseModel):
    name: Optional[str] = None
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    priority: Optional[int] = None
    weight: Optional[int] = None
    enabled: Optional[bool] = None
    pinned: Optional[bool] = None
    disable_usage_tracking: Optional[bool] = None
    proxy_id: Optional[str] = None
    proxy_url: Optional[str] = None
    extra_config: Optional[Dict[str, Any]] = None


# ==========================================
# External Proxy Schemas
# ==========================================

class Proxy(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str = Field(default_factory=lambda: f"proxy_{uuid.uuid4().hex[:8]}")
    name: str
    url: str  # e.g. "http://user:pass@host:port" or "socks5://host:port"
    enabled: bool = True
    rate_limited_until: Optional[float] = None
    error_count: int = 0
    success_count: int = 0
    last_used_at: Optional[float] = None
    tags: List[str] = Field(default_factory=list)

    def is_available(self, now: Optional[float] = None) -> bool:
        if not self.enabled:
            return False
        current_time = now if now is not None else time.time()
        if self.rate_limited_until is not None and self.rate_limited_until > current_time:
            return False
        return True


class ProxyCreate(BaseModel):
    name: str
    url: str
    enabled: bool = True
    tags: List[str] = Field(default_factory=list)


class ProxyUpdate(BaseModel):
    name: Optional[str] = None
    url: Optional[str] = None
    enabled: Optional[bool] = None
    tags: Optional[List[str]] = None
    rate_limited_until: Optional[float] = None


class PluginVariable(BaseModel):
    name: str
    label: str
    type: Literal["string", "number", "boolean", "secret", "select"] = "string"
    default: Any = ""
    value: Any = ""
    required: bool = False
    description: str = ""
    options: Optional[List[str]] = None


class PluginModelConfig(BaseModel):
    id: str
    name: str
    upstream_model: Optional[str] = None
    enabled: bool = True
    context_window: Optional[int] = 8192
    max_tokens: Optional[int] = 4096
    parameters: Dict[str, Any] = Field(default_factory=dict)
    # Reasoning levels this model accepts through ``reasoning_effort``. The
    # proxy maps the level internally; clients use the base model ID.
    reasoning_levels: List[str] = Field(default_factory=list)
    # Whether the upstream model accepts image parts. Advertised through
    # ``/v1/models`` and used by the dashboard vision toggle. The proxy always
    # forwards image parts; this is capability metadata for clients.
    supports_vision: bool = False


class PluginMetadata(BaseModel):
    id: str
    name: str
    description: str = ""
    version: str = "1.0.0"
    author: str = "custom"
    enabled: bool = True
    pinned: bool = False
    filename: Optional[str] = None
    # Plugins that expose a live upstream usage/quota meter set this to True and
    # either capture rate-limit headers or implement ``fetch_usage_quota``.
    supports_usage_meter: bool = False
    # Provider-owned OAuth login shown in the Accounts tab. The dashboard calls
    # the generic BasePlugin.oauth_* methods; no provider-specific routes.
    oauth_login: bool = False
    oauth_local_import: bool = False
    oauth_hint: str = ""
    variables: List[PluginVariable] = Field(default_factory=list)
    models: List[PluginModelConfig] = Field(default_factory=list)


class PluginSourceUpdate(BaseModel):
    code: str


class PluginConfigUpdate(BaseModel):
    enabled: Optional[bool] = None
    pinned: Optional[bool] = None
    variables: Optional[Dict[str, Any]] = None


# ==========================================
# Local API Key & Usage Tracking Schemas
# ==========================================

class APIKey(BaseModel):
    id: str = Field(default_factory=lambda: f"key_{uuid.uuid4().hex[:8]}")
    key: str
    name: str
    enabled: bool = True
    created_at: float = Field(default_factory=time.time)
    last_used_at: Optional[float] = None
    total_requests: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    expires_at: Optional[float] = None
    max_requests: Optional[int] = None
    is_temporary: bool = False

    def is_valid(self, now: Optional[float] = None) -> bool:
        if not self.enabled:
            return False
        current_time = now if now is not None else time.time()
        if self.expires_at is not None and current_time > self.expires_at:
            return False
        if self.max_requests is not None and self.total_requests >= self.max_requests:
            return False
        return True


class APIKeyCreate(BaseModel):
    name: str
    key: Optional[str] = None
    enabled: bool = True
    expires_at: Optional[float] = None
    max_requests: Optional[int] = None
    is_temporary: bool = False


class APIKeyUpdate(BaseModel):
    name: Optional[str] = None
    enabled: Optional[bool] = None
    expires_at: Optional[float] = None
    max_requests: Optional[int] = None
    is_temporary: Optional[bool] = None


# ==========================================
# Custom Load Balancing Rules Schemas
# ==========================================

class LoadBalancingRule(BaseModel):
    id: str = Field(default_factory=lambda: f"rule_{uuid.uuid4().hex[:8]}")
    model_id: str  # Custom model ID exposed to /v1
    name: str
    enabled: bool = True
    strategy: Literal["round_robin", "least_used", "random", "fallback", "priority"] = "round_robin"
    targets: List[str] = Field(default_factory=list)  # Target model IDs
    # When true the rule fixes reasoning per target (the historical behavior)
    # and does not advertise a reasoning selector to clients. When false the
    # downstream client controls reasoning and the rule advertises the levels
    # selected in ``exposed_reasoning_levels``.
    manual_reasoning: bool = True
    exposed_reasoning_levels: List[str] = Field(default_factory=list)
    # Per-target remapping of a client-requested level to the level that target
    # should receive, e.g. {"cx/gpt-6-luna": {"high": "max"}}.
    reasoning_overrides: Dict[str, Dict[str, str]] = Field(default_factory=dict)
    # Advertised limits for the virtual model. ``None`` derives the value from
    # the rule's targets (the smallest limit wins).
    context_window: Optional[int] = None
    max_tokens: Optional[int] = None
    created_at: float = Field(default_factory=time.time)
    description: Optional[str] = ""


class LoadBalancingRuleCreate(BaseModel):
    model_id: str
    name: str
    enabled: bool = True
    strategy: str = "round_robin"
    targets: List[str] = Field(default_factory=list)
    manual_reasoning: bool = True
    exposed_reasoning_levels: List[str] = Field(default_factory=list)
    reasoning_overrides: Dict[str, Dict[str, str]] = Field(default_factory=dict)
    context_window: Optional[int] = None
    max_tokens: Optional[int] = None
    description: Optional[str] = ""


class LoadBalancingRuleUpdate(BaseModel):
    model_id: Optional[str] = None
    name: Optional[str] = None
    enabled: Optional[bool] = None
    strategy: Optional[str] = None
    targets: Optional[List[str]] = None
    manual_reasoning: Optional[bool] = None
    exposed_reasoning_levels: Optional[List[str]] = None
    reasoning_overrides: Optional[Dict[str, Dict[str, str]]] = None
    context_window: Optional[int] = None
    max_tokens: Optional[int] = None
    description: Optional[str] = None


class RequestLogEntry(BaseModel):
    id: str
    timestamp: float = Field(default_factory=time.time)
    model: str
    plugin_id: Optional[str] = None
    api_key_id: Optional[str] = None
    status: Literal["success", "error"] = "success"
    status_code: int = 200
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0
    error_message: Optional[str] = None
