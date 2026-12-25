<p align="center">
  <img src="assets/icon.svg" width="72" height="72" alt="LLMProxy Icon">
</p>

# LLMProxy

**Minimalist, High-Performance AI Router & Proxy with Dynamic Plugin Architecture.**

LLMProxy routes OpenAI-compatible chat completion requests to various LLM providers (e.g. Antigravity, Codex, OpenRouter, Anthropic Messages, and generic OpenAI-compatible APIs).

The only components hard-coded into the router are the **monochrome web dashboard** and the **hosted OpenAI API endpoint (`/v1`)**. Every provider is a standalone Python file in `plugins/` that can be swapped, edited live, or hot-reloaded directly from the dashboard.

---

## Features

- **Dynamic Plugin Architecture**:
  - Providers are standalone Python files in `plugins/` adhering to `BasePlugin`.
  - Hot-reload without downtime when files are added or modified.
  - Built-in providers:
    - `plugins/antigravity.py`: Antigravity provider (Gemini 3.8 Flash, Claude Sonnet 4.6, Claude Opus 4.6 Thinking).
    - `plugins/gemini.py`: Google Gemini API provider (Gemini 4 Argon, 3.8/3.7/3.6 Flash, 3.1 Pro, 2.5 Pro/Flash, Gemma 4; tools, thinking controls, caching, usage).
    - `plugins/codex.py`: OpenAI Codex provider (GPT-6 Luna, GPT-4o, GPT-4o Mini, reasoning effort control).
    - `plugins/anthropic_proxy.py`: Anthropic Messages API provider (Claude Haiku 5.5, Sonnet 5.5, Opus 5.5, Fable 5.2, extended thinking).
    - `plugins/openrouter.py`: OpenRouter gateway with curated free models (Nemotron 3 Ultra, ERNIE 5.5 Flash Preview, Inkling 2 Small, and more).
    - `plugins/nous_oauth.py`: Nous Free Tier (Hermes Agent device login from the Accounts tab; Free-plan `:free` models without an API key).
    - `plugins/mistral_vibe.py`: Mistral Vibe (the same browser sign-in as the Vibe CLI; Free-plan Vibe models with reasoning, vision, and prompt caching).
    - OAuth providers expose one generic **Sign in / Connect Account** flow from the Accounts tab. The plugin owns the device or loopback flow, callback parsing, local import, and token refresh; the dashboard calls `/api/plugins/{id}/oauth/*` and never has provider-specific OAuth routes.
    - `plugins/openai_compatible.py`: Generic proxy for local Ollama, vLLM, LMStudio, etc.
- **Image / Vision Input Across Providers**:
  - Accepts OpenAI `image_url` parts plus Anthropic (`image`) and Gemini
    (`inlineData`) spellings on the same `/v1/chat/completions` endpoint.
  - Data URLs are passed inline, and provider adapters translate them to
    Anthropic `image` blocks, Gemini `inlineData`, and Codex `input_image`.
  - Remote HTTP(S) image URLs are downloaded for Gemini-backed providers that
    cannot fetch arbitrary URLs.
  - Vision-capable models advertise `supports_vision`, `input_modalities`, and
    `architecture.input_modalities` in `GET /v1/models`.
  - Load-balancing rules prefer vision-capable targets for image requests.
  - The Playground can attach images, and the Models tab has a Vision toggle.
- **Context Caching Passthrough**:
  - Anthropic `cache_control` breakpoints are preserved on system prompts, messages, and tools.
  - `anthropic_proxy` automatically adds cache breakpoints when an OpenAI-style client sends none (`auto_prompt_cache`, enabled by default).
  - OpenAI-compatible providers forward `prompt_cache_key` and `prompt_cache_retention`.
  - Gemini/Antigravity accepts `cachedContent` references, and cached-token counts are reported through OpenAI-style usage details.
  - Every provider normalizes OpenAI (`prompt_tokens_details.cached_tokens`) and Anthropic (`cache_read_input_tokens` / `cache_creation_input_tokens`) cache counters. `prompt_tokens` counts the full prompt, including cached tokens.
  - Streaming providers request upstream usage so cache telemetry is recorded even when the client does not ask for usage.
  - Request logs persist cache-read/write counters, and the dashboard shows a per-request cache column and a cache hit rate.
- **Provider Management & Fullscreen Configuration**:
  - Three concise actions per provider: **Edit**, **Refresh**, and **Delete**.
  - **Pin to Top**: Pin favorite providers to prioritize them across the dashboard and status overview.
  - **Edit Identity**: Rename a provider's ID, display name, and source filename from the fullscreen window header. Accounts and saved variables follow the provider to its new ID.
  - **Fullscreen Configuration Window**: Fits the entire screen with dedicated tabs for:
    - **Python Code**: Live syntax validation, template insertion, local file swap, and hot-reload.
    - **Accounts & Pool**: Multi-account credentials, failovers, and priority weights.
    - **Load Balancing Strategy**: Round Robin, Least Used, Random, and Fallback with rate-limit cooldown settings.
    - **Variables**: Dynamically declared plugin variables (keys, base URLs, options).
    - **Models**: Add, edit, or remove custom model aliases and parameter mappings.
- **Local API Keys & Per-Key Usage Tracking**:
  - Create, edit, and delete local API keys directly from the **Overview** tab or via `/api/keys`.
  - Detailed per-key usage analytics: request counts, prompt tokens, completion tokens, total tokens, and last-used timestamps.
  - When local keys are created, clients authenticate using `Authorization: Bearer <key>` or `x-api-key: <key>`. (When no keys are configured, requests are allowed without authentication).
- **Custom Load Balancing Rules (Virtual Models)**:
  - Create custom virtual models exposed on the `/v1` endpoint (e.g. `smart-router`, `hybrid-coder`).
  - Select target models from any installed provider. Reasoning variants are folded
    into one target with a level picker instead of appearing as `:none`/`:high` models.
  - Choose the reasoning mode. **Manual** (default) fixes a level per target and
    does not advertise reasoning to clients. **Client** lets the downstream client
    choose `reasoning_effort`, advertises only the exposed levels that every
    selected target can serve, and supports per-target remapping such as
    `high -> max` for one model while other targets keep `high`.
  - Select a routing strategy: Round Robin, Least Used, Random, or Fallback.
  - Ordered target list: in Fallback mode the first entry is the primary and lower
    entries are the next fallbacks; Round Robin follows the same order.
  - Optional context window and max output tokens for the virtual model. When
    left blank, `/v1/models` reports the smallest limit across the targets.
  - The exposed model ID can be renamed at any time from the rule editor.
  - Transparently exposed in `GET /v1/models` and routed dynamically during completions.
  - Request logs and status views attribute each call to the target model that
    actually served it and that model's provider, not the virtual rule ID.
- **Unified Status & Limits Dashboard**:
  - Multi-provider tabbed view designed to scale cleanly across 50+ providers.
  - Accounts are pooled per provider **and** subscription tier: five Google AI Pro
    accounts share one usage window, while a Google free-tier account gets its own
    separate window. Tier labels come from the live provider plan
    (`paidTier` for Antigravity, `plan_type` for Codex, free/paid for OpenRouter),
    not from a stale login snapshot.
  - Each pool shows the combined remaining capacity across its accounts, the
    account count, cooldown/no-data badges, and an expandable per-account roster.
  - Clean limit progress bars with an option to hide specific limits that do not
    apply to a pool.
  - **Graph View** plots an XY line graph of **remaining capacity % (Y-axis, 100% = fully available, 0% = fully used)** against **date (X-axis)** across `1H`/`6H`/`24H`/`7D`/`30D`/`All` ranges, with provider filtering and a `Pooled` / `Windows` series toggle. Usage snapshots are persisted to `data/usage_history.json` automatically during live requests, status refreshes, and periodic background polling. Providers without reported percentage limits or credit-only balances (e.g. USD credits) are excluded from the graph.
  - Providers that expose a live usage meter set `supports_usage_meter`; the dashboard then shows real limits instead of a fabricated quota bar. Rate-limit headers (`x-ratelimit-*` and `anthropic-ratelimit-*`) are normalized automatically, and providers with a dedicated usage endpoint implement `fetch_usage_quota` (for example Ollama Cloud balance and 30-day usage).
  - Metered accounts can disable **Track usage &amp; quota** individually, which stops local request counters and rate-limit cooldowns for unlimited or externally billed endpoints. Providers without a usage meter show no quota section at all.
  - OpenRouter accounts display their live available credit balance as prominent text instead of a usage bar.
  - OpenCode Go accounts display live rolling, weekly, and monthly usage from the Go usage API.
  - **CLIProxyAPI-compatible usage hub**: T3 Code and OpenCode can read pooled account limits through `/v0/management/auth-files`, `/v0/management/auth-files/models`, and `/v0/management/api-call`. Every provider account is listed (with `tier`, `tier_label`, and `pool_id`), and `/v0/management/usage` returns the same provider/tier-grouped windows as the Status tab: combined remaining capacity, pooled credits, and the per-account roster. The hub URL and management key are shown on the **Overview** tab. OpenCode Go accounts are included with the `opencode` provider kind.
  - **Persistent Request Audit Logs**: All requests, latency metrics, token estimations, and errors are saved to disk (`data/request_logs.json`) and preserved across server restarts.
- **Interactive Chat Playground**:
  - Balanced 1:1 split between model parameters and the chat thread.
  - Test custom rules and provider models with real-time streaming feedback.

---

## Why Claude Code is not bundled

LLMProxy intentionally does not ship a built-in Claude Code provider. Anthropic's
terms prohibit routing Claude Code traffic through third-party proxies, and
accounts detected doing so may be suspended. Antigravity carries a similar
restriction, but its appeals process is considerably more forgiving, and the
Antigravity CLI (`agy`) is not yet as capable as Claude Code. We therefore keep
the Antigravity integration available while leaving Claude Code automation to
users with an approved setup. If you have your own sanctioned credentials, you can
still add a custom provider from the dashboard without modifying the repository.

## Anthropic and reasoning controls

The bundled `templates/anthropic_proxy.py` template talks to Anthropic's native
Messages API and pre-configures **Claude Haiku 5.5**, **Claude Sonnet 5.5**,
**Claude Opus 5.5**, and **Claude Fable 5.2**. Extended thinking is controlled by
the `reasoning_effort` variable (`none`, `low`, `medium`, `high`, `xhigh`, or
`max`). A request-level `reasoning_effort` value takes precedence, and
temperature/top-p are omitted automatically whenever thinking is active.
Claude 4.6 and newer use adaptive thinking with `output_config.effort`; older
models fall back to an explicit thinking budget.

Reasoning is returned to OpenAI-compatible clients as `reasoning_content` in
both streaming deltas and non-streaming messages, and the dashboard Playground
renders it above the answer. Current Anthropic models omit thinking text unless
the request asks for it, so the plugin sends `thinking.display: "summarized"` by
default (`thinking_display`, or `extra_body.thinking.display`, can switch it to
`omitted`). When a gateway still returns empty thinking text, summaries carried
in `summaries`/`summary` fields are surfaced instead. The plugin also keeps the
signed thinking blocks from a tool-use turn and replays them when the tool result
is sent back, which Anthropic requires to continue a reasoning chain across tool
calls. Requests may pass the level as `reasoning_effort`, as a `<model>:<level>`
suffix, or as `extra_body.reasoning.effort`.

Anthropic can answer a request with a different model when a safety classifier
declines the requested one (server-side fallback). The plugin opts in with the
`fallbacks` variable (or `extra_body.fallbacks`) and inspects the response's
top-level `model`, `fallback` content blocks, and `usage.iterations` records. A
fallback-served turn is prefixed with `The model has been downgraded to <model>`
in the assistant content, including the very first streamed chunk.

The plugin also enables Anthropic prompt caching for OpenAI-style clients that
do not send `cache_control` themselves. With `auto_prompt_cache` on (the
default), it places one ephemeral breakpoint at the end of the system prompt and
one at the end of the final message, provided the request is at least Anthropic's
minimum cacheable size (1024 tokens, or 2048 for Haiku). Explicit client
breakpoints and `extra_body.cache_control` are left untouched. Set
`auto_prompt_cache` to `false` if you prefer to control cache writes yourself.

`GET /v1/models` lists each model once under a provider-namespaced ID. The
built-in templates use these short prefixes, while each plugin keeps the
provider's native ID in `upstream_model`:

| Template | Prefix | Example exposed ID |
|---|---|---|
| `agentrouter` | `ar` | `ar/deepseek-v4.1-flash` |
| `anthropic_proxy` | `ap` | `ap/claude-opus-5-5` |
| `antigravity` | `ag` | `ag/gemini-3.8-flash` |
| `cloudflare_workers_ai` | `cf` | `cf/openai/gpt-oss-120b` |
| `codex` | `cx` | `cx/gpt-6-luna` |
| `gemini` | `gm` | `gm/gemini-3.8-flash` |
| `groqcloud` | `groq` | `groq/openai/gpt-oss-120b` |
| `mistral_vibe` | `mv` | `mv/mistral-medium-3.5` |
| `mock_provider` | `mock` | `mock/mock-gpt-4o` |
| `modelscope` | `ms` | `ms/Qwen/Qwen3.5-27B` |
| `moonmath_zro` | `zro` | `zro/deepseek-v4.1-flash` |
| `munito_ai` | `munito` | `munito/deepseek-ai/deepseek-v4.1-flash-1017` |
| `nanogpt` | `ng` | `ng/qwen/qwen3.8-27b-uncensored` |
| `nous_oauth` | `np` | `np/qwen/qwen4-max:free` |
| `nvidia_nim` | `nim` | `nim/nvidia/nemotron-3-ultra-550b-a55b` |
| `openai_compatible` | `compat` | `compat/default-model` |
| `opencode_free` | `oc` | `oc/deepseek-v4.1-flash-free` |
| `opencode_go` | `ocg` | `ocg/gpt-6-luna` |
| `openrouter` | `or` | `or/google/gemma-4-31b-it:free` |

Existing clients and load-balancing rules must use the prefixed IDs. Custom
models added from the dashboard keep the ID you give them.

Models that support reasoning also carry a `reasoning_levels` field, and every
plugin-backed model reports its configured limits through `context_window` and
`max_tokens`:

```json
{
  "id": "ap/claude-opus-5-5",
  "object": "model",
  "owned_by": "anthropic_proxy",
  "reasoning_levels": ["none", "low", "medium", "high", "xhigh", "max"],
  "context_window": 200000,
  "max_tokens": 64000
}
```

Clients can use those levels to offer a reasoning selector and send the chosen
level as `reasoning_effort` in the request body. The proxy maps it internally;
no separate model IDs are required.

Every model's exposed ID — built-in, custom, or a virtual rule — can be renamed
after creation from the dashboard; requests must then use the new ID.

The `:<level>` suffix is also accepted generically for any provider model and is
stripped before routing. For example `cx/gpt-6-luna:high` resolves to
`cx/gpt-6-luna` with the per-request `reasoning_effort` set to `high`.

Custom load balancing rules support two reasoning modes:

- **Manual** (default): each target stores its own `:level`, the rule does not
  advertise reasoning in `/v1/models`, and the configured level is used for that
  target.
- **Client**: the client sends `reasoning_effort` (or `model:level`), the rule
  advertises only its configured exposed levels, and each target can remap a
  requested level independently. For example a rule with three targets can let
  the first two use `high` and map `high -> max` for the third:

```json
{
  "model_id": "smart-router",
  "manual_reasoning": false,
  "exposed_reasoning_levels": ["low", "high"],
  "targets": ["gm/gemini-3.8-flash", "cx/gpt-6-luna", "ocg/kimi-k3"],
  "reasoning_overrides": {"ocg/kimi-k3": {"high": "max"}}
}
```

A client request with `"reasoning_effort": "high"` then reaches the first two
targets as `high` and the third as `max`. Levels that cannot be served by every
target (directly or through a remap) are never advertised.

A target that has no reasoning support at all can be mapped to
`__default__` (shown as **Default / unspecified** in the rule editor). The
exposed level is still accepted for rule selection, but no reasoning control is
forwarded to that target.

---

## Quickstart with Docker

### 1. Run with Docker Compose (Recommended)

```bash
docker compose up -d
```

The container runs with volume mounts for `./plugins` and `./data`, so any plugin changes on the host or in the container persist and hot-reload automatically.

### 2. Run with Docker CLI

Run the pre-built image from GitHub Container Registry (GHCR):

```bash
docker run -d --name llmproxy -p 8000:8000 -v $(pwd)/plugins:/app/plugins -v $(pwd)/data:/app/data ghcr.io/epickitrolaz/llmproxy:latest
```

Or build and run locally:

```bash
docker build -t llmproxy:latest .
docker run -d --name llmproxy -p 8000:8000 -v $(pwd)/plugins:/app/plugins -v $(pwd)/data:/app/data llmproxy:latest
```

### Accessing the Services

- **Web Dashboard**: [http://localhost:8000](http://localhost:8000)
- **Health Check**: [http://localhost:8000/health](http://localhost:8000/health)
- **OpenAI API Base**: `http://localhost:8000/v1`
- **Anthropic API Base**: `http://localhost:8000` (the Anthropic SDK/Claude Code appends `/v1/messages` itself)
- **Muse Code Base**: `http://localhost:8000` (or `http://localhost:8000/v1`) — serves `GET /muse-code/models` and `POST /responses` (plus `/v1/responses`), mapping native Muse model IDs like `muse-ember-1.1` to active provider models such as `ocg/muse-ember-1.1`

The dashboard is responsive: on phones and narrow windows the header collapses
into a compact two-row layout, navigation tabs scroll horizontally, tables keep
their first column visible while the rest scrolls, and dialogs open as
bottom sheets.

### Dashboard Security

Every `/api/*` dashboard route requires an admin token. The dashboard asks for
it once and stores it in the browser's local storage.

- Set `LLMPROXY_ADMIN_TOKEN` to a strong secret when the dashboard is reachable
  from anything other than the local machine. This is required for non-loopback
  clients: without it, remote `/api` requests are rejected even if a token file
  exists.
- When the variable is unset, the router generates a token once and writes it to
  `data/admin_token` (mode `0600`). Local requests can use that value.
- Credential fields in `GET /api/accounts` and `GET /api/keys` are masked.
  Admin-authenticated clients can fetch literal values from
  `/api/accounts/{id}/reveal` and `/api/keys/{id}/reveal`.
- CORS is disabled by default. Set `LLMPROXY_CORS_ORIGINS` to a comma-separated
  allowlist when a separate browser origin must call the API. A wildcard origin
  is supported but always disables credentials.

`/v1` client authentication is unchanged and remains independent of the
dashboard admin token.

---

## Local Development (Without Docker)

```bash
# Install dependencies
pip install -r requirements.txt

# Run server with hot-reload
uvicorn llmproxy.main:app --host 0.0.0.0 --port 8000 --reload

# Run test suite
pytest
```

---

## API Usage Examples

### 1. Local API Key Authentication

> **Important**:
> If you have configured local API keys in the **Overview** tab of the dashboard, you must provide your key in the `Authorization: Bearer <key>` header or `x-api-key` header. If no local keys are created, requests are permitted without authentication.

### Using `curl`

#### List Models (Includes Provider Models & Custom Rules)
```bash
curl http://localhost:8000/v1/models \
  -H "Authorization: Bearer sk-proxy-your-key"
```

#### Chat Completion (Non-Streaming)
```bash
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer sk-proxy-your-key" \
  -d '{
    "model": "ag/gemini-3.8-flash",
    "messages": [
      {"role": "user", "content": "Hello LLMProxy!"}
    ]
  }'
```

#### Chat Completion via Custom Load Balancing Rule
If you created a custom rule named `smart-router` in the **Load Balancing Rules** tab:
```bash
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer sk-proxy-your-key" \
  -d '{
    "model": "smart-router",
    "messages": [
      {"role": "user", "content": "Route to the best available provider."}
    ]
  }'
```

#### Image / Vision Completion
Send an OpenAI-style image part. `image_url` accepts either an `http(s)` URL or
a `data:` URL; the proxy translates it for the selected provider.
```bash
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer sk-proxy-your-key" \
  -d '{
    "model": "ag/gemini-3.8-flash",
    "messages": [{
      "role": "user",
      "content": [
        {"type": "text", "text": "What is in this image?"},
        {"type": "image_url", "image_url": {"url": "https://example.com/cat.png"}}
      ]
    }]
  }'
```

`GET /v1/models` reports `supports_vision` and `input_modalities` so clients can
show a vision selector without guessing from the model name.

#### Chat Completion (Streaming SSE)
```bash
curl -N -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer sk-proxy-your-key" \
  -d '{
    "model": "cx/gpt-6-luna",
    "messages": [
      {"role": "user", "content": "Explain quantum computing briefly."}
    ],
    "stream": true
  }'
```

#### OpenAI Responses API (`/v1/responses`)
```bash
curl -X POST http://localhost:8000/v1/responses \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer sk-proxy-your-key" \
  -d '{
    "model": "cx/gpt-6-luna",
    "instructions": "Be concise.",
    "input": "Explain quantum computing briefly.",
    "reasoning": {"effort": "medium"}
  }'
```

#### Anthropic Messages API (`/v1/messages`)
The `/v1/messages` and `/v1/messages/count_tokens` endpoints speak Anthropic's
native Messages API, so Anthropic-protocol clients can route any configured
provider (for example a Claude provider backed by API credits) through
LLMProxy. Requests are translated to the internal chat surface and run through
the same model resolution, account selection, failover, proxy pools, usage, and
logging machinery as `/v1/chat/completions`. Streaming uses the full Anthropic
SSE event stream (`message_start`, `content_block_start/delta/stop`,
`message_delta`, `message_stop`), including `thinking` and `tool_use` blocks.
Errors are returned in Anthropic's error envelope.
```bash
curl -X POST http://localhost:8000/v1/messages \
  -H "Content-Type: application/json" \
  -H "x-api-key: sk-proxy-your-key" \
  -H "anthropic-version: 2023-06-01" \
  -d '{
    "model": "ap/claude-sonnet-5-5",
    "max_tokens": 256,
    "system": "Be concise.",
    "messages": [{"role": "user", "content": "Hello!"}]
  }'
```

Notes:

- `thinking: {"type": "enabled", "budget_tokens": N}` maps onto the model's
  reasoning effort levels (`disabled` maps to `none`).
- `system` blocks, `cache_control` hints, tools, `tool_choice`, `tool_use` /
  `tool_result` blocks, and base64 or URL image blocks are all translated.
- Assistant `thinking` blocks are returned without a signature; Anthropic
  provider templates replay the signed blocks they cached proxy-side for the
  current tool loop, so round-tripped unsigned blocks stay safe.

### Using with Claude Code

Point Claude Code at LLMProxy with environment variables (for example in
`~/.claude/settings.json` under `env`, or your shell profile):

```json
{
  "env": {
    "ANTHROPIC_BASE_URL": "http://10.0.0.110:8080",
    "ANTHROPIC_AUTH_TOKEN": "sk-proxy-your-key",
    "ANTHROPIC_MODEL": "ap/claude-sonnet-5-5",
    "ANTHROPIC_SMALL_FAST_MODEL": "ap/claude-haiku-5-5"
  }
}
```

Remove any direct `ANTHROPIC_API_KEY` so requests go through the proxy instead.

### Using Official OpenAI Python SDK

```python
from openai import OpenAI

# If you configured local API keys, pass your key here.
# If no local keys exist, any string can be passed.
client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="sk-proxy-your-key"
)

response = client.chat.completions.create(
    model="ag/gemini-3.8-flash:high",
    messages=[{"role": "user", "content": "Hello from OpenAI Python SDK!"}],
    stream=True
)

for chunk in response:
    content = chunk.choices[0].delta.content or ""
    print(content, end="", flush=True)
print()
```

### Using with OpenCode (`opencode.json`)

To route OpenCode requests through LLMProxy, configure a provider in your `opencode.json` (e.g. `~/.config/opencode/opencode.json`). Make sure to specify `"package": "@opencode/ai/providers/openai-compatible"`:

```json
{
  "providers": {
    "llmproxy": {
      "name": "LLMProxy",
      "settings": {
        "baseURL": "http://localhost:8000/v1",
        "apiKey": "sk-proxy-your-key"
      },
      "models": {
        "ag/gemini-3.8-flash": {
          "limit": {
            "context": 512000
          }
        }
      },
      "package": "@opencode/ai/providers/openai-compatible"
    }
  }
}
```

Then run OpenCode with:
```bash
opencode run -m llmproxy/ag/gemini-3.8-flash:high "Explain quantum computing briefly."
```

---

## Troubleshooting & Common User Pitfalls

1. **HTTP 401 Unauthorized (`missing_api_key` or `invalid_api_key`)**:
   - Cause: You have created one or more local API keys in LLMProxy, but your client is sending requests without the `Authorization: Bearer <key>` header or with an invalid key.
   - Fix: Check the **Overview** tab in LLMProxy to copy your active key secret, or pass `x-api-key: <key>`. If you delete all keys, the endpoint reverts to open mode.

2. **HTTP 429 Rate Limit Cooldown (`accounts_rate_limited`)**:
   - Cause: All connected accounts for an upstream provider have hit their rate limits and are in cooldown quarantine.
   - Fix: Click **Edit** on the provider card, go to the **Accounts & Pool** tab, and click **Reset** on any account in cooldown, or add additional accounts to the pool.

3. **HTTP 404 Model Not Found**:
   - Cause: The requested model ID does not exist in any active provider or custom load balancing rule.
   - Fix: Check `GET /v1/models` to verify available models. Ensure the corresponding provider plugin is toggled on, or configure a virtual model in the **Load Balancing Rules** tab.

4. **Dropdown Menus & Search**:
   - Every select menu in the dashboard is an accessible searchable dropdown. Type to filter options and press Enter or click to select.
