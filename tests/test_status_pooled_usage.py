"""Tests for the pooled usage/tier view backing the redesigned Status tab.

Accounts are grouped by provider *and* subscription tier in the dashboard, so the
backend must report the real plan for each account instead of the stale
``currentTier`` value that Antigravity keeps on every login.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx
import pytest

from llmproxy.schemas import Account

TEMPLATES = Path(__file__).resolve().parent.parent / "templates"


def _load_antigravity_module():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "test_antigravity_template", TEMPLATES / "antigravity.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _antigravity_account(**extra):
    config = {
        "refresh_token": "refresh-token",
        "project_id": "test-project",
        "email": "user@example.com",
        "tier": "free-tier",
        "expires_at": 9999999999,
    }
    config.update(extra)
    return Account(
        id="acc_google_test",
        provider_id="antigravity",
        name="Google (user@example.com)",
        api_key="access-token",
        base_url="https://daily-cloudcode-pa.googleapis.com",
        extra_config=config,
    )


def _install_httpx_post(monkeypatch, handler):
    calls: list[str] = []

    async def fake_post(self, url, headers=None, json=None):
        calls.append(url)
        return handler(url)

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)
    return calls


def test_antigravity_quota_uses_paid_tier_when_current_tier_is_free(monkeypatch):
    def handler(url: str):
        if url.endswith("retrieveUserQuotaSummary"):
            return httpx.Response(
                200,
                json={"groups": [{"displayName": "Gemini Models", "buckets": []}]},
            )
        if url.endswith("loadCodeAssist"):
            return httpx.Response(
                200,
                json={
                    "currentTier": {"id": "free-tier", "name": "Antigravity"},
                    "paidTier": {"id": "g1-pro-tier", "name": "Google AI Pro"},
                },
            )
        raise AssertionError(f"unexpected URL {url}")

    calls = _install_httpx_post(monkeypatch, handler)
    from llmproxy.dashboard.router import fetch_antigravity_quota

    account = _antigravity_account()
    result = asyncio.run(fetch_antigravity_quota(account))

    assert result["tier"] == "g1-pro-tier"
    assert result["tier_name"] == "Google AI Pro"
    assert account.extra_config["tier"] == "g1-pro-tier"
    assert account.extra_config["tier_name"] == "Google AI Pro"
    assert account.extra_config["tier_checked_at"] > 0
    assert any(url.endswith("loadCodeAssist") for url in calls)


def test_antigravity_quota_keeps_free_tier_when_no_paid_tier(monkeypatch):
    def handler(url: str):
        if url.endswith("retrieveUserQuotaSummary"):
            return httpx.Response(200, json={"groups": []})
        if url.endswith("loadCodeAssist"):
            return httpx.Response(
                200, json={"currentTier": {"id": "free-tier", "name": "Antigravity"}}
            )
        raise AssertionError(f"unexpected URL {url}")

    _install_httpx_post(monkeypatch, handler)
    from llmproxy.dashboard.router import fetch_antigravity_quota

    account = _antigravity_account(tier="", tier_name="")
    result = asyncio.run(fetch_antigravity_quota(account))

    assert result["tier"] == "free-tier"
    assert account.extra_config["tier"] == "free-tier"


def test_antigravity_quota_reuses_cached_tier(monkeypatch):
    import time

    def handler(url: str):
        if url.endswith("retrieveUserQuotaSummary"):
            return httpx.Response(200, json={"groups": []})
        raise AssertionError("loadCodeAssist should not be called for a cached tier")

    calls = _install_httpx_post(monkeypatch, handler)
    from llmproxy.dashboard.router import fetch_antigravity_quota

    account = _antigravity_account(
        tier="g1-pro-tier",
        tier_name="Google AI Pro",
        tier_checked_at=time.time(),
    )
    result = asyncio.run(fetch_antigravity_quota(account))

    assert result["tier"] == "g1-pro-tier"
    assert not any(url.endswith("loadCodeAssist") for url in calls)


def test_antigravity_status_exposes_tier_and_tier_name(monkeypatch):
    from llmproxy.dashboard import router as dashboard_router
    from llmproxy.core.manager import plugin_manager

    account = _antigravity_account(
        tier="g1-pro-tier",
        tier_name="Google AI Pro",
        tier_checked_at=10**10,
    )

    async def fake_quota(acc):
        return {"account_id": acc.id, "tier": acc.extra_config.get("tier"), "groups": []}

    monkeypatch.setattr(dashboard_router, "fetch_antigravity_quota", fake_quota)
    monkeypatch.setattr(
        plugin_manager, "get_accounts", lambda: [account]
    )

    payload = asyncio.run(dashboard_router.get_antigravity_all_status())
    item = payload["accounts"][0]
    assert item["account_id"] == "acc_google_test"
    assert item["tier"] == "g1-pro-tier"
    assert item["tier_name"] == "Google AI Pro"


def test_provider_usage_status_payload_includes_provider_id(monkeypatch):
    from llmproxy.core.manager import plugin_manager
    from llmproxy.dashboard import router as dashboard_router

    account = Account(
        id="acc_groq",
        provider_id="groqcloud",
        name="Groq",
        api_key="live-key",
        extra_config={
            "usage_limits": {
                "checked_at": 10**10,
                "source": "response-headers",
                "groups": [
                    {
                        "displayName": "Rate limits",
                        "buckets": [
                            {
                                "bucketId": "requests",
                                "displayName": "Requests",
                                "usedPercent": 5.0,
                                "remainingFraction": 0.95,
                            }
                        ],
                    }
                ],
            }
        },
    )

    class _Plugin:
        class metadata:  # noqa: N801 - mirror BasePlugin metadata attribute
            supports_usage_meter = True

    monkeypatch.setattr(plugin_manager, "get_accounts", lambda: [account])
    monkeypatch.setattr(plugin_manager, "get_plugin", lambda pid: _Plugin())

    payload = asyncio.run(dashboard_router.get_provider_usage_status())
    assert payload["accounts"][0]["provider_id"] == "groqcloud"
    assert payload["accounts"][0]["quota"]["groups"][0]["buckets"][0]["usedPercent"] == 5.0


# =========================================================================
# Dashboard wiring: tier-grouped pools + graph view
# =========================================================================

ROOT = Path(__file__).resolve().parent.parent


def _frontend_files():
    app_js = (ROOT / "llmproxy" / "static" / "app.js").read_text(encoding="utf-8")
    index_html = (ROOT / "llmproxy" / "static" / "index.html").read_text(encoding="utf-8")
    style_css = (ROOT / "llmproxy" / "static" / "style.css").read_text(encoding="utf-8")
    return app_js, index_html, style_css


def test_status_view_groups_pools_by_provider_and_tier():
    app_js, _, _ = _frontend_files()

    assert "function buildUsagePools(" in app_js
    assert "function resolveAccountTier(" in app_js
    # One pool per provider+tier combination, never per account.
    assert "const key = `${acc.provider_id}::${tier.key}`" in app_js
    # Tier labels separate plans (e.g. Google AI Pro vs Free).
    assert '"g1-pro-tier": "Google AI Pro"' in app_js
    assert 'isFree ? "Free" : "Paid"' in app_js
    # Combined remaining capacity is the mean across pooled accounts.
    assert "fractions.reduce((sum, value) => sum + value, 0) / entry.fractions.length" in app_js
    # Pools with no usable account are hidden; errored accounts stay in the roster.
    assert "filter((pool) => pool.hasRenderable)" in app_js
    assert "acc.tier || q.tier || extra.tier" in app_js


def test_status_tab_has_graph_view_with_provider_filtering():
    app_js, index_html, style_css = _frontend_files()

    assert 'id="status-view-overview"' in index_html
    assert 'id="status-view-graph"' in index_html
    assert 'id="btn-status-view-graph"' in index_html
    assert 'id="graph-provider-filters"' in index_html
    assert 'id="graph-series-tabs"' in index_html
    assert 'id="graph-range-tabs"' in index_html
    assert 'id="graph-timeseries-container"' in index_html
    assert "Remaining % Over Date" in index_html

    assert "function setStatusView(" in app_js
    assert "function renderGraphTimeseries(" in app_js
    assert "function renderGraphProviderFilters(" in app_js
    assert "function isPercentageUsagePool(" in app_js
    assert "/api/usage/history" in app_js
    assert "state.graphProviders" in app_js
    # Remaining %: 100 - used, so 0% means fully used.
    assert "y: 100 - Math.min(100, Math.max(0, Number(pt.used_percent ?? 0)))" in app_js
    assert "y: 100 - Math.min(100, Math.max(0, Number(w.usedPercent ?? 0)))" in app_js
    assert '"Remaining %"' in app_js
    assert '"Date"' in app_js
    assert ".status-view-switcher" in style_css
    assert ".graph-svg" in style_css
    assert ".pool-tier-badge" in style_css


def test_is_percentage_usage_pool_excludes_unmetered_and_credit_pools():
    from llmproxy.core.usage import is_percentage_usage_pool

    assert is_percentage_usage_pool(
        {
            "id": "antigravity::g1-pro-tier",
            "used_percent": 12.5,
            "windows": [{"id": "w", "label": "Weekly", "usedPercent": 12.5}],
            "credits": None,
            "balances": [],
        }
    ) is True

    # OpenRouter paid tier reports dollar credits -> excluded
    assert is_percentage_usage_pool(
        {
            "id": "openrouter::paid",
            "used_percent": 0.0,
            "windows": [{"id": "openrouter_free_daily", "label": "Free Daily", "usedPercent": 0.0}],
            "credits": 7.5,
            "balances": [],
        }
    ) is False

    # NanoGPT reports dollar balance without percentage windows -> excluded
    assert is_percentage_usage_pool(
        {
            "id": "nanogpt::standard",
            "used_percent": None,
            "windows": [],
            "credits": None,
            "balances": [{"label": "available balance", "value": 4.75}],
        }
    ) is False

    # Unmetered / summary-only pool -> excluded
    assert is_percentage_usage_pool(
        {
            "id": "gemini::standard",
            "used_percent": None,
            "windows": [],
            "credits": None,
            "balances": [],
        }
    ) is False


def test_usage_history_records_percentage_pools_and_filters_by_provider_and_range(
    tmp_path, monkeypatch
):
    from fastapi.testclient import TestClient
    from llmproxy.core.manager import PluginManager
    from llmproxy.dashboard import router as dashboard_router
    from llmproxy.main import app

    pm = PluginManager(plugins_dir=tmp_path / "plugins", data_dir=tmp_path / "data")
    monkeypatch.setattr(dashboard_router, "plugin_manager", pm)

    pools = [
        {
            "id": "antigravity::g1-pro-tier",
            "provider_id": "antigravity",
            "provider_name": "Google Antigravity",
            "tier": "g1-pro-tier",
            "tier_label": "Google AI Pro",
            "paid": True,
            "account_count": 5,
            "used_percent": 15.0,
            "credits": None,
            "balances": [],
            "windows": [
                {"id": "gemini-weekly", "label": "Weekly Limit", "group": "Gemini", "usedPercent": 20.0},
                {"id": "gemini-5h", "label": "5h Limit", "group": "Gemini", "usedPercent": 10.0},
            ],
        },
        {
            "id": "openrouter::paid",
            "provider_id": "openrouter",
            "provider_name": "OpenRouter",
            "tier": "paid",
            "tier_label": "Paid",
            "paid": True,
            "account_count": 1,
            "used_percent": 0.0,
            "credits": 5.5,
            "balances": [],
            "windows": [{"id": "openrouter_free_daily", "label": "Free Daily", "group": "OR", "usedPercent": 0.0}],
        },
        {
            "id": "nanogpt::standard",
            "provider_id": "nanogpt",
            "provider_name": "NanoGPT",
            "tier": "standard",
            "tier_label": "Standard",
            "paid": False,
            "account_count": 1,
            "used_percent": None,
            "credits": None,
            "balances": [{"label": "available balance", "value": 4.75}],
            "windows": [],
        },
    ]

    import time as _time

    now = _time.time()
    # Two points: 10 days ago and 10 minutes ago
    assert pm.record_usage_pools(pools, timestamp=now - 10 * 86400) == 1
    pools[0]["used_percent"] = 45.0
    pools[0]["windows"][0]["usedPercent"] = 60.0
    assert pm.record_usage_pools(pools, timestamp=now - 600) == 1

    # Credit-only and balance-only pools must never appear in usage_history.
    assert list(pm.usage_history.keys()) == ["antigravity::g1-pro-tier"]
    pm._flush_usage_history()
    assert (tmp_path / "data" / "usage_history.json").exists()

    with TestClient(app, headers={"X-Admin-Token": "test-admin-token"}) as client:
        all_resp = client.get("/api/usage/history", params={"range": "all"})
        assert all_resp.status_code == 200
        body = all_resp.json()
        assert [p["id"] for p in body["providers"]] == ["antigravity"]
        assert len(body["series"]) == 1
        pts = body["series"][0]["points"]
        assert [pt["used_percent"] for pt in pts] == [15.0, 45.0]

        # 24h window drops the 10-day-old point and keeps the 10-minute-old point.
        recent_resp = client.get("/api/usage/history", params={"range": "24h"})
        assert recent_resp.status_code == 200
        recent_pts = recent_resp.json()["series"][0]["points"]
        assert [pt["used_percent"] for pt in recent_pts] == [45.0]

        # Filtering to an unrelated provider returns no series while keeping provider filter options.
        filtered_resp = client.get("/api/usage/history", params={"range": "all", "providers": "codex"})
        assert filtered_resp.status_code == 200
        assert filtered_resp.json()["series"] == []
        assert [p["id"] for p in filtered_resp.json()["providers"]] == ["antigravity"]


def test_usage_history_endpoint_uses_single_pass_and_invalidates_cache(tmp_path, monkeypatch):
    import json
    import time as _time
    from pathlib import Path
    from fastapi.testclient import TestClient
    from llmproxy.core.manager import PluginManager
    from llmproxy.dashboard import router as dashboard_router
    from llmproxy.main import app

    pm = PluginManager(plugins_dir=tmp_path / "plugins", data_dir=tmp_path / "data")
    monkeypatch.setattr(dashboard_router, "plugin_manager", pm)
    dashboard_router._usage_history_cache.clear()

    pools = [
        {
            "id": "antigravity::g1-pro-tier",
            "provider_id": "antigravity",
            "provider_name": "Google Antigravity",
            "tier": "g1-pro-tier",
            "tier_label": "Google AI Pro",
            "paid": True,
            "account_count": 1,
            "used_percent": 10.0,
            "credits": None,
            "balances": [],
            "windows": [{"id": "w1", "label": "5h Limit", "group": "Gemini", "usedPercent": 10.0}],
        }
    ]
    now = _time.time()
    assert pm.record_usage_pools(pools, timestamp=now - 120) == 1
    assert pm._usage_history_version == 1

    # Flush uses compact JSON without indentation bloat.
    pm._flush_usage_history()
    saved_text = (tmp_path / "data" / "usage_history.json").read_text(encoding="utf-8")
    assert "\n" not in saved_text
    assert json.loads(saved_text)["antigravity::g1-pro-tier"]["points"][0]["u"] == 10.0

    # Spy on get_usage_history to confirm single pass + cache hit.
    calls = []
    orig_get = pm.get_usage_history

    def counting_get(*args, **kwargs):
        calls.append((args, kwargs))
        return orig_get(*args, **kwargs)

    monkeypatch.setattr(pm, "get_usage_history", counting_get)

    with TestClient(app, headers={"X-Admin-Token": "test-admin-token"}) as client:
        r1 = client.get("/api/usage/history", params={"range": "all"})
        assert r1.status_code == 200
        assert r1.headers["content-type"].startswith("application/json")
        assert len(calls) == 1
        assert [pt["used_percent"] for pt in r1.json()["series"][0]["points"]] == [10.0]

        # Repeat request hits cache without calling get_usage_history again.
        r2 = client.get("/api/usage/history", params={"range": "all"})
        assert r2.status_code == 200
        assert len(calls) == 1

        # New point bumps _usage_history_version and invalidates the cache.
        pools[0]["used_percent"] = 25.0
        assert pm.record_usage_pools(pools, timestamp=now - 60) == 1
        assert pm._usage_history_version == 2
        r3 = client.get("/api/usage/history", params={"range": "all"})
        assert r3.status_code == 200
        assert len(calls) == 2
        assert [pt["used_percent"] for pt in r3.json()["series"][0]["points"]] == [10.0, 25.0]

        # Plugin config change invalidates cache immediately.
        pm.configs["antigravity"] = {"enabled": False}
        r4 = client.get("/api/usage/history", params={"range": "all"})
        assert r4.status_code == 200
        assert len(calls) == 3
        assert r4.json()["series"] == []

    # Verify docker-compose enables init to reap orphaned healthcheck subprocesses.
    compose_text = Path("docker-compose.yml").read_text(encoding="utf-8")
    assert "init: true" in compose_text
