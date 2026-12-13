"""Tests for health-aware custom rule target selection."""

from __future__ import annotations

import time

import pytest

from llmproxy.core.manager import plugin_manager
from llmproxy.schemas import Account, LoadBalancingRule


@pytest.fixture(autouse=True)
def setup_rule_health_env():
    original_accounts = dict(plugin_manager.accounts)
    original_rules = dict(plugin_manager.rules)

    plugin_manager.discover_and_load_all()
    plugin_manager.accounts.clear()
    plugin_manager.rules.clear()
    plugin_manager.update_plugin_config(
        "anthropic_proxy", enabled=True, variables={"api_key": "test-key"}
    )
    plugin_manager.update_plugin_config(
        "codex", enabled=True, variables={"api_key": "test-key"}
    )
    yield
    plugin_manager.accounts = original_accounts
    plugin_manager.rules = original_rules
    plugin_manager._save_accounts()


def _rule(*targets):
    return LoadBalancingRule(
        id="rule_health_test",
        model_id="alias-test",
        name="alias test",
        strategy="fallback",
        targets=list(targets),
    )


def _account(account_id, provider_id, *, cooling=False):
    acc = Account(
        id=account_id,
        provider_id=provider_id,
        name=account_id,
        api_key="test-key",
    )
    if cooling:
        acc.rate_limited_until = time.time() + 300
    plugin_manager.accounts[account_id] = acc
    return acc


def test_fallback_skips_target_with_all_accounts_cooling():
    plugin_manager.rules["rule_health_test"] = _rule(
        "ap/claude-sonnet-5-5", "cx/gpt-6-luna"
    )
    _account("acc_ap", "anthropic_proxy", cooling=True)
    _account("acc_cx", "codex")

    target = plugin_manager.select_rule_target(
        plugin_manager.rules["rule_health_test"]
    )
    assert target == "cx/gpt-6-luna"


def test_fallback_prefers_first_target_when_all_healthy():
    plugin_manager.rules["rule_health_test"] = _rule(
        "ap/claude-sonnet-5-5", "cx/gpt-6-luna"
    )
    _account("acc_ap", "anthropic_proxy")
    _account("acc_cx", "codex")

    target = plugin_manager.select_rule_target(
        plugin_manager.rules["rule_health_test"]
    )
    assert target == "ap/claude-sonnet-5-5"


def test_provider_without_accounts_is_routable():
    """A plugin with no accounts uses the synthetic default and stays routable."""
    plugin_manager.rules["rule_health_test"] = _rule(
        "ap/claude-sonnet-5-5", "cx/gpt-6-luna"
    )
    _account("acc_cx", "codex", cooling=True)
    # anthropic_proxy intentionally has no accounts.

    target = plugin_manager.select_rule_target(
        plugin_manager.rules["rule_health_test"]
    )
    assert target == "ap/claude-sonnet-5-5"


def test_all_targets_unavailable_keeps_primary_target():
    plugin_manager.rules["rule_health_test"] = _rule(
        "ap/claude-sonnet-5-5", "cx/gpt-6-luna"
    )
    _account("acc_ap", "anthropic_proxy", cooling=True)
    _account("acc_cx", "codex", cooling=True)

    target = plugin_manager.select_rule_target(
        plugin_manager.rules["rule_health_test"]
    )
    assert target == "ap/claude-sonnet-5-5"


def test_unresolvable_target_is_skipped():
    plugin_manager.rules["rule_health_test"] = _rule(
        "no/such-model", "cx/gpt-6-luna"
    )
    _account("acc_cx", "codex")

    target = plugin_manager.select_rule_target(
        plugin_manager.rules["rule_health_test"]
    )
    assert target == "cx/gpt-6-luna"
