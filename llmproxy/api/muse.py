"""Muse Code 1.5.1 compatibility surface.

Muse Code (``--provider meta`` with ``endpoint_transport.base_url`` and
``auth: "bearer"``) strips any trailing ``/v1`` when fetching the model catalog
and calls ``GET /muse-code/models``. For inference it calls ``POST /responses``
when ``base_url`` has no ``/v1`` suffix, or ``POST /v1/responses`` when it does,
sending native Meta model IDs such as ``muse-ember-1.1``.

OpenCode Go exposes an OpenAI-compatible API without ``/muse-code/models``, so
pointing Muse Code directly at OpenCode Go returns HTTP 404. This router serves
``GET /muse-code/models`` from active LLMProxy models and forwards root-level
``POST /responses`` and ``GET /responses/{response_id}`` through the shared
Responses API handler in :mod:`llmproxy.api.router`.
"""

from __future__ import annotations

from typing import List

from fastapi import APIRouter, Request

from llmproxy.api.router import (
    _authenticate_local_api_key,
    _model_card,
    _rule_model_card,
    create_response,
    get_response,
)
from llmproxy.core.manager import plugin_manager
from llmproxy.schemas import ModelCard, ModelListResponse, ResponsesRequest

router = APIRouter()


def _is_muse_model_id(model_id: str) -> bool:
    return "muse" in (model_id or "").lower()


def _muse_alias_cards(active_models: list, seen: set[str]) -> List[ModelCard]:
    """Build unprefixed ``upstream_model`` alias cards for active Muse models.

    Prefers ``opencode_go`` when multiple active providers expose the same
    upstream Muse model ID so ``muse --provider meta --model muse-ember-1.1``
    targets OpenCode Go by default.
    """
    ordered = sorted(
        active_models,
        key=lambda item: (0 if item[1].metadata.id == "opencode_go" else 1),
    )
    aliases: List[ModelCard] = []
    for model_config, plugin in ordered:
        upstream = (getattr(model_config, "upstream_model", None) or "").strip()
        if not upstream or not _is_muse_model_id(upstream) or upstream in seen:
            continue
        card = _model_card(model_config, plugin.metadata.id, plugin)
        aliases.append(card.model_copy(update={"id": upstream}))
        seen.add(upstream)
    return aliases


@router.get("/muse-code/models", response_model=ModelListResponse)
async def list_muse_code_models(http_request: Request):
    """Serve the model catalog expected by Muse Code 1.5.1 (``GET /muse-code/models``)."""
    _authenticate_local_api_key(http_request)

    cards: List[ModelCard] = []
    seen: set[str] = set()
    active_models = plugin_manager.get_all_active_models()

    for rule in plugin_manager.get_load_balancing_rules():
        if rule.enabled and rule.model_id not in seen:
            cards.append(_rule_model_card(rule, active_models))
            seen.add(rule.model_id)

    for model_config, plugin in active_models:
        if model_config.id not in seen:
            cards.append(_model_card(model_config, plugin.metadata.id, plugin))
            seen.add(model_config.id)

    cards.extend(_muse_alias_cards(active_models, seen))
    return ModelListResponse(data=cards)


@router.post("/responses")
async def muse_create_response(request: ResponsesRequest, http_request: Request):
    """Root-level ``POST /responses`` alias for Muse Code clients without ``/v1``."""
    return await create_response(request, http_request)


@router.get("/responses/{response_id}")
async def muse_get_response(response_id: str, http_request: Request):
    """Root-level ``GET /responses/{response_id}`` alias matching ``POST /responses``."""
    return await get_response(response_id, http_request)
