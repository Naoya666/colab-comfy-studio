"""Native ComfyUI offline workspace management routes (overview, workflows/plugins actions, cache/orphan cleanup)."""
from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, Body, Depends, Query, Request

from .common import APIError, admin, current_user, ok
from .gpu import native_workspace, native_workspace_rules
from .native_route_helpers import _optional_account_id, _require_bool

router = APIRouter()


@router.get("/workspace/overview")
async def workspace_overview(
    request: Request,
    refresh: bool = False,
    keep_history: int = Query(
        default=native_workspace_rules.DEFAULT_KEEP_HISTORY, ge=1, le=native_workspace_rules.MAX_HISTORY_ENTRIES
    ),
    account_id: str | None = Query(default=None),
    user=Depends(current_user),
):
    admin(user)
    if account_id is not None and (not account_id.strip() or len(account_id) > 128):
        raise APIError("WORKSPACE_INVALID_INPUT", "account_id 格式无效", 422)
    data = await asyncio.to_thread(
        native_workspace.get_workspace_overview,
        request.app.state.repo,
        user["id"],
        refresh=refresh,
        keep_history=keep_history,
        account_id=account_id,
    )
    response = ok(data, request)
    response.headers["Cache-Control"] = "no-store"
    return response


@router.post("/workspace/workflows/action")
async def workspace_workflows_action(body: dict, request: Request, user=Depends(current_user)):
    admin(user)
    if not isinstance(body, dict):
        raise APIError("WORKSPACE_INVALID_INPUT", "请求体格式无效", 422)
    unknown = set(body) - {"action", "items", "overwrite", "trash_legacy", "also_plugins", "account_id"}
    if unknown:
        raise APIError("WORKSPACE_INVALID_INPUT", "包含不支持的参数字段", 422)
    overwrite = _require_bool(body, "overwrite", False)
    trash_legacy = _require_bool(body, "trash_legacy", False)
    also_plugins = body.get("also_plugins")
    if isinstance(also_plugins, dict) and "force_in_use" in also_plugins and type(also_plugins["force_in_use"]) is not bool:
        raise APIError("WORKSPACE_INVALID_INPUT", "also_plugins.force_in_use 必须为布尔值", 422)
    action_kwargs: dict[str, Any] = {
        "action": str(body.get("action") or ""),
        "items": body.get("items") or [],
        "overwrite": overwrite,
        "also_plugins": also_plugins,
        "account_id": _optional_account_id(body),
    }
    if "trash_legacy" in body:
        action_kwargs["trash_legacy"] = trash_legacy
    result = await asyncio.to_thread(
        native_workspace.apply_workflow_action,
        request.app.state.repo,
        user["id"],
        **action_kwargs,
    )
    return ok(result, request)


@router.post("/workspace/plugins/action")
async def workspace_plugins_action(body: dict, request: Request, user=Depends(current_user)):
    admin(user)
    if not isinstance(body, dict):
        raise APIError("WORKSPACE_INVALID_INPUT", "请求体格式无效", 422)
    unknown = set(body) - {"action", "paths", "force_in_use", "account_id"}
    if unknown:
        raise APIError("WORKSPACE_INVALID_INPUT", "包含不支持的参数字段", 422)
    if not isinstance(body.get("paths"), list):
        raise APIError("WORKSPACE_INVALID_INPUT", "paths 必须为数组", 422)
    force_in_use = _require_bool(body, "force_in_use", False)
    result = await asyncio.to_thread(
        native_workspace.apply_plugin_action,
        request.app.state.repo,
        user["id"],
        action=str(body.get("action") or ""),
        paths=body["paths"],
        force_in_use=force_in_use,
        account_id=_optional_account_id(body),
    )
    return ok(result, request)


@router.post("/workspace/plugins/rollback")
async def workspace_plugins_rollback(body: dict, request: Request, user=Depends(current_user)):
    admin(user)
    if not isinstance(body, dict) or not (set(body) - {"account_id"}) == {"generation"}:
        raise APIError("WORKSPACE_INVALID_INPUT", "必须提供 generation", 422)
    result = await asyncio.to_thread(
        native_workspace.rollback_plugins,
        request.app.state.repo,
        user["id"],
        generation=str(body.get("generation") or ""),
        account_id=_optional_account_id(body),
    )
    return ok(result, request)


@router.delete("/workspace/env-cache")
async def workspace_delete_env_cache(
    request: Request,
    all_caches: bool = Query(default=False, alias="all"),
    keys_query: list[str] | None = Query(default=None, alias="key"),
    account_id: str | None = Query(default=None),
    body: dict | None = Body(default=None),
    user=Depends(current_user),
):
    admin(user)
    keys = list(keys_query or [])
    delete_all = bool(all_caches)
    acct = account_id
    if acct is not None and (not acct.strip() or len(acct) > 128):
        raise APIError("WORKSPACE_INVALID_INPUT", "account_id 格式无效", 422)
    if body is not None:
        if not isinstance(body, dict):
            raise APIError("WORKSPACE_INVALID_INPUT", "请求体格式无效", 422)
        unknown = set(body) - {"keys", "all", "account_id"}
        if unknown:
            raise APIError("WORKSPACE_INVALID_INPUT", "包含不支持的参数字段", 422)
        if "keys" in body:
            if not isinstance(body["keys"], list):
                raise APIError("WORKSPACE_INVALID_INPUT", "keys 必须为数组", 422)
            keys.extend(body["keys"])
        if "all" in body:
            delete_all = _require_bool(body, "all", False) or delete_all
        body_acct = _optional_account_id(body)
        if body_acct is not None:
            acct = body_acct
    result = await asyncio.to_thread(
        native_workspace.delete_env_caches,
        request.app.state.repo,
        user["id"],
        keys=keys,
        delete_all=delete_all,
        account_id=acct,
    )
    return ok(result, request)


@router.post("/workspace/orphan-objects/cleanup")
async def workspace_cleanup_orphans(body: dict, request: Request, user=Depends(current_user)):
    admin(user)
    if not isinstance(body, dict):
        raise APIError("WORKSPACE_INVALID_INPUT", "请求体格式无效", 422)
    unknown = set(body) - {"keep_history", "dry_run", "account_id"}
    if unknown:
        raise APIError("WORKSPACE_INVALID_INPUT", "包含不支持的参数字段", 422)
    keep_history = body.get("keep_history", native_workspace_rules.DEFAULT_KEEP_HISTORY)
    dry_run = _require_bool(body, "dry_run", False)
    result = await asyncio.to_thread(
        native_workspace.cleanup_orphan_objects,
        request.app.state.repo,
        user["id"],
        keep_history=keep_history,
        dry_run=dry_run,
        account_id=_optional_account_id(body),
    )
    return ok(result, request)
