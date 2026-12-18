"""Authenticated HTTP routes for Google Drive client-side encryption configuration and key lifecycle.

Specification: ``docs/specs/DRIVE_CLIENT_SIDE_ENCRYPTION.md`` (§4.1, §4.3, §9.2).

Security invariants:
- All responses carry ``Cache-Control: no-store`` and ``Pragma: no-cache``.
- All key lifecycle and configuration mutations enforce admin role + recent interactive
  re-authentication (``require_recent_reauth``) + global CSRF origin checks.
- Request bodies and raw key materials are never logged or reflected in error messages.
"""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from .common import APIError, admin, current_user, get_store, ok, require_recent_reauth
from .gpu import drive_encryption_config
from .gpu.repository import Repository
from .oidc import is_oidc_configured, is_password_login_enabled
from .studio_sessions import inspect_request_reauth

router = APIRouter(prefix="/api/drive/encryption", tags=["drive-encryption"])


def _no_store(data, request: Request, *, status: int = 200) -> JSONResponse:
    response = ok(data, request, status=status)
    response.headers["Cache-Control"] = "no-store"
    response.headers["Pragma"] = "no-cache"
    return response


def _require_json_object(body: object) -> dict:
    if not isinstance(body, dict):
        raise APIError("VALIDATION_ERROR", "请求体必须为 JSON 对象", 422)
    return body


def _reauth_summary(request: Request, store) -> dict:
    info = inspect_request_reauth(
        store,
        request.headers.get("Authorization", ""),
        cookie_token=request.cookies.get("studio_session", ""),
        allow_cookie=request.method in {"GET", "HEAD"},
    )
    return {
        **info,
        "password_enabled": is_password_login_enabled(),
        "oidc_enabled": is_oidc_configured(),
    }


@router.get("/status")
async def drive_encryption_status(
    request: Request,
    account_id: str | None = None,
    subdir: str | None = None,
    user=Depends(current_user),
    st=Depends(get_store),
):
    repo = Repository(st)
    data = await asyncio.to_thread(
        drive_encryption_config.get_encryption_status,
        repo,
        user["id"],
        account_id=account_id,
        subdir=subdir,
    )
    data["reauth"] = _reauth_summary(request, st)
    return _no_store(data, request)


@router.post("/keys/generate")
async def drive_encryption_generate_key(
    request: Request,
    body: dict | None = None,
    user=Depends(current_user),
    st=Depends(get_store),
):
    admin(user)
    require_recent_reauth(request, user)
    payload = _require_json_object({} if body is None else body)
    replace_pending = payload.get("replace_pending", False)
    if not isinstance(replace_pending, bool):
        raise APIError("VALIDATION_ERROR", "replace_pending 必须为布尔值", 422)

    repo = Repository(st)
    data = await asyncio.to_thread(
        drive_encryption_config.generate_encryption_key,
        repo,
        user["id"],
        account_id=payload.get("account_id"),
        subdir=payload.get("subdir"),
        replace_pending=replace_pending,
    )
    return _no_store(data, request, status=201)


@router.post("/keys/discard-pending")
async def drive_encryption_discard_pending_key(
    request: Request,
    body: dict | None = None,
    user=Depends(current_user),
    st=Depends(get_store),
):
    admin(user)
    require_recent_reauth(request, user)
    payload = _require_json_object({} if body is None else body)
    key_id = payload.get("key_id")
    if key_id is not None and not isinstance(key_id, str):
        raise APIError("VALIDATION_ERROR", "key_id 必须为字符串", 422)

    repo = Repository(st)
    data = await asyncio.to_thread(
        drive_encryption_config.discard_pending_encryption_key,
        repo,
        user["id"],
        account_id=payload.get("account_id"),
        subdir=payload.get("subdir"),
        key_id=key_id,
    )
    return _no_store(data, request)


@router.post("/keys/import")
async def drive_encryption_import_key(
    body: dict,
    request: Request,
    user=Depends(current_user),
    st=Depends(get_store),
):
    admin(user)
    require_recent_reauth(request, user)
    payload = _require_json_object(body)
    backup_content = payload.get("backup_content")
    if not isinstance(backup_content, str):
        raise APIError("INVALID_KEY_FILE", "backup_content 必须为 UTF-8 JSON 字符串", 422)

    repo = Repository(st)
    data = await asyncio.to_thread(
        drive_encryption_config.import_encryption_key,
        repo,
        user["id"],
        backup_content=backup_content,
        account_id=payload.get("account_id"),
        subdir=payload.get("subdir"),
    )
    return _no_store(data, request)


@router.post("/keys/confirm-backup")
async def drive_encryption_confirm_backup(
    body: dict,
    request: Request,
    user=Depends(current_user),
    st=Depends(get_store),
):
    admin(user)
    require_recent_reauth(request, user)
    payload = _require_json_object(body)
    key_id = payload.get("key_id")
    backup_content = payload.get("backup_content")
    if not isinstance(key_id, str) or not key_id.strip():
        raise APIError("VALIDATION_ERROR", "key_id 不能为空", 422)
    if not isinstance(backup_content, str):
        raise APIError("INVALID_KEY_FILE", "backup_content 必须为 UTF-8 JSON 字符串", 422)

    repo = Repository(st)
    data = await asyncio.to_thread(
        drive_encryption_config.confirm_encryption_key_backup,
        repo,
        user["id"],
        key_id=key_id,
        backup_content=backup_content,
        account_id=payload.get("account_id"),
        subdir=payload.get("subdir"),
    )
    return _no_store(data, request)


@router.patch("/config")
async def drive_encryption_update_config(
    body: dict,
    request: Request,
    user=Depends(current_user),
    st=Depends(get_store),
):
    admin(user)
    require_recent_reauth(request, user)
    payload = _require_json_object(body)
    if "expected_policy_version" not in payload:
        raise APIError("VALIDATION_ERROR", "缺少 expected_policy_version 字段", 422)

    kwargs: dict = {
        "expected_policy_version": payload.get("expected_policy_version"),
        "confirmed": payload.get("confirmed") is True,
        "account_id": payload.get("account_id"),
        "subdir": payload.get("subdir"),
    }
    if "enabled" in payload:
        kwargs["enabled"] = payload.get("enabled")
    if "input_sync_policy" in payload:
        kwargs["input_sync_policy"] = payload.get("input_sync_policy")
    if "active_key_id" in payload:
        kwargs["active_key_id"] = payload.get("active_key_id")

    repo = Repository(st)
    data = await asyncio.to_thread(
        drive_encryption_config.update_encryption_config,
        repo,
        user["id"],
        **kwargs,
    )
    data["reauth"] = _reauth_summary(request, st)
    return _no_store(data, request)
