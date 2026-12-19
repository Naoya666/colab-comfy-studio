"""Authenticated HTTP routes for Google Drive client-side encryption configuration, keys, and migration.

Specification: ``docs/specs/DRIVE_CLIENT_SIDE_ENCRYPTION.md`` (§4.1, §4.3, §6, §9.2).

Security invariants:
- All responses carry ``Cache-Control: no-store`` and ``Pragma: no-cache``.
- All key lifecycle, configuration mutations, and plaintext decrypt rollbacks enforce
  admin role + recent interactive re-authentication (``require_recent_reauth``) + global CSRF checks.
- Request bodies, raw key materials, and ``upload_session_ref`` are never logged or exposed.
"""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, Header, Request
from fastapi.responses import JSONResponse
from sqlalchemy import select

from .common import APIError, admin, current_user, get_store, ok, require_recent_reauth
from .db import DriveEncryptionJobRow
from .gpu import drive_encryption_config, drive_encryption_migration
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


def _optional_bool(payload: dict, field: str, default: bool = False) -> bool:
    if field not in payload or payload[field] is None:
        return default
    val = payload[field]
    if not isinstance(val, bool):
        raise APIError("VALIDATION_ERROR", f"{field} 必须为布尔值", 422)
    return val


def _optional_str(payload: dict, field: str) -> str | None:
    if field not in payload or payload[field] is None:
        return None
    val = payload[field]
    if not isinstance(val, str):
        raise APIError("VALIDATION_ERROR", f"{field} 必须为字符串", 422)
    return val


def _optional_str_list(payload: dict, field: str) -> list[str] | None:
    if field not in payload or payload[field] is None:
        return None
    val = payload[field]
    if not isinstance(val, list) or not all(isinstance(item, str) for item in val):
        raise APIError("VALIDATION_ERROR", f"{field} 必须为字符串数组", 422)
    return val


def _migration_start_requires_recent_reauth(
    store,
    owner_id: str,
    *,
    preview_id: str,
    idempotency_key: str,
    payload: dict,
) -> bool:
    """Return True if starting this migration performs or replays a plaintext decrypt rollback (§9.2)."""
    if str(payload.get("direction") or "").strip().lower() == drive_encryption_migration.DIRECTION_DECRYPT:
        return True
    if payload.get("confirm_plaintext_exposure") is True:
        return True
    if preview_id:
        prev = store.get("settings", drive_encryption_migration._preview_setting_id(preview_id), owner_id)
        if (
            isinstance(prev, dict)
            and str(prev.get("direction") or "").strip().lower() == drive_encryption_migration.DIRECTION_DECRYPT
        ):
            return True
    if idempotency_key:
        with store.db_lock(), store.Session() as session:
            existing_decrypt = session.scalar(
                select(DriveEncryptionJobRow.id)
                .where(
                    DriveEncryptionJobRow.owner_id == owner_id,
                    DriveEncryptionJobRow.idempotency_key == idempotency_key,
                    DriveEncryptionJobRow.direction == drive_encryption_migration.DIRECTION_DECRYPT,
                )
                .limit(1)
            )
            if existing_decrypt is not None:
                return True
    return False


@router.post("/migrate/preview")
async def drive_encryption_migrate_preview(
    body: dict,
    request: Request,
    user=Depends(current_user),
    st=Depends(get_store),
):
    admin(user)
    payload = _require_json_object(body)
    direction = _optional_str(payload, "direction") or ""
    history_input_mode = _optional_str(payload, "history_input_mode") or drive_encryption_migration.HISTORY_INPUT_KEEP
    categories = _optional_str_list(payload, "categories")
    account_id = _optional_str(payload, "account_id")
    subdir = _optional_str(payload, "subdir")

    repo = Repository(st)
    data = await asyncio.to_thread(
        drive_encryption_migration.create_migration_preview,
        repo,
        user["id"],
        direction=direction,
        categories=categories,
        history_input_mode=history_input_mode,
        account_id=account_id,
        subdir=subdir,
    )
    return _no_store(data, request)


@router.post("/migrate/start")
async def drive_encryption_migrate_start(
    body: dict,
    request: Request,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    user=Depends(current_user),
    st=Depends(get_store),
):
    admin(user)
    payload = _require_json_object(body)
    preview_id = (_optional_str(payload, "preview_id") or "").strip()
    confirmed = _optional_bool(payload, "confirmed", False)
    confirm_plaintext_exposure = _optional_bool(payload, "confirm_plaintext_exposure", False)
    confirm_trash_history_input = _optional_bool(payload, "confirm_trash_history_input", False)
    confirm_trash_empty_dirs = _optional_bool(payload, "confirm_trash_empty_dirs", False)
    empty_dir_ids = _optional_str_list(payload, "empty_dir_ids")
    selected_file_ids = _optional_str_list(payload, "selected_file_ids")
    account_id = _optional_str(payload, "account_id")
    subdir = _optional_str(payload, "subdir")
    idem = str(idempotency_key or "").strip()

    needs_reauth = await asyncio.to_thread(
        _migration_start_requires_recent_reauth,
        st,
        user["id"],
        preview_id=preview_id,
        idempotency_key=idem,
        payload=payload,
    )
    if needs_reauth:
        require_recent_reauth(request, user)

    repo = Repository(st)
    job, created_new = await asyncio.to_thread(
        drive_encryption_migration.start_migration_job,
        repo,
        user["id"],
        preview_id=preview_id,
        confirmed=confirmed,
        idempotency_key=idem,
        confirm_plaintext_exposure=confirm_plaintext_exposure,
        confirm_trash_history_input=confirm_trash_history_input,
        confirm_trash_empty_dirs=confirm_trash_empty_dirs,
        empty_dir_ids=empty_dir_ids,
        selected_file_ids=selected_file_ids,
        account_id=account_id,
        subdir=subdir,
    )
    return _no_store(job, request, status=202 if created_new else 200)


@router.get("/migrate/jobs")
async def drive_encryption_migrate_jobs_list(
    request: Request,
    account_id: str | None = None,
    subdir: str | None = None,
    limit: int = 20,
    user=Depends(current_user),
    st=Depends(get_store),
):
    repo = Repository(st)

    def _list_scoped():
        scope, _ = drive_encryption_config.resolve_encryption_scope(
            repo,
            user["id"],
            account_id=account_id,
            subdir=subdir,
            require_connected=False,
        )
        if scope is None:
            return []
        return drive_encryption_migration.list_migration_jobs(
            repo,
            user["id"],
            account_id=scope.drive_account_id,
            subdir=scope.native_drive_subdir,
            limit=limit,
        )

    jobs = await asyncio.to_thread(_list_scoped)
    return _no_store({"jobs": jobs}, request)


@router.get("/migrate/jobs/{job_id}")
async def drive_encryption_migrate_job_detail(
    job_id: str,
    request: Request,
    include_items: bool = True,
    user=Depends(current_user),
    st=Depends(get_store),
):
    repo = Repository(st)
    data = await asyncio.to_thread(
        drive_encryption_migration.get_migration_job,
        repo,
        user["id"],
        job_id,
        include_items=include_items,
    )
    return _no_store(data, request)


@router.post("/migrate/jobs/{job_id}/{action}")
async def drive_encryption_migrate_job_control(
    job_id: str,
    action: str,
    request: Request,
    user=Depends(current_user),
    st=Depends(get_store),
):
    admin(user)
    repo = Repository(st)
    data = await asyncio.to_thread(
        drive_encryption_migration.control_migration_job,
        repo,
        user["id"],
        job_id,
        action=action,
    )
    return _no_store(data, request)
