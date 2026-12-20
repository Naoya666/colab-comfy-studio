"""Authenticated HTTP routes for cross-account Google Drive migration.

Specification: ``docs/specs/GOOGLE_DRIVE_CROSS_ACCOUNT_MIGRATION.md`` (§7.2, §8).

Phase rollout gates:
- Phase 0: read-only eligibility, preview, and job inspection only.
- Phase 1A: local isolated copy (``copy_only`` -> ``copy_verified``), controlled readonly key import,
  pause / resume / retry-failed / cancel, and confirmed ``target_staged`` cleanup on B.
- Phase 1B: full native workspace & outputs cutover (``awaiting_cutover`` -> ``publishing`` -> ``cutting_over``
  -> ``validating`` -> ``completed``), delegation rebinding, third-account preservation, restart reconciliation,
  and post-commit validation/acceptance while keeping source files (``source_trash`` & Colab CPU remain disabled).
- Phase 2: extended assets — Native plugins manifests & referenced object archives, 3-tier model library
  migration (``copy_files`` / ``convert_to_remote_only`` / ``skip`` with shared-weight deduplication),
  whole-dataset migration, and cross-account physical-drive retained reads.
- Phase 3: optional Colab CPU relay — exclusive CPU runtime, Jupyter WSS ``stdin`` + anonymous pipe
  confidential secret channel, bidirectional ``transport-preview`` + ``resume`` channel switching,
  preemption/allocation-failure handling, and resumable upload reconciliation.
- Phase 4: five-step wizard integration, job-scoped physical ``source_trash`` cleanup, crash/timeout
  ``cleanup-reconcile``, per-ID ``source-cleanup-report``, and scoped ``trash_delete`` permanent deletion.
"""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Body, Depends, Header, Request
from fastapi.responses import JSONResponse

from .common import APIError, admin, current_user, get_store, ok, require_recent_reauth
from .gpu import drive_account_migration as dam
from .gpu.repository import Repository
from .oidc import is_oidc_configured, is_password_login_enabled
from .studio_sessions import inspect_request_reauth

router = APIRouter(prefix="/api/drive/account-migration", tags=["drive-account-migration"])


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


def _no_store(data, request: Request, *, status: int = 200) -> JSONResponse:
    response = ok(data, request, status=status)
    response.headers["Cache-Control"] = "no-store"
    response.headers["Pragma"] = "no-cache"
    return response


def _require_json_object(body: object) -> dict:
    if not isinstance(body, dict):
        raise APIError("VALIDATION_ERROR", "请求体必须为 JSON 对象", 422)
    return body


def _optional_expected_version(payload: dict) -> int | None:
    if "expected_version" not in payload or payload["expected_version"] is None:
        return None
    val = payload["expected_version"]
    if isinstance(val, bool) or not isinstance(val, int):
        raise APIError("VALIDATION_ERROR", "expected_version 必须为整数", 422)
    return val


@router.get("/eligibility")
async def account_migration_eligibility(
    request: Request,
    subdir: str | None = None,
    user=Depends(current_user),
    st=Depends(get_store),
):
    admin(user)
    repo = Repository(st)
    data = await asyncio.to_thread(
        dam.get_migration_eligibility,
        repo,
        user["id"],
        subdir=subdir,
    )
    data["reauth"] = _reauth_summary(request, st)
    return _no_store(data, request)


@router.post("/preview")
async def account_migration_preview(
    body: dict,
    request: Request,
    user=Depends(current_user),
    st=Depends(get_store),
):
    admin(user)
    payload = _require_json_object(body)
    source_account_id = payload.get("source_account_id")
    target_account_id = payload.get("target_account_id")
    if not isinstance(source_account_id, str) or not source_account_id.strip():
        raise APIError("VALIDATION_ERROR", "source_account_id 必须为非空字符串", 422)
    if not isinstance(target_account_id, str) or not target_account_id.strip():
        raise APIError("VALIDATION_ERROR", "target_account_id 必须为非空字符串", 422)
    subdir = payload.get("subdir")
    if subdir is not None and not isinstance(subdir, str):
        raise APIError("VALIDATION_ERROR", "subdir 必须为字符串", 422)
    if "options" in payload and not isinstance(payload["options"], dict):
        raise APIError("VALIDATION_ERROR", "options 必须为对象", 422)
    options = payload.get("options") if isinstance(payload.get("options"), dict) else {
        k: v
        for k, v in payload.items()
        if k not in {"source_account_id", "target_account_id", "subdir"}
    }
    repo = Repository(st)
    data = await asyncio.to_thread(
        dam.preview_account_migration,
        repo,
        user["id"],
        source_account_id=source_account_id.strip(),
        target_account_id=target_account_id.strip(),
        options=options,
        subdir=subdir,
    )
    return _no_store(data, request)


@router.get("/jobs")
async def account_migration_list_jobs(
    request: Request,
    limit: int = 20,
    offset: int = 0,
    user=Depends(current_user),
    st=Depends(get_store),
):
    admin(user)
    data = await asyncio.to_thread(
        dam.list_migration_jobs,
        st,
        user["id"],
        limit=limit,
        offset=offset,
    )
    return _no_store(data, request)


@router.get("/jobs/{job_id}")
async def account_migration_get_job(
    job_id: str,
    request: Request,
    user=Depends(current_user),
    st=Depends(get_store),
):
    admin(user)
    data = await asyncio.to_thread(dam.get_migration_job, st, user["id"], job_id)
    return _no_store(data, request)


@router.get("/jobs/{job_id}/items")
async def account_migration_list_job_items(
    job_id: str,
    request: Request,
    bucket: str | None = None,
    state: str | None = None,
    limit: int = 100,
    offset: int = 0,
    user=Depends(current_user),
    st=Depends(get_store),
):
    admin(user)
    data = await asyncio.to_thread(
        dam.list_migration_job_items,
        st,
        user["id"],
        job_id,
        bucket=bucket,
        state=state,
        limit=limit,
        offset=offset,
    )
    return _no_store(data, request)


# ---------------------------------------------------------------------------
# Phase-Gated Mutation Endpoints (§7.2, §8)
# ---------------------------------------------------------------------------


@router.post("/jobs")
async def account_migration_create_job(
    body: dict,
    request: Request,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    user=Depends(current_user),
    st=Depends(get_store),
):
    admin(user)
    dam.require_migration_capability("copy_enabled")
    require_recent_reauth(request, user)
    payload = _require_json_object(body)
    if payload.get("confirmed") is not True:
        raise APIError("CONFIRMATION_REQUIRED", "创建迁移作业必须明确确认 confirmed=true", 422)
    preview_id = str(payload.get("preview_id") or "").strip()
    if not preview_id:
        raise APIError("VALIDATION_ERROR", "preview_id 不能为空", 422)
    caps = dam.get_migration_capabilities()
    phase_mode = "copy_only" if caps.get("copy_only_mode") else "standard"
    data = await asyncio.to_thread(
        dam.consume_preview_and_create_job,
        st,
        user["id"],
        preview_id=preview_id,
        idempotency_key=idempotency_key or "",
        request_payload=payload,
        phase_mode=phase_mode,
    )
    return _no_store(data, request, status=200 if data.get("replayed") else 201)


@router.post("/jobs/{job_id}/pause")
async def account_migration_pause_job(
    job_id: str,
    request: Request,
    body: dict | None = Body(default=None),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    user=Depends(current_user),
    st=Depends(get_store),
):
    admin(user)
    dam.require_migration_capability("copy_enabled")
    payload = _require_json_object({} if body is None else body)
    expected_version = _optional_expected_version(payload)
    data = await asyncio.to_thread(
        dam.pause_migration_job,
        st,
        user["id"],
        job_id,
        idempotency_key=idempotency_key or "",
        expected_version=expected_version,
    )
    return _no_store(data, request)


@router.post("/jobs/{job_id}/resume")
async def account_migration_resume_job(
    job_id: str,
    request: Request,
    body: dict | None = Body(default=None),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    user=Depends(current_user),
    st=Depends(get_store),
):
    admin(user)
    dam.require_migration_capability("copy_enabled")
    payload = _require_json_object({} if body is None else body)
    expected_version = _optional_expected_version(payload)
    raw_tprev = payload.get("transport_preview_id", payload.get("preview_id"))
    if raw_tprev is not None and not isinstance(raw_tprev, str):
        raise APIError("VALIDATION_ERROR", "transport_preview_id 必须为字符串", 422)
    transport_preview_id = raw_tprev.strip() if isinstance(raw_tprev, str) and raw_tprev.strip() else None

    confirm_trust = payload.get("confirm_colab_trust_boundary", False)
    if not isinstance(confirm_trust, bool):
        raise APIError("VALIDATION_ERROR", "confirm_colab_trust_boundary 必须为布尔值", 422)

    if transport_preview_id is not None:
        from sqlalchemy import select

        from .db import DriveAccountMigrationPreviewRow

        with st.db_lock(), st.Session() as session:
            tprow = session.scalar(
                select(DriveAccountMigrationPreviewRow).where(
                    DriveAccountMigrationPreviewRow.id == transport_preview_id,
                    DriveAccountMigrationPreviewRow.owner_id == user["id"],
                )
            )
            if tprow is not None and isinstance(tprow.options_json, dict) and tprow.options_json.get("transport") == "colab_cpu":
                require_recent_reauth(request, user)

    repo = Repository(st)
    data = await asyncio.to_thread(
        dam.resume_migration_job,
        repo,
        user["id"],
        job_id,
        idempotency_key=idempotency_key or "",
        expected_version=expected_version,
        transport_preview_id=transport_preview_id,
        confirm_colab_trust_boundary=confirm_trust,
    )
    return _no_store(data, request)


@router.post("/jobs/{job_id}/retry-failed")
async def account_migration_retry_failed(
    job_id: str,
    request: Request,
    body: dict | None = Body(default=None),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    user=Depends(current_user),
    st=Depends(get_store),
):
    admin(user)
    dam.require_migration_capability("copy_enabled")
    payload = _require_json_object({} if body is None else body)
    expected_version = _optional_expected_version(payload)
    repo = Repository(st)
    data = await asyncio.to_thread(
        dam.retry_failed_migration_items,
        repo,
        user["id"],
        job_id,
        idempotency_key=idempotency_key or "",
        expected_version=expected_version,
    )
    return _no_store(data, request)


@router.post("/jobs/{job_id}/transport-preview")
async def account_migration_transport_preview(
    job_id: str,
    request: Request,
    body: dict | None = Body(default=None),
    user=Depends(current_user),
    st=Depends(get_store),
):
    admin(user)
    resolved_stage = dam.current_migration_stage()
    if dam._STAGE_ORDER.get(resolved_stage, 0) < 4:
        raise APIError(
            "MIGRATION_PHASE_DISABLED",
            f"当前迁移阶段（{resolved_stage}）尚未开放通道变更预演接口",
            403,
        )
    payload = _require_json_object({} if body is None else body)
    transport = payload.get("transport")
    if not isinstance(transport, str) or not transport.strip():
        raise APIError("VALIDATION_ERROR", "transport 必须为非空字符串", 422)
    colab_account_id = payload.get("colab_account_id")
    if colab_account_id is not None and not isinstance(colab_account_id, str):
        raise APIError("VALIDATION_ERROR", "colab_account_id 必须为字符串或 null", 422)
    threshold_mb = payload.get("small_file_local_threshold_mb")
    if threshold_mb is not None and (isinstance(threshold_mb, bool) or not isinstance(threshold_mb, int) or threshold_mb < 0):
        raise APIError("VALIDATION_ERROR", "small_file_local_threshold_mb 必须为非负整数", 422)

    repo = Repository(st)
    data = await asyncio.to_thread(
        dam.preview_migration_transport,
        repo,
        user["id"],
        job_id,
        transport=transport.strip(),
        colab_account_id=colab_account_id,
        small_file_local_threshold_mb=threshold_mb,
        raw_payload=payload,
    )
    return _no_store(data, request)


@router.post("/jobs/{job_id}/cutover-preview")
async def account_migration_cutover_preview(
    job_id: str,
    request: Request,
    body: dict | None = Body(default=None),
    user=Depends(current_user),
    st=Depends(get_store),
):
    admin(user)
    dam.require_migration_capability("cutover_enabled")
    payload = _require_json_object({} if body is None else body)
    excluded_groups = payload.get("excluded_groups")
    if excluded_groups is not None and (
        not isinstance(excluded_groups, list) or not all(isinstance(x, str) for x in excluded_groups)
    ):
        raise APIError("VALIDATION_ERROR", "excluded_groups 必须为字符串数组", 422)
    excluded_file_ids = payload.get("excluded_file_ids")
    if excluded_file_ids is not None and (
        not isinstance(excluded_file_ids, list) or not all(isinstance(x, str) for x in excluded_file_ids)
    ):
        raise APIError("VALIDATION_ERROR", "excluded_file_ids 必须为字符串数组", 422)
    excluded_offloaded_ids = payload.get("excluded_offloaded_file_ids")
    if excluded_offloaded_ids is not None and (
        not isinstance(excluded_offloaded_ids, list) or not all(isinstance(x, str) for x in excluded_offloaded_ids)
    ):
        raise APIError("VALIDATION_ERROR", "excluded_offloaded_file_ids 必须为字符串数组", 422)
    target_new_write = payload.get("target_new_write_encryption")
    if target_new_write is not None and not isinstance(target_new_write, bool):
        raise APIError("VALIDATION_ERROR", "target_new_write_encryption 必须为布尔值", 422)
    confirm_impact = payload.get("confirm_target_config_impact", False)
    if not isinstance(confirm_impact, bool):
        raise APIError("VALIDATION_ERROR", "confirm_target_config_impact 必须为布尔值", 422)

    repo = Repository(st)
    data = await asyncio.to_thread(
        dam.preview_migration_cutover,
        repo,
        user["id"],
        job_id,
        excluded_groups=excluded_groups,
        excluded_file_ids=excluded_file_ids,
        excluded_offloaded_file_ids=excluded_offloaded_ids,
        target_new_write_encryption=target_new_write,
        confirm_target_config_impact=confirm_impact,
    )
    return _no_store(data, request)


@router.post("/jobs/{job_id}/cutover")
async def account_migration_cutover(
    job_id: str,
    request: Request,
    body: dict | None = Body(default=None),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    user=Depends(current_user),
    st=Depends(get_store),
):
    admin(user)
    dam.require_migration_capability("cutover_enabled")
    require_recent_reauth(request, user)
    payload = _require_json_object({} if body is None else body)
    preview_id = str(payload.get("preview_id") or payload.get("cutover_preview_id") or "").strip()
    confirmed = payload.get("confirmed") is True
    expected_version = _optional_expected_version(payload)

    repo = Repository(st)
    data = await asyncio.to_thread(
        dam.execute_migration_cutover,
        repo,
        user["id"],
        job_id,
        preview_id=preview_id,
        confirmed=confirmed,
        idempotency_key=idempotency_key or "",
        expected_version=expected_version,
    )
    return _no_store(data, request)


@router.post("/jobs/{job_id}/validate")
async def account_migration_validate(
    job_id: str,
    request: Request,
    body: dict | None = Body(default=None),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    user=Depends(current_user),
    st=Depends(get_store),
):
    admin(user)
    dam.require_migration_capability("cutover_enabled")
    payload = _require_json_object({} if body is None else body)
    expected_version = _optional_expected_version(payload)

    repo = Repository(st)
    data = await asyncio.to_thread(
        dam.validate_migration_job,
        repo,
        user["id"],
        job_id,
        idempotency_key=idempotency_key,
        expected_version=expected_version,
    )
    return _no_store(data, request)


@router.post("/jobs/{job_id}/accept")
async def account_migration_accept(
    job_id: str,
    request: Request,
    body: dict | None = Body(default=None),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    user=Depends(current_user),
    st=Depends(get_store),
):
    admin(user)
    dam.require_migration_capability("cutover_enabled")
    payload = _require_json_object({} if body is None else body)
    abandon_cleanup = payload.get("abandon_source_cleanup", False)
    if not isinstance(abandon_cleanup, bool):
        raise APIError("VALIDATION_ERROR", "abandon_source_cleanup 必须为布尔值", 422)
    expected_version = _optional_expected_version(payload)

    repo = Repository(st)
    data = await asyncio.to_thread(
        dam.accept_migration_job,
        repo,
        user["id"],
        job_id,
        idempotency_key=idempotency_key or "",
        abandon_source_cleanup=abandon_cleanup,
        expected_version=expected_version,
    )
    return _no_store(data, request)


@router.post("/jobs/{job_id}/cancel")
async def account_migration_cancel(
    job_id: str,
    request: Request,
    body: dict | None = Body(default=None),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    user=Depends(current_user),
    st=Depends(get_store),
):
    admin(user)
    dam.require_migration_capability("copy_enabled")
    payload = _require_json_object({} if body is None else body)
    expected_version = _optional_expected_version(payload)
    repo = Repository(st)
    data = await asyncio.to_thread(
        dam.cancel_migration_job,
        repo,
        user["id"],
        job_id,
        idempotency_key=idempotency_key or "",
        expected_version=expected_version,
    )
    return _no_store(data, request)


@router.post("/jobs/{job_id}/cleanup-preview")
async def account_migration_cleanup_preview(
    job_id: str,
    request: Request,
    body: dict | None = Body(default=None),
    user=Depends(current_user),
    st=Depends(get_store),
):
    admin(user)
    dam.require_migration_capability("copy_enabled")
    payload = _require_json_object({} if body is None else body)
    action = str(payload.get("action") or "target_staged").strip().lower()
    if action == "source_trash":
        dam.require_migration_capability("source_trash_enabled")
    repo = Repository(st)
    data = await asyncio.to_thread(
        dam.preview_migration_cleanup,
        repo,
        user["id"],
        job_id,
        action=action,
    )
    return _no_store(data, request)


@router.post("/jobs/{job_id}/cleanup")
async def account_migration_cleanup(
    job_id: str,
    request: Request,
    body: dict | None = Body(default=None),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    user=Depends(current_user),
    st=Depends(get_store),
):
    admin(user)
    dam.require_migration_capability("copy_enabled")
    payload = _require_json_object({} if body is None else body)
    action = str(payload.get("action") or "target_staged").strip().lower()
    if action == "source_trash":
        dam.require_migration_capability("source_trash_enabled")
    require_recent_reauth(request, user)

    preview_id = str(payload.get("preview_id") or "").strip()
    confirmed = payload.get("confirmed") is True
    selected_file_ids = payload.get("selected_file_ids")
    if selected_file_ids is not None and (
        not isinstance(selected_file_ids, list) or not all(isinstance(x, str) for x in selected_file_ids)
    ):
        raise APIError("VALIDATION_ERROR", "selected_file_ids 必须为字符串数组", 422)
    cleanup_empty_dirs = payload.get("cleanup_empty_created_dirs", True)
    if not isinstance(cleanup_empty_dirs, bool):
        raise APIError("VALIDATION_ERROR", "cleanup_empty_created_dirs 必须为布尔值", 422)
    expected_version = _optional_expected_version(payload)

    repo = Repository(st)
    data = await asyncio.to_thread(
        dam.execute_migration_cleanup,
        repo,
        user["id"],
        job_id,
        preview_id=preview_id,
        confirmed=confirmed,
        idempotency_key=idempotency_key or "",
        action=action,
        selected_file_ids=selected_file_ids,
        cleanup_empty_created_dirs=cleanup_empty_dirs,
        expected_version=expected_version,
    )
    return _no_store(data, request)


@router.post("/jobs/{job_id}/cleanup-reconcile")
async def account_migration_cleanup_reconcile(
    job_id: str,
    request: Request,
    user=Depends(current_user),
    st=Depends(get_store),
):
    admin(user)
    dam.require_migration_capability("source_trash_enabled")
    repo = Repository(st)
    data = await asyncio.to_thread(
        dam.reconcile_source_trash_cleanup,
        repo,
        user["id"],
        job_id,
    )
    return _no_store(data, request)


@router.get("/jobs/{job_id}/source-cleanup-report")
async def account_migration_source_cleanup_report(
    job_id: str,
    request: Request,
    user=Depends(current_user),
    st=Depends(get_store),
):
    admin(user)
    dam.require_migration_capability("source_trash_enabled")
    data = await asyncio.to_thread(
        dam.build_source_cleanup_report,
        st,
        user["id"],
        job_id,
    )
    return _no_store(data, request)
