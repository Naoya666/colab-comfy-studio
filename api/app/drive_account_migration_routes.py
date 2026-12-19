"""Authenticated HTTP routes for cross-account Google Drive migration.

Specification: ``docs/specs/GOOGLE_DRIVE_CROSS_ACCOUNT_MIGRATION.md`` (§7.2, §8).

Phase 0 exposes ONLY read-only eligibility, read-only preview, and read-only job inspection.
All mutating endpoints enforce phase capability gates, admin role, CSRF, and recent reauth
where required so direct API calls can never bypass phased rollout controls.
"""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, Header, Request
from fastapi.responses import JSONResponse

from .common import APIError, admin, current_user, get_store, ok, require_recent_reauth
from .gpu import drive_account_migration as dam
from .gpu.repository import Repository

router = APIRouter(prefix="/api/drive/account-migration", tags=["drive-account-migration"])


def _no_store(data, request: Request, *, status: int = 200) -> JSONResponse:
    response = ok(data, request, status=status)
    response.headers["Cache-Control"] = "no-store"
    response.headers["Pragma"] = "no-cache"
    return response


def _require_json_object(body: object) -> dict:
    if not isinstance(body, dict):
        raise APIError("VALIDATION_ERROR", "请求体必须为 JSON 对象", 422)
    return body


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
# Phase-Gated Mutation Endpoints (Blocked in Phase 0 per §8)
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
    return _no_store(data, request, status=201)


@router.post("/jobs/{job_id}/pause")
async def account_migration_pause_job(
    job_id: str,
    request: Request,
    user=Depends(current_user),
):
    admin(user)
    dam.require_migration_capability("copy_enabled")
    raise APIError("MIGRATION_PHASE_DISABLED", "当前阶段尚未开放暂停作业接口", 403)


@router.post("/jobs/{job_id}/resume")
async def account_migration_resume_job(
    job_id: str,
    request: Request,
    user=Depends(current_user),
):
    admin(user)
    dam.require_migration_capability("copy_enabled")
    raise APIError("MIGRATION_PHASE_DISABLED", "当前阶段尚未开放恢复作业接口", 403)


@router.post("/jobs/{job_id}/retry-failed")
async def account_migration_retry_failed(
    job_id: str,
    request: Request,
    user=Depends(current_user),
):
    admin(user)
    dam.require_migration_capability("copy_enabled")
    raise APIError("MIGRATION_PHASE_DISABLED", "当前阶段尚未开放重试失败项接口", 403)


@router.post("/jobs/{job_id}/transport-preview")
async def account_migration_transport_preview(
    job_id: str,
    request: Request,
    user=Depends(current_user),
):
    admin(user)
    dam.require_migration_capability("colab_cpu_enabled")
    raise APIError("MIGRATION_PHASE_DISABLED", "当前阶段尚未开放通道变更预演接口", 403)


@router.post("/jobs/{job_id}/cutover-preview")
async def account_migration_cutover_preview(
    job_id: str,
    request: Request,
    user=Depends(current_user),
):
    admin(user)
    dam.require_migration_capability("cutover_enabled")
    raise APIError("MIGRATION_PHASE_DISABLED", "当前阶段尚未开放切流预演接口", 403)


@router.post("/jobs/{job_id}/cutover")
async def account_migration_cutover(
    job_id: str,
    request: Request,
    user=Depends(current_user),
):
    admin(user)
    dam.require_migration_capability("cutover_enabled")
    require_recent_reauth(request, user)
    raise APIError("MIGRATION_PHASE_DISABLED", "当前阶段尚未开放业务切流接口", 403)


@router.post("/jobs/{job_id}/validate")
async def account_migration_validate(
    job_id: str,
    request: Request,
    user=Depends(current_user),
):
    admin(user)
    dam.require_migration_capability("cutover_enabled")
    raise APIError("MIGRATION_PHASE_DISABLED", "当前阶段尚未开放验收重试接口", 403)


@router.post("/jobs/{job_id}/accept")
async def account_migration_accept(
    job_id: str,
    request: Request,
    user=Depends(current_user),
):
    admin(user)
    dam.require_migration_capability("cutover_enabled")
    raise APIError("MIGRATION_PHASE_DISABLED", "当前阶段尚未开放验收确认接口", 403)


@router.post("/jobs/{job_id}/cancel")
async def account_migration_cancel(
    job_id: str,
    request: Request,
    user=Depends(current_user),
):
    admin(user)
    dam.require_migration_capability("copy_enabled")
    raise APIError("MIGRATION_PHASE_DISABLED", "当前阶段尚未开放取消作业接口", 403)


@router.post("/jobs/{job_id}/cleanup-preview")
async def account_migration_cleanup_preview(
    job_id: str,
    request: Request,
    user=Depends(current_user),
):
    admin(user)
    dam.require_migration_capability("source_trash_enabled")
    raise APIError("MIGRATION_PHASE_DISABLED", "当前阶段尚未开放源端或暂存清理预演接口", 403)


@router.post("/jobs/{job_id}/cleanup")
async def account_migration_cleanup(
    job_id: str,
    request: Request,
    user=Depends(current_user),
):
    admin(user)
    dam.require_migration_capability("source_trash_enabled")
    require_recent_reauth(request, user)
    raise APIError("MIGRATION_PHASE_DISABLED", "当前阶段尚未开放清理执行接口", 403)
