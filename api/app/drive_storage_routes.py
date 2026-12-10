"""Authenticated routes for Google Drive storage governance (read-only Phase 1 + write endpoints in Phase 2-4)."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, Header, Request

from .common import APIError, admin, current_user, get_store, ok
from .gpu import drive_storage_governance, drive_usage
from .gpu.repository import Repository

router = APIRouter(prefix="/api/gpu/storage/drive", tags=["drive-storage"])


def _strip_overview_details(report: dict) -> dict:
    """Return overview payload without bulky per-file detail arrays."""
    out = {k: v for k, v in report.items() if k != "details"}
    details = report.get("details")
    if isinstance(details, dict):
        out["detail_counts"] = {
            k: len(v) if isinstance(v, list) else 0
            for k, v in details.items()
        }
    return out


@router.get("/accounts")
async def drive_storage_accounts(
    request: Request,
    user=Depends(current_user),
    st=Depends(get_store),
):
    repo = Repository(st)
    data = await asyncio.to_thread(drive_usage.list_drive_storage_accounts, repo, user["id"])
    return ok(data, request)


@router.get("/overview")
async def drive_storage_overview(
    request: Request,
    account_id: str | None = None,
    refresh: bool = False,
    cached_only: bool = False,
    user=Depends(current_user),
    st=Depends(get_store),
):
    repo = Repository(st)
    report = await asyncio.to_thread(
        drive_usage.collect_drive_usage,
        repo,
        user["id"],
        force_refresh=refresh,
        account_id=account_id,
        strict_account=True,
        cached_only=cached_only,
    )
    return ok(_strip_overview_details(report), request)


@router.get("/trash")
async def drive_storage_trash(
    request: Request,
    account_id: str | None = None,
    refresh: bool = False,
    user=Depends(current_user),
    st=Depends(get_store),
):
    repo = Repository(st)
    report = await asyncio.to_thread(
        drive_usage.collect_drive_usage,
        repo,
        user["id"],
        force_refresh=refresh,
        account_id=account_id,
        strict_account=True,
    )
    details = report.get("details") if isinstance(report.get("details"), dict) else {}
    quota = report.get("quota") if isinstance(report.get("quota"), dict) else None
    return ok(
        {
            "connected": bool(report.get("connected")),
            "account_id": report.get("account_id"),
            "account_alias": report.get("account_alias"),
            "owner_folder_id": report.get("owner_folder_id"),
            "scanned_at": report.get("scanned_at") or report.get("cached_at"),
            "from_cache": bool(report.get("from_cache")),
            "truncated": bool(report.get("trash_truncated") or report.get("truncated")),
            "quota_trash_bytes": quota.get("usage_in_drive_trash") if quota else None,
            "summary": report.get("trash_summary") or {},
            "cleanable": details.get("trash_cleanable") or [],
            "restricted": details.get("trash_restricted") or [],
            "message": report.get("message"),
        },
        request,
    )


@router.get("/models")
async def drive_storage_models(
    request: Request,
    account_id: str | None = None,
    refresh: bool = False,
    user=Depends(current_user),
    st=Depends(get_store),
):
    repo = Repository(st)
    data = await asyncio.to_thread(
        drive_storage_governance.list_models_governance,
        repo,
        user["id"],
        account_id=account_id,
        refresh=refresh,
    )
    return ok(data, request)


@router.get("/outputs/summary")
async def drive_storage_outputs_summary(
    request: Request,
    account_id: str | None = None,
    refresh: bool = False,
    user=Depends(current_user),
    st=Depends(get_store),
):
    from .gpu import drive_outputs_governance

    repo = Repository(st)
    data = await asyncio.to_thread(
        drive_outputs_governance.outputs_storage_summary,
        repo,
        user["id"],
        account_id=account_id,
        refresh=refresh,
    )
    return ok(data, request)


@router.get("/misc")
async def drive_storage_misc(
    request: Request,
    account_id: str | None = None,
    refresh: bool = False,
    user=Depends(current_user),
    st=Depends(get_store),
):
    repo = Repository(st)
    data = await asyncio.to_thread(
        drive_storage_governance.list_misc_governance,
        repo,
        user["id"],
        account_id=account_id,
        refresh=refresh,
    )
    return ok(data, request)


@router.post("/cleanup/preview")
async def drive_storage_cleanup_preview(
    body: dict,
    request: Request,
    user=Depends(current_user),
    st=Depends(get_store),
):
    admin(user)
    if not isinstance(body, dict):
        raise APIError("VALIDATION_ERROR", "请求体必须为 JSON 对象", 422)
    repo = Repository(st)
    data = await asyncio.to_thread(
        drive_storage_governance.preview_cleanup,
        repo,
        user["id"],
        account_id=body.get("account_id"),
        action=str(body.get("action") or ""),
        delete_mode=str(body.get("delete_mode") or "trash"),
        params=body.get("params") if isinstance(body.get("params"), dict) else {},
    )
    return ok(data, request)


@router.post("/cleanup/execute")
async def drive_storage_cleanup_execute(
    body: dict,
    request: Request,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    user=Depends(current_user),
    st=Depends(get_store),
):
    admin(user)
    if not isinstance(body, dict):
        raise APIError("VALIDATION_ERROR", "请求体必须为 JSON 对象", 422)
    repo = Repository(st)
    job, http_status = await asyncio.to_thread(
        drive_storage_governance.execute_cleanup,
        repo,
        user["id"],
        preview_id=str(body.get("preview_id") or ""),
        confirmed=body.get("confirmed") is True,
        idempotency_key=str(idempotency_key or ""),
    )
    return ok(job, request, status=http_status)


@router.get("/cleanup/jobs/{job_id}")
async def drive_storage_cleanup_job_status(
    job_id: str,
    request: Request,
    user=Depends(current_user),
    st=Depends(get_store),
):
    repo = Repository(st)
    data = await asyncio.to_thread(
        drive_storage_governance.get_cleanup_job,
        repo,
        user["id"],
        job_id,
    )
    return ok(data, request)


@router.post("/cleanup/jobs/{job_id}/reconcile")
async def drive_storage_cleanup_job_reconcile(
    job_id: str,
    request: Request,
    user=Depends(current_user),
    st=Depends(get_store),
):
    admin(user)
    repo = Repository(st)
    data = await asyncio.to_thread(
        drive_storage_governance.reconcile_cleanup_job,
        repo,
        user["id"],
        job_id,
    )
    return ok(data, request)
