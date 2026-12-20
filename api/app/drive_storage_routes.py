"""Authenticated routes for Google Drive storage governance (read-only Phase 1 + write endpoints in Phase 2-4)."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, Header, Request

from .common import APIError, admin, current_user, get_store, ok, require_recent_reauth
from .db import DriveCleanupPreviewRow
from .gpu import drive_account_migration as dam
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
    raw_mig_jid = body.get("migration_job_id")
    if raw_mig_jid is not None and not isinstance(raw_mig_jid, str):
        raise APIError("VALIDATION_ERROR", "migration_job_id 必须为字符串", 422)
    mig_job_id = raw_mig_jid.strip() if isinstance(raw_mig_jid, str) and raw_mig_jid.strip() else None
    if mig_job_id is not None:
        dam.require_migration_capability("permanent_delete_enabled")
    repo = Repository(st)
    data = await asyncio.to_thread(
        drive_storage_governance.preview_cleanup,
        repo,
        user["id"],
        account_id=body.get("account_id"),
        action=str(body.get("action") or ""),
        delete_mode=str(body.get("delete_mode") or "trash"),
        params=body.get("params") if isinstance(body.get("params"), dict) else {},
        physical_account=bool(body.get("physical_account")),
        migration_job_id=mig_job_id,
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
    preview_id = str(body.get("preview_id") or "").strip()
    if preview_id:
        from sqlalchemy import select

        with st.db_lock(), st.Session() as session:
            prow = session.scalar(
                select(DriveCleanupPreviewRow).where(
                    DriveCleanupPreviewRow.id == preview_id,
                    DriveCleanupPreviewRow.owner_id == user["id"],
                )
            )
            data = prow.data if prow is not None and isinstance(prow.data, dict) else {}
            job_id = data.get("migration_job_id")
            if job_id:
                dam.require_migration_capability("permanent_delete_enabled")
                require_recent_reauth(request, user)
                selected = body.get("selected_file_ids")
                frozen = [item["drive_file_id"] for item in data["candidates"]]
                if (
                    body.get("migration_job_id") != job_id
                    or body.get("account_id") != prow.account_id
                    or not isinstance(selected, list)
                    or not selected
                    or not all(isinstance(fid, str) for fid in selected)
                    or sorted(selected) != sorted(frozen)
                ):
                    raise APIError("TRASH_SCOPE_RESTRICTED", "作业、源账号或所选文件与永久删除预演不一致，请重新预演", 409)
            elif body.get("migration_job_id") is not None:
                raise APIError("TRASH_SCOPE_RESTRICTED", "该预演不属于指定迁移作业", 409)
    repo = Repository(st)
    job, http_status = await asyncio.to_thread(
        drive_storage_governance.execute_cleanup,
        repo,
        user["id"],
        preview_id=preview_id,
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
