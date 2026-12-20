"""Idempotent job lifecycle control commands for cross-account Google Drive migration
(pause, transport channel preview, resume, retry-failed, and pre-cutover cancel).

All imports from ``drive_account_migration`` and ``drive_account_migration_colab`` /
``drive_account_migration_cutover`` are kept function-local so this module can be imported
independently without circular imports.

Specification: ``docs/specs/GOOGLE_DRIVE_CROSS_ACCOUNT_MIGRATION.md`` (§3.1, §4.2, §6.3, §7.2, T07, T10).
"""

from __future__ import annotations

import contextlib
import uuid
from typing import Any

from sqlalchemy import select

from app.db import (
    DriveAccountMigrationCommandRow,
    DriveAccountMigrationItemRow,
    DriveAccountMigrationJobRow,
    utcnow,
)
from app.errors import APIError

from .drive_account_migration_jobs_db import compute_account_migration_item_counts
from .repository import Repository

# ---------------------------------------------------------------------------
# Command Idempotency & Optimistic Concurrency Helpers (§7.2)
# ---------------------------------------------------------------------------


def _require_idempotency_key(idempotency_key: str | None, action_label: str) -> str:
    idem = str(idempotency_key or "").strip()
    if not idem or len(idem) > 200:
        raise APIError("IDEMPOTENCY_KEY_REQUIRED", f"{action_label}必须提供有效的 Idempotency-Key", 422)
    return idem


def _check_existing_command_in_tx(
    session,
    *,
    owner_id: str,
    idempotency_key: str,
    request_hash: str,
) -> dict[str, Any] | None:
    cmd = session.scalar(
        select(DriveAccountMigrationCommandRow)
        .where(
            DriveAccountMigrationCommandRow.owner_id == owner_id,
            DriveAccountMigrationCommandRow.idempotency_key == idempotency_key,
        )
        .with_for_update()
    )
    if cmd is None:
        return None
    if cmd.request_hash != request_hash:
        raise APIError("IDEMPOTENCY_CONFLICT", "相同 Idempotency-Key 已用于不同请求参数", 409)
    if isinstance(cmd.result_json, dict):
        return {**cmd.result_json, "replayed": True}
    return {"job_id": cmd.job_id, "state": cmd.state, "replayed": True}


def _assert_expected_version(job: DriveAccountMigrationJobRow, expected_version: int | None) -> None:
    if expected_version is None:
        return
    if isinstance(expected_version, bool) or not isinstance(expected_version, int):
        raise APIError("VALIDATION_ERROR", "expected_version 必须为整数", 422)
    if int(job.version or 0) != expected_version:
        raise APIError(
            "VERSION_CONFLICT",
            f"作业版本已变化（当前版本 {job.version}，请求版本 {expected_version}），请刷新后重试",
            409,
        )


# ---------------------------------------------------------------------------
# Pause Control (§4.2, §7.2)
# ---------------------------------------------------------------------------


def pause_migration_job(
    store_or_repo,
    owner_id: str,
    job_id: str,
    *,
    idempotency_key: str,
    expected_version: int | None = None,
) -> dict[str, Any]:
    """Safely pause a pre-publish migration job, fencing any in-flight worker via ``lease_epoch`` (§4.2, §7.2)."""
    from .drive_account_migration import (
        _sha256_json,
        _store_of,
        public_migration_job,
        require_migration_capability,
        update_migration_guard_phase_in_tx,
    )

    require_migration_capability("copy_enabled")
    idem = _require_idempotency_key(idempotency_key, "暂停迁移作业")
    store = _store_of(store_or_repo)
    req_hash = _sha256_json({"action": "pause", "job_id": job_id, "expected_version": expected_version})

    with store.db_lock(), store.Session.begin() as session:
        store.begin_immediate(session)
        replayed = _check_existing_command_in_tx(
            session, owner_id=owner_id, idempotency_key=idem, request_hash=req_hash
        )
        if replayed is not None:
            return replayed

        job = session.scalar(
            select(DriveAccountMigrationJobRow)
            .where(
                DriveAccountMigrationJobRow.id == job_id,
                DriveAccountMigrationJobRow.owner_id == owner_id,
            )
            .with_for_update()
        )
        if job is None:
            raise APIError("NOT_FOUND", "迁移作业不存在", 404)
        _assert_expected_version(job, expected_version)

        now = utcnow()
        if job.state not in {"queued", "preparing", "running", "paused"}:
            raise APIError("INVALID_JOB_STATE", f"当前作业状态（{job.state}）不允许暂停", 409)

        items = list(
            session.scalars(
                select(DriveAccountMigrationItemRow).where(DriveAccountMigrationItemRow.job_id == job.id)
            ).all()
        )
        if job.state != "paused":
            for it in items:
                if it.state == "in_progress":
                    it.state = "pending"
                    it.updated_at = now
            counts = compute_account_migration_item_counts(items)
            job.paused_from_state = job.state
            job.state = "paused"
            job.lease_epoch = int(job.lease_epoch or 0) + 1
            job.lease_token = None
            job.lease_until = None
            job.progress_json = {
                **(job.progress_json or {}),
                **counts,
                "stage": "paused",
                "pause_reason": "USER_PAUSED",
                "pause_message": "用户已暂停迁移作业",
            }
            job.version = int(job.version or 0) + 1
            job.updated_at = now
            update_migration_guard_phase_in_tx(
                session, owner_id=owner_id, job_id=job.id, guard_phase="paused", now=now
            )

        res = public_migration_job(job)
        session.add(
            DriveAccountMigrationCommandRow(
                id=uuid.uuid4().hex,
                owner_id=owner_id,
                idempotency_key=idem,
                action="pause_job",
                request_hash=req_hash,
                job_id=job.id,
                state="completed",
                result_json=res,
                created_at=now,
                updated_at=now,
            )
        )
        session.flush()
        res_out = {**res, "replayed": False}

    from .drive_account_migration_colab import mark_migration_relay_instances_stopping

    with contextlib.suppress(Exception):
        mark_migration_relay_instances_stopping(Repository(store), owner_id, job_id=job_id)
    return res_out
