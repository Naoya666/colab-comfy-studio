"""Lightweight SQL-only helpers for Drive encryption migration jobs.

Kept strictly free of FastAPI, Pillow, httpx, model_library, and Scheduler imports so
lightweight worker roles (``watchdog``, ``model-worker``, and idle ``worker`` ticks) can
inspect queue state, reclaim stale leases, and protect active staging directories without
pulling heavy dependencies into memory.
"""

from __future__ import annotations

import os
import shutil
from contextlib import ExitStack, suppress
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import select

from ..config import settings
from ..db import DriveEncryptionItemRow, DriveEncryptionJobRow, Store, utcnow

JOB_STATE_QUEUED = "queued"
JOB_STATE_RUNNING = "running"
JOB_STATE_PAUSED = "paused"
JOB_STATE_COMPLETED = "completed"
JOB_STATE_PARTIAL = "partial"
JOB_STATE_FAILED = "failed"
JOB_STATE_CANCELLED = "cancelled"

ACTIVE_JOB_STATES = frozenset({JOB_STATE_QUEUED, JOB_STATE_RUNNING, JOB_STATE_PAUSED})
TERMINAL_JOB_STATES = frozenset({JOB_STATE_COMPLETED, JOB_STATE_PARTIAL, JOB_STATE_FAILED, JOB_STATE_CANCELLED})

ITEM_STATE_PENDING = "pending"
ITEM_STATE_IN_PROGRESS = "in_progress"
ITEM_STATE_DONE = "done"
ITEM_STATE_FAILED = "failed"
ITEM_STATE_CONFLICT = "conflict"
ITEM_STATE_SKIPPED = "skipped"
ITEM_STATE_CANCELLED = "cancelled"
TERMINAL_ITEM_STATES = frozenset(
    {ITEM_STATE_DONE, ITEM_STATE_FAILED, ITEM_STATE_CONFLICT, ITEM_STATE_SKIPPED, ITEM_STATE_CANCELLED}
)


def staging_root_dir() -> Path:
    """Root directory under DATA_DIR holding active migration temporary staging files."""
    return settings.data_dir / "drive-encryption-staging"


def remove_staging_directory(path: Path, *, prune_scope: bool = False) -> None:
    """Remove one job or item without following links, including swapped parent directories."""
    root = staging_root_dir()
    if not path.is_relative_to(root):
        raise OSError("Invalid migration staging directory")
    parts = path.relative_to(root).parts
    if len(parts) not in (2, 3) or ".." in parts or not shutil.rmtree.avoids_symlink_attacks:
        raise OSError("Unsafe migration staging directory")
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    with ExitStack() as stack:
        parent_fd = root_fd = os.open(root, flags)
        stack.callback(os.close, root_fd)
        for component in parts[:-1]:
            parent_fd = os.open(component, flags, dir_fd=parent_fd)
            stack.callback(os.close, parent_fd)
        shutil.rmtree(parts[-1], dir_fd=parent_fd)
        if prune_scope and len(parts) == 2:
            with suppress(OSError):
                os.rmdir(parts[0], dir_fd=root_fd)


def compute_migration_progress(
    items: list[DriveEncryptionItemRow],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    counts: dict[str, Any] = {
        "total_items": len(items),
        "pending_items": 0,
        "in_progress_items": 0,
        "completed_items": 0,
        "failed_items": 0,
        "conflict_items": 0,
        "skipped_items": 0,
        "cancelled_items": 0,
        "total_plain_bytes": 0,
        "completed_plain_bytes": 0,
    }
    for it in items:
        ps = max(0, int(it.plain_size or 0))
        counts["total_plain_bytes"] += ps
        if it.state == ITEM_STATE_DONE:
            counts["completed_items"] += 1
            counts["completed_plain_bytes"] += ps
        elif it.state == ITEM_STATE_IN_PROGRESS:
            counts["in_progress_items"] += 1
        elif it.state == ITEM_STATE_FAILED:
            counts["failed_items"] += 1
        elif it.state == ITEM_STATE_CONFLICT:
            counts["conflict_items"] += 1
        elif it.state == ITEM_STATE_SKIPPED:
            counts["skipped_items"] += 1
        elif it.state == ITEM_STATE_CANCELLED:
            counts["cancelled_items"] += 1
        else:
            counts["pending_items"] += 1
    # A previous snapshot may supply notices, but its counters are stale after state changes.
    return {**(extra or {}), **counts}


def active_staging_job_ids(store: Store) -> set[str]:
    """Return job IDs whose staging directories must be protected from orphan cleanup."""
    with store.db_lock(), store.Session() as session:
        rows = session.scalars(
            select(DriveEncryptionJobRow.id).where(
                DriveEncryptionJobRow.state.in_(tuple(ACTIVE_JOB_STATES))
            )
        ).all()
        return {str(jid) for jid in rows if jid}


def pick_next_queued_migration_job_id(store: Store) -> str | None:
    """Return the oldest queued migration job ID for background worker dispatch (concurrency 1)."""
    with store.db_lock(), store.Session() as session:
        # Enforce concurrency 1 globally for large-file migrations on 1 GiB VPS.
        running = session.scalar(
            select(DriveEncryptionJobRow.id)
            .where(DriveEncryptionJobRow.state == JOB_STATE_RUNNING)
            .limit(1)
        )
        if running is not None:
            return None
        queued = session.scalar(
            select(DriveEncryptionJobRow.id)
            .where(DriveEncryptionJobRow.state == JOB_STATE_QUEUED)
            .order_by(DriveEncryptionJobRow.created_at.asc())
            .limit(1)
        )
        return str(queued) if queued else None


def reclaim_stale_migration_jobs(
    store: Store,
    *,
    now: datetime | None = None,
    now_epoch: float | None = None,
) -> int:
    """Safely pause running migration jobs whose lease expired so they re-acquire locks cleanly on resume."""
    if now is not None:
        current = now
    elif now_epoch is not None:
        current = datetime.fromtimestamp(float(now_epoch), tz=timezone.utc)
    else:
        current = utcnow()
    recovered = 0
    with store.db_lock(), store.Session.begin() as session:
        store.begin_immediate(session)
        stale_jobs = session.scalars(
            select(DriveEncryptionJobRow).where(
                DriveEncryptionJobRow.state == JOB_STATE_RUNNING,
                DriveEncryptionJobRow.lease_until.is_not(None),
                DriveEncryptionJobRow.lease_until < current,
            ).with_for_update()
        ).all()
        for job in stale_jobs:
            items = list(
                session.scalars(
                    select(DriveEncryptionItemRow).where(DriveEncryptionItemRow.job_id == job.id)
                ).all()
            )
            for it in items:
                if it.state == ITEM_STATE_IN_PROGRESS:
                    it.state = ITEM_STATE_PENDING
                    it.updated_at = current
            prog = dict(job.progress_json or {})
            prog["pause_reason"] = "LEASE_EXPIRED_RECOVERED"
            prog["pause_message"] = "迁移任务租约已过期，已安全收敛为暂停态，恢复后将重新取锁并核对版本继续"
            job.state = JOB_STATE_PAUSED
            job.lease_token = None
            job.lease_until = None
            job.progress_json = compute_migration_progress(items, extra=prog)
            job.version += 1
            job.updated_at = current
            recovered += 1
    return recovered
