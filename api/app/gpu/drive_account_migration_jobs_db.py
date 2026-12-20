"""Lightweight SQL-only helpers for cross-account Google Drive migration jobs.

Kept strictly free of FastAPI, Pillow, httpx, model_library, drive_encryption_migration,
and Scheduler imports so lightweight worker roles (``watchdog``, ``model-worker``, and
idle ``worker`` ticks) can inspect queue state, reclaim stale leases, and protect active
staging directories without pulling heavy dependencies into memory.
"""

from __future__ import annotations

import os
import re
import shutil
from contextlib import ExitStack, suppress
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import select

from ..config import settings
from ..db import (
    DriveAccountMigrationGuardRow,
    DriveAccountMigrationItemRow,
    DriveAccountMigrationJobRow,
    Store,
    utc_isoformat,
    utcnow,
)

TERMINAL_ACCOUNT_MIGRATION_STATES = frozenset(
    {"completed", "completed_with_errors", "cancelled", "failed", "copy_verified"}
)
ACTIVE_WORKER_STATES = frozenset({"preparing", "running", "publishing", "cutting_over", "trashing_source"})
SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")


def account_migration_staging_root_dir() -> Path:
    """Root directory ``${DATA_DIR}/migration-staging`` holding temporary staging files (§3.2)."""
    return settings.data_dir / "migration-staging"


def validate_staging_component(value: str, label: str = "id") -> str:
    cleaned = str(value or "").strip()
    if not SAFE_ID_RE.fullmatch(cleaned):
        raise OSError(f"Unsafe {label} for migration staging path: {value!r}")
    return cleaned


def remove_account_migration_staging_directory(path: Path) -> None:
    """Remove one ``<job_id>`` or ``<job_id>/<item_id>`` directory without following symlinks."""
    root = account_migration_staging_root_dir()
    if not root.exists():
        return
    if root.is_symlink():
        raise OSError("Refusing symlink migration-staging root")
    if not path.is_relative_to(root):
        raise OSError("Invalid account migration staging directory")
    parts = path.relative_to(root).parts
    if len(parts) not in (1, 2) or any(not SAFE_ID_RE.fullmatch(p) for p in parts):
        raise OSError("Unsafe account migration staging directory")
    if not shutil.rmtree.avoids_symlink_attacks:
        raise OSError("Platform rmtree does not guarantee symlink attack protection")

    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    with ExitStack() as stack:
        parent_fd = os.open(root, flags)
        stack.callback(os.close, parent_fd)
        for component in parts[:-1]:
            try:
                parent_fd = os.open(component, flags, dir_fd=parent_fd)
            except FileNotFoundError:
                return
            stack.callback(os.close, parent_fd)
        with suppress(FileNotFoundError):
            shutil.rmtree(parts[-1], dir_fd=parent_fd)


def active_account_migration_staging_job_ids(store: Store) -> set[str]:
    """Return non-terminal cross-account migration job IDs whose local staging must be protected."""
    with store.db_lock(), store.Session() as session:
        rows = session.scalars(
            select(DriveAccountMigrationJobRow.id).where(
                DriveAccountMigrationJobRow.state.not_in(tuple(TERMINAL_ACCOUNT_MIGRATION_STATES))
            )
        ).all()
        return {str(jid) for jid in rows if jid}


def pick_next_queued_account_migration_job_id(store: Store) -> str | None:
    """Return the oldest queued cross-account migration job ID for worker dispatch (concurrency 1)."""
    with store.db_lock(), store.Session() as session:
        running = session.scalar(
            select(DriveAccountMigrationJobRow.id)
            .where(DriveAccountMigrationJobRow.state.in_(tuple(ACTIVE_WORKER_STATES)))
            .limit(1)
        )
        if running is not None:
            return None
        queued = session.scalar(
            select(DriveAccountMigrationJobRow.id)
            .where(DriveAccountMigrationJobRow.state == "queued")
            .order_by(DriveAccountMigrationJobRow.created_at.asc())
            .limit(1)
        )
        return str(queued) if queued else None


def compute_account_migration_item_counts(items: list[DriveAccountMigrationItemRow]) -> dict[str, int]:
    counts = {
        "total_items": len(items),
        "pending_items": 0,
        "in_progress_items": 0,
        "completed_items": 0,
        "failed_items": 0,
        "conflict_items": 0,
        "cancelled_items": 0,
        "source_bytes_total": 0,
        "source_bytes_completed": 0,
    }
    for it in items:
        sz = max(0, int(it.source_size or 0))
        counts["source_bytes_total"] += sz
        if it.state == "done":
            counts["completed_items"] += 1
            counts["source_bytes_completed"] += sz
        elif it.state == "in_progress":
            counts["in_progress_items"] += 1
        elif it.state == "failed":
            counts["failed_items"] += 1
        elif it.state == "conflict":
            counts["conflict_items"] += 1
        elif it.state == "cancelled":
            counts["cancelled_items"] += 1
        else:
            counts["pending_items"] += 1
    return counts


def reclaim_stale_account_migration_jobs(
    store: Store,
    *,
    now: datetime | None = None,
    now_epoch: float | None = None,
) -> int:
    """Reclaim expired cross-account migration leases safely (§4.1, §4.2, T06).

    - ``preparing`` / ``running``: increment ``lease_epoch`` and settle into ``paused``.
    - ``publishing`` / ``cutting_over``: inspect primary DB ``cutover_committed_at``:
      * Committed: NEVER roll back; bump ``lease_epoch`` and converge to ``validating`` (preserving ``committed: True``).
      * Uncommitted: bump ``lease_epoch``, converge to ``repair_required``, and KEEP B publish protection active
        (``guard_phase = 'repair_required'``, ``committed: False``) so half-published objects stay isolated!
    """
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
            select(DriveAccountMigrationJobRow)
            .where(
                DriveAccountMigrationJobRow.state.in_(
                    ("preparing", "running", "publishing", "cutting_over", "trashing_source")
                ),
                DriveAccountMigrationJobRow.lease_until.is_not(None),
                DriveAccountMigrationJobRow.lease_until < current,
            )
            .with_for_update()
        ).all()
        for job in stale_jobs:
            items = list(
                session.scalars(
                    select(DriveAccountMigrationItemRow).where(
                        DriveAccountMigrationItemRow.job_id == job.id
                    )
                ).all()
            )
            counts = compute_account_migration_item_counts(items)
            prog = {**(job.progress_json or {}), **counts}
            guard = session.get(DriveAccountMigrationGuardRow, job.owner_id)

            if job.state == "trashing_source":
                for it in items:
                    if it.checkpoint == "trash_intent" or str((it.trash_evidence_json or {}).get("state") or "") == "trash_intent":
                        it.checkpoint = "uncertain_reconcile"
                        it.trash_evidence_json = {
                            **(it.trash_evidence_json or {}),
                            "state": "uncertain_reconcile",
                            "reason": "lease_expired_during_source_trash",
                            "eligible_for_permanent_delete": False,
                            "updated_at": utc_isoformat(current),
                        }
                        it.updated_at = current
                prog["stage"] = "completed_with_errors"
                prog["pause_reason"] = "SOURCE_TRASH_LEASE_EXPIRED"
                prog["pause_message"] = "源端回收执行租约过期，未决条目已转入待对账（uncertain_reconcile）"
                job.state = "completed_with_errors"
                if guard is not None and guard.job_id == job.id:
                    session.delete(guard)
            elif job.state in {"publishing", "cutting_over"}:
                if job.cutover_committed_at is not None:
                    prog["stage"] = "validating"
                    job.state = "validating"
                    if guard is not None and guard.job_id == job.id:
                        guard.guard_phase = "validating"
                        guard.publish_scope_json = {**(guard.publish_scope_json or {}), "committed": True}
                        guard.version = int(guard.version or 0) + 1
                        guard.updated_at = current
                else:
                    prog["stage"] = "repair_required"
                    prog["pause_reason"] = "UNCOMMITTED_PUBLISH_LEASE_EXPIRED"
                    prog["pause_message"] = "发布切流期间执行租约过期，已保持目标盘隔离保护，请取消撤回或修复对账"
                    job.state = "repair_required"
                    if guard is not None and guard.job_id == job.id:
                        guard.guard_phase = "repair_required"
                        guard.publish_scope_json = {**(guard.publish_scope_json or {}), "committed": False}
                        guard.version = int(guard.version or 0) + 1
                        guard.updated_at = current
            else:
                for it in items:
                    if it.state == "in_progress":
                        it.state = "pending"
                        it.updated_at = current
                counts = compute_account_migration_item_counts(items)
                prog.update(counts)
                prog["stage"] = "paused"
                prog["pause_reason"] = "LEASE_EXPIRED_RECOVERED"
                prog["pause_message"] = "跨账号迁移执行租约已过期，已安全收敛为暂停态"
                job.paused_from_state = job.state
                job.state = "paused"
                if guard is not None and guard.job_id == job.id and guard.guard_phase == "active":
                    guard.guard_phase = "paused"
                    guard.version = int(guard.version or 0) + 1
                    guard.updated_at = current

            job.lease_epoch = int(job.lease_epoch or 0) + 1
            job.lease_token = None
            job.lease_until = None
            job.progress_json = prog
            job.version = int(job.version or 0) + 1
            job.updated_at = current
            recovered += 1

        # Fence any live Colab CPU migration_relay leases/instances whose migration job is no longer running at its epoch (§3.3)
        from .repository import GpuInstanceRow, GpuLeaseRow

        now_ts = current.timestamp()
        active_relays = list(
            session.scalars(
                select(GpuInstanceRow)
                .where(GpuInstanceRow.state.not_in(("deleted",)))
                .with_for_update()
            ).all()
        )
        for inst_row in active_relays:
            idata = dict(inst_row.data or {})
            if idata.get("migration_relay") is not True:
                continue
            mig_jid = str(idata.get("migration_job_id") or "")
            mig_epoch = int(idata.get("migration_lease_epoch") or -1)
            mig_job = session.get(DriveAccountMigrationJobRow, mig_jid) if mig_jid else None
            job_still_owns = bool(
                mig_job is not None
                and mig_job.state in {"preparing", "running"}
                and mig_job.lease_token
                and mig_job.lease_until is not None
                and (mig_job.lease_until if mig_job.lease_until.tzinfo else mig_job.lease_until.replace(tzinfo=timezone.utc)) >= current
                and int(mig_job.lease_epoch or 0) == mig_epoch
            )
            if job_still_owns:
                continue
            if inst_row.state != "releasing" or not idata.get("force_stop"):
                idata["manual_stop_requested"] = True
                idata["force_stop"] = True
                idata["idle_deadline_at"] = None
                idata["last_seen_at"] = now_ts
                inst_row.data = idata
                inst_row.state = "releasing"
                inst_row.version = int(inst_row.version or 0) + 1
                inst_row.updated_at = current
                recovered += 1
            lease_id = str(idata.get("lease_id") or "")
            if lease_id:
                lrow = session.get(GpuLeaseRow, lease_id, with_for_update=True)
                if lrow is not None and lrow.state != "deleted":
                    ldata = dict(lrow.data or {})
                    if not ldata.get("force_stop"):
                        ldata["force_stop"] = True
                        ldata["idle_deadline_at"] = None
                        ldata["deadline_epoch"] = now_ts
                        ldata["last_seen"] = now_ts
                        lrow.data = ldata
                        if lrow.state not in {"cleanup_pending", "releasing"}:
                            lrow.state = "cleanup_pending"
                        lrow.version = int(lrow.version or 0) + 1
                        lrow.updated_at = current
    return recovered


def _has_any_nonterminal_guard(store: Store) -> dict[str, Any]:
    with store.db_lock(), store.Session() as session:
        rows = session.scalars(select(DriveAccountMigrationGuardRow)).all()
        return {r.owner_id: r.job_id for r in rows}
