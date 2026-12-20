"""Cross-account Google Drive migration foundation: physical identity, preview persistence,
owner-level concurrency guards, lease epoch fencing, and single-transaction atomic cutover.

Specification: ``docs/specs/GOOGLE_DRIVE_CROSS_ACCOUNT_MIGRATION.md``.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import secrets
import shutil
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError

from app.config import settings as app_settings
from app.db import (
    DriveAccountMigrationCommandRow,
    DriveAccountMigrationGuardRow,
    DriveAccountMigrationItemRow,
    DriveAccountMigrationJobRow,
    DriveAccountMigrationPreviewRow,
    DriveAccountMigrationRefRow,
    SettingRow,
    Store,
    utc_isoformat,
    utcnow,
)
from app.errors import APIError

from . import (
    account_lifecycle,
    drive_crypto,
    drive_encrypted_reader,
    drive_encryption_config,
    drive_outputs_governance,
    drive_usage,
)
from .accounts import AccountService
from .credential_lifecycle import invalidate_drive_caches, patch_row
from .drive import FOLDER_MIME, DriveError, DriveStorage
from .drive_encrypted_reader import DriveEncryptedReader, RemoteObjectMeta
from .drive_encryption_migration import (
    _is_excluded_plaintext_name,
    estimate_encrypted_container_size_conservative,
    estimate_rekey_container_size_conservative,
)
from .drive_vault import (
    KEY_STATE_ACTIVE,
    KEY_STATE_DECRYPT_ONLY,
    KEY_STATE_PENDING,
    DriveVaultError,
    DriveVaultStore,
    VaultScope,
)
from .model_library import ModelLibrary
from .native_drive_client import supersedes_version_matches
from .native_drive_scope import native_drive_subdir
from .repository import GpuFileRow, ModelLibraryRow, Repository
from .train_repository import (
    TrainDatasetItemRow,
    TrainDatasetRow,
)

# ---------------------------------------------------------------------------
# Phase Gating & Constants (§7, §8)
# ---------------------------------------------------------------------------

MIGRATION_STAGE_ENV = "DRIVE_ACCOUNT_MIGRATION_STAGE"
DEFAULT_MIGRATION_STAGE = "phase4"
STAGING_RESERVED_DIR = "_migration_staging"
SHORTCUT_MIME = "application/vnd.google-apps.shortcut"
GOOGLE_APPS_MIME_PREFIX = "application/vnd.google-apps."

DEFAULT_PREVIEW_TTL_SECONDS = 900  # 15 minutes (§6.1)
MIN_QUOTA_HEADROOM_BYTES = 256 * 1024 * 1024  # 256 MiB (§6.1)
DEFAULT_MAX_ENUM_PAGES = 500
DEFAULT_LEASE_TTL_SECONDS = 120

VALID_ENCRYPTION_MODES = frozenset({"preserve", "encrypt_plaintext_only", "reencrypt_all"})
VALID_TRANSPORTS = frozenset({"local", "colab_cpu"})
VALID_SOURCE_DISPOSITIONS = frozenset({"keep", "trash_after_verify"})
VALID_OUTPUTS_FILTERS = frozenset({"all", "favorites", "none"})
VALID_MODELS_WITH_SOURCE_POLICIES = frozenset({"convert_to_remote_only", "copy_files", "skip"})

ACTIVE_GUARD_PHASES = frozenset({"active", "paused", "publishing", "cutting_over", "validating", "repair_required"})
PUBLISH_LOCKED_PHASES = frozenset({"publishing", "cutting_over", "validating", "repair_required"})
PAUSED_BLOCKED_OPERATIONS = frozenset(
    {"account_mutation", "encryption_config", "staging_cleanup", "governance_cleanup", "migration_start"}
)

TERMINAL_JOB_STATES = frozenset({"completed", "completed_with_errors", "cancelled", "failed", "copy_verified"})

_STAGE_ORDER = {
    "disabled": -1,
    "phase0": 0,
    "phase1a": 1,
    "phase1b": 2,
    "phase2": 3,
    "phase3": 4,
    "phase4": 5,
}


def current_migration_stage(override: str | None = None) -> str:
    raw = (
        override
        if override is not None
        else os.getenv(MIGRATION_STAGE_ENV, DEFAULT_MIGRATION_STAGE)
    )
    cleaned = str(raw or DEFAULT_MIGRATION_STAGE).strip().lower()
    return cleaned if cleaned in _STAGE_ORDER else DEFAULT_MIGRATION_STAGE


def get_migration_capabilities(stage: str | None = None) -> dict[str, Any]:
    """Return active feature flags enforced simultaneously by HTTP routes and UI (§8)."""
    from .drive_account_migration_cleanup import (
        is_source_cleanup_feature_toggle_enabled as _is_source_cleanup_toggle_enabled,
    )
    from .drive_account_migration_colab import is_colab_cpu_feature_toggle_enabled

    resolved = current_migration_stage(stage)
    level = _STAGE_ORDER.get(resolved, 0)
    cleanup_toggle = _is_source_cleanup_toggle_enabled()
    return {
        "stage": resolved,
        "preview_enabled": level >= 0,
        "copy_enabled": level >= 1,
        "copy_only_mode": level == 1,
        "cutover_enabled": level >= 2,
        "extended_assets_enabled": level >= 3,
        "colab_cpu_enabled": (level >= 4) and is_colab_cpu_feature_toggle_enabled(),
        "source_trash_enabled": (level >= 5) and cleanup_toggle,
        "permanent_delete_enabled": (level >= 5) and cleanup_toggle,
    }


def require_migration_capability(capability: str, *, stage: str | None = None) -> None:
    caps = get_migration_capabilities(stage)
    if not caps.get(capability, False):
        raise APIError(
            "MIGRATION_PHASE_DISABLED",
            f"当前迁移阶段（{caps['stage']}）尚未开放能力「{capability}」，已拒绝执行",
            403,
        )


def _store_of(store_or_repo) -> Store:
    return getattr(store_or_repo, "store", store_or_repo)


def _as_utc(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def _sha256_json(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Persistent Owner-Level Concurrency Guard & Publish Protection (§4.2)
# ---------------------------------------------------------------------------


def get_active_migration_guard(store_or_repo, owner_id: str) -> dict[str, Any] | None:
    """Return the active cross-account migration guard row for ``owner_id`` if present."""
    owner = str(owner_id or "").strip()
    if not owner:
        return None
    store = _store_of(store_or_repo)
    if not hasattr(store, "Session"):
        return None
    with store.db_lock(), store.Session() as session:
        row = session.get(DriveAccountMigrationGuardRow, owner)
        if row is None:
            return None
        return {
            "owner_id": row.owner_id,
            "job_id": row.job_id,
            "source_account_id": row.source_account_id,
            "target_account_id": row.target_account_id,
            "subdir": row.subdir,
            "guard_phase": row.guard_phase,
            "publish_scope": dict(row.publish_scope_json) if isinstance(row.publish_scope_json, dict) else None,
            "version": int(row.version or 0),
            "created_at": utc_isoformat(row.created_at),
            "updated_at": utc_isoformat(row.updated_at),
        }


def assert_no_active_account_migration(
    store_or_repo,
    owner_id: str,
    *,
    account_id: str | None = None,
    subdir: str | None = None,
    operation: str = "write",
) -> None:
    """Enforce cross-account migration mutual exclusion at write entrypoints (§4.2).

    - ``operation='credential_revoke'`` is NEVER blocked; revoking OAuth stops the migration instead.
    - During ``paused`` (pre-publish): ordinary ``business_write`` may resume, while
      account rebinding, encryption config/key changes, governance cleanup, and staging cleanup
      remain blocked.
    - During ``active`` / ``publishing`` / ``cutting_over`` / ``validating`` / ``repair_required``:
      all conflicting writes are blocked.
    """
    if operation == "credential_revoke":
        return
    guard = get_active_migration_guard(store_or_repo, owner_id)
    if guard is None:
        return
    phase = str(guard.get("guard_phase") or "active")
    if phase == "paused":
        if operation in PAUSED_BLOCKED_OPERATIONS:
            raise APIError(
                "ACCOUNT_MIGRATION_IN_PROGRESS",
                f"当前存在暂停中的跨账号 Drive 迁移作业（{guard['job_id']}），禁止执行 {operation}",
                409,
            )
        return
    if account_id is not None:
        acct = str(account_id).strip()
        if acct and acct not in {guard["source_account_id"], guard["target_account_id"]}:
            if operation not in {"account_mutation", "migration_start"}:
                return
    if subdir is not None and str(subdir).strip() and str(subdir).strip() != guard["subdir"]:
        if operation not in {"account_mutation", "migration_start", "governance_cleanup"}:
            return
    raise APIError(
        "ACCOUNT_MIGRATION_IN_PROGRESS",
        f"当前存在进行中的跨账号 Drive 迁移作业（{guard['job_id']}，阶段：{phase}），请等待完成或取消后再操作",
        409,
    )


def assert_target_not_publish_guarded(
    store_or_repo,
    owner_id: str,
    account_id: str | None,
    subdir: str | None = None,
    *,
    for_read: bool = False,
) -> None:
    """Block business reads/writes on target B while restart-safe publish protection is active (§4.2, §4.5).

    - When ``for_read=False`` (default): blocks all ``PUBLISH_LOCKED_PHASES``.
    - When ``for_read=True``: blocks pre-commit publish phases (``publishing``, ``cutting_over``,
      and uncommitted ``repair_required``) so half-published files on B are never visible (§1.3 #2, §4.2),
      while allowing post-commit validation reads on B during ``validating`` and post-commit ``repair_required`` (§4.5).
    """
    guard = get_active_migration_guard(store_or_repo, owner_id)
    if guard is None:
        return
    phase = str(guard.get("guard_phase") or "")
    if phase not in PUBLISH_LOCKED_PHASES:
        return
    if account_id is not None and str(account_id).strip() != guard["target_account_id"]:
        return
    if subdir is not None and str(subdir).strip() and str(subdir).strip() != guard["subdir"]:
        return
    if for_read:
        if phase == "validating":
            return
        if phase == "repair_required":
            pub_scope = guard.get("publish_scope") or {}
            if pub_scope.get("committed") is True:
                return
            store = _store_of(store_or_repo)
            if hasattr(store, "Session"):
                with store.db_lock(), store.Session() as session:
                    jrow = session.get(DriveAccountMigrationJobRow, str(guard["job_id"]))
                    if jrow is not None and jrow.cutover_committed_at is not None:
                        return
    raise APIError(
        "TARGET_PUBLISH_PROTECTED",
        f"目标 Drive 账号正在执行迁移发布或验收保护（作业 {guard['job_id']}，阶段：{phase}），暂不可执行普通访问",
        409,
    )


def assert_native_session_allowed_under_migration(
    store_or_repo,
    owner_id: str,
    *,
    drive_account_ids: list[str] | set[str] | None = None,
    subdir: str | None = None,
    validation_job_id: str | None = None,
) -> dict[str, Any] | None:
    """Enforce native GPU session admission rules under cross-account migration (§4.2, §4.5).

    - ``paused`` (pre-publish): ordinary business sessions may proceed.
    - ``validating``: ONLY a session explicitly bound to ``validation_job_id == guard['job_id']``
      and exclusively targeting ``guard['target_account_id']`` is permitted (§4.5).
    - All other active migration phases block native sessions.
    """
    guard = get_active_migration_guard(store_or_repo, owner_id)
    if guard is None:
        return None
    phase = str(guard.get("guard_phase") or "active")
    if phase == "paused":
        return None
    val_jid = str(validation_job_id or "").strip()
    target_acct = str(guard["target_account_id"])
    resolved_subdir = str(subdir or native_drive_subdir()).strip()
    if (
        phase == "validating"
        and val_jid
        and val_jid == str(guard["job_id"])
        and resolved_subdir == str(guard["subdir"])
    ):
        accts = {str(a).strip() for a in (drive_account_ids or []) if str(a).strip()}
        if accts == {target_acct}:
            return guard
        raise APIError(
            "ACCOUNT_MIGRATION_VALIDATION_MISMATCH",
            f"迁移验收算力会话只能挂载目标账号 {target_acct}，已拒绝绑定其他存储账号",
            409,
        )
    raise APIError(
        "ACCOUNT_MIGRATION_IN_PROGRESS",
        f"当前存在进行中的跨账号 Drive 迁移作业（{guard['job_id']}，阶段：{phase}），禁止启动普通原生算力会话",
        409,
    )


def record_validation_gpu_session(
    store_or_repo,
    owner_id: str,
    job_id: str,
    *,
    runtime_job_id: str,
    account_id: str | None = None,
) -> None:
    """Record a user-triggered GPU validation session on a post-cutover migration job (§4.5)."""
    store = _store_of(store_or_repo)
    if not hasattr(store, "Session"):
        return
    now = utcnow()
    with store.db_lock(), store.Session.begin() as session:
        store.begin_immediate(session)
        jrow = session.scalar(
            select(DriveAccountMigrationJobRow)
            .where(
                DriveAccountMigrationJobRow.id == str(job_id),
                DriveAccountMigrationJobRow.owner_id == str(owner_id),
            )
            .with_for_update()
        )
        if jrow is None:
            return
        val_doc = dict(jrow.validation_json or {})
        sessions = list(val_doc.get("gpu_validation_sessions") or [])
        sessions.append(
            {
                "runtime_job_id": str(runtime_job_id),
                "compute_account_id": account_id,
                "target_account_id": jrow.target_account_id,
                "triggered_at": utc_isoformat(now),
            }
        )
        val_doc["gpu_validation_sessions"] = sessions[-20:]
        jrow.validation_json = val_doc
        jrow.updated_at = now


def stop_migration_on_credential_revoke(
    store_or_repo,
    owner_id: str,
    account_id: str | None,
    *,
    purpose: str = "drive",
) -> bool:
    """Immediately fence/pause an active migration when the user revokes OAuth credentials (§3.3, §4.2).

    Never blocks credential revocation itself, immediately fences active Colab CPU relay leases,
    and never drops uncommitted publish protection on B.
    """
    owner = str(owner_id or "").strip()
    acct = str(account_id or "").strip()
    if not owner or not acct:
        return False
    store = _store_of(store_or_repo)
    if not hasattr(store, "Session"):
        return False
    now = utcnow()
    stopped_job_id: str | None = None
    with store.db_lock(), store.Session.begin() as session:
        store.begin_immediate(session)
        guard = session.get(DriveAccountMigrationGuardRow, owner)
        if guard is None:
            return False
        job = session.scalar(
            select(DriveAccountMigrationJobRow)
            .where(
                DriveAccountMigrationJobRow.id == guard.job_id,
                DriveAccountMigrationJobRow.owner_id == owner,
            )
            .with_for_update()
        )
        if job is None or job.state in TERMINAL_JOB_STATES:
            return False

        opts_j = dict(job.options_json or {})
        eff_colab_acct = str(opts_j.get("effective_colab_account_id") or opts_j.get("colab_account_id") or "").strip()
        if purpose == "colab":
            if acct != eff_colab_acct or opts_j.get("transport") != "colab_cpu" or job.state not in {"queued", "preparing", "running"}:
                return False
        else:
            if acct not in {guard.source_account_id, guard.target_account_id}:
                return False

        stopped_job_id = job.id
        # Fence any in-flight worker immediately
        job.lease_epoch = int(job.lease_epoch or 0) + 1
        job.lease_token = None
        job.lease_until = None
        prog = dict(job.progress_json or {})
        prog["revoked_account_id"] = acct
        prog["revoked_purpose"] = purpose
        if job.state in {"queued", "preparing", "running"}:
            items = list(
                session.scalars(
                    select(DriveAccountMigrationItemRow).where(DriveAccountMigrationItemRow.job_id == job.id)
                ).all()
            )
            for it in items:
                if it.state == "in_progress":
                    it.state = "pending"
                    it.updated_at = now
            job.paused_from_state = job.state
            job.state = "paused"
            prog["stage"] = "paused"
            prog["pause_reason"] = "CREDENTIAL_REVOKED"
            auth_label = "Colab 算力" if purpose == "colab" else "Google Drive"
            prog["pause_message"] = f"账号 {acct} 的 {auth_label} 授权已被撤销，迁移已立即暂停"
            if guard.guard_phase == "active":
                guard.guard_phase = "paused"
                guard.version = int(guard.version or 0) + 1
                guard.updated_at = now
        elif job.state in {"publishing", "cutting_over"} and job.cutover_committed_at is None:
            # Keep publish protection locked on B while marking uncommitted repair_required!
            job.state = "repair_required"
            prog["stage"] = "repair_required"
            prog["pause_reason"] = "CREDENTIAL_REVOKED"
            prog["pause_message"] = f"发布切流期间账号 {acct} 授权被撤销，已保持目标隔离并等待修复对账"
            guard.guard_phase = "repair_required"
            guard.publish_scope_json = {**(guard.publish_scope_json or {}), "committed": False}
            guard.version = int(guard.version or 0) + 1
            guard.updated_at = now
        job.progress_json = prog
        job.version = int(job.version or 0) + 1
        job.updated_at = now

    if stopped_job_id:
        from .drive_account_migration_colab import mark_migration_relay_instances_stopping

        with contextlib.suppress(Exception):
            mark_migration_relay_instances_stopping(Repository(store), owner, job_id=stopped_job_id)
    return True


def acquire_migration_guard_in_tx(
    session,
    *,
    owner_id: str,
    job_id: str,
    source_account_id: str,
    target_account_id: str,
    subdir: str,
    guard_phase: str = "active",
    publish_scope: dict[str, Any] | None = None,
    now: datetime | None = None,
) -> DriveAccountMigrationGuardRow:
    existing = session.get(DriveAccountMigrationGuardRow, owner_id)
    if existing is not None:
        raise APIError(
            "MIGRATION_ALREADY_ACTIVE",
            f"当前用户已有未结束的跨账号 Drive 迁移作业（{existing.job_id}），同一用户最多允许一个未结束作业",
            409,
        )
    ts = now or utcnow()
    row = DriveAccountMigrationGuardRow(
        owner_id=owner_id,
        job_id=job_id,
        source_account_id=source_account_id,
        target_account_id=target_account_id,
        subdir=subdir,
        guard_phase=guard_phase,
        publish_scope_json=dict(publish_scope) if isinstance(publish_scope, dict) else None,
        version=0,
        created_at=ts,
        updated_at=ts,
    )
    session.add(row)
    return row


def update_migration_guard_phase_in_tx(
    session,
    *,
    owner_id: str,
    job_id: str,
    guard_phase: str,
    publish_scope: dict[str, Any] | None = None,
    now: datetime | None = None,
) -> DriveAccountMigrationGuardRow:
    row = session.get(DriveAccountMigrationGuardRow, owner_id)
    if row is None or row.job_id != job_id:
        raise APIError("LEASE_LOST", "迁移作业持久化占位已丢失或不匹配，已停止推进", 409)
    row.guard_phase = guard_phase
    if publish_scope is not None:
        row.publish_scope_json = dict(publish_scope)
    row.version = int(row.version or 0) + 1
    row.updated_at = now or utcnow()
    return row


def release_migration_guard_in_tx(session, *, owner_id: str, job_id: str) -> bool:
    row = session.get(DriveAccountMigrationGuardRow, owner_id)
    if row is None or row.job_id != job_id:
        return False
    session.delete(row)
    return True


# ---------------------------------------------------------------------------
# Physical Drive Identity Binding & Complete Read-Only Enumeration (§1.2, §6.1)
# ---------------------------------------------------------------------------

_ENUM_FILE_FIELDS = (
    "nextPageToken,incompleteSearch,"
    "files(id,name,mimeType,size,quotaBytesUsed,parents,modifiedTime,version,headRevisionId,"
    "md5Checksum,sha256Checksum,trashed,explicitlyTrashed,ownedByMe,shared,driveId,"
    "permissions(id,type,role,emailAddress),capabilities(canDownload,canTrash,canDelete,canEdit),"
    "appProperties)"
)


def _fetch_drive_about(storage: DriveStorage) -> dict[str, Any]:
    try:
        resp = storage._request(
            "GET",
            storage.base_url + "/about",
            params={"fields": "user(permissionId,emailAddress,displayName),storageQuota,maxUploadSize"},
        )
    except Exception as exc:
        raise APIError(
            "PHYSICAL_ACCOUNT_CHANGED",
            f"无法验证物理 Drive 账号身份（about.get 失败）：{str(exc)[:160]}",
            409,
        ) from exc
    if resp.status_code in {401, 403}:
        raise APIError(
            "DRIVE_ACCOUNT_REAUTH_REQUIRED",
            f"物理 Drive 账号凭据已失效或权限不足（HTTP {resp.status_code}）",
            409,
        )
    if resp.status_code < 200 or resp.status_code >= 300:
        raise APIError(
            "IDENTITY_UNVERIFIABLE",
            f"物理 Drive 账号身份核验失败（HTTP {resp.status_code}）",
            502,
            retryable=True,
        )
    try:
        payload = storage._json(resp)
    except DriveError as exc:
        raise APIError("IDENTITY_UNVERIFIABLE", "Drive about.get 响应格式无效", 502) from exc
    return payload


def _parse_int_or_none(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        parsed = int(val)
        return parsed if parsed >= 0 else None
    except (TypeError, ValueError):
        return None


def _parse_quota_info(about_payload: dict[str, Any]) -> dict[str, Any]:
    quota = about_payload.get("storageQuota")
    max_upload = _parse_int_or_none(about_payload.get("maxUploadSize"))
    if not isinstance(quota, dict):
        return {
            "status": "unavailable",
            "limit": None,
            "usage": None,
            "usage_in_drive": None,
            "usage_in_drive_trash": None,
            "free_bytes": None,
            "max_upload_size": max_upload,
            "org_shared_pool": False,
        }
    limit = _parse_int_or_none(quota.get("limit"))
    usage = _parse_int_or_none(quota.get("usage"))
    usage_in_drive = _parse_int_or_none(quota.get("usageInDrive"))
    usage_in_trash = _parse_int_or_none(quota.get("usageInDriveTrash"))
    org_pool = bool(quota.get("usageInDrive") is not None and quota.get("limit") is not None and quota.get("orgSharedPool"))
    if limit is None and usage is not None:
        return {
            "status": "unlimited",
            "limit": None,
            "usage": usage,
            "usage_in_drive": usage_in_drive,
            "usage_in_drive_trash": usage_in_trash,
            "free_bytes": None,
            "max_upload_size": max_upload,
            "org_shared_pool": org_pool,
        }
    if limit is not None and usage is not None:
        return {
            "status": "known",
            "limit": limit,
            "usage": usage,
            "usage_in_drive": usage_in_drive,
            "usage_in_drive_trash": usage_in_trash,
            "free_bytes": max(0, limit - usage),
            "max_upload_size": max_upload,
            "org_shared_pool": org_pool,
        }
    return {
        "status": "incomplete",
        "limit": limit,
        "usage": usage,
        "usage_in_drive": usage_in_drive,
        "usage_in_drive_trash": usage_in_trash,
        "free_bytes": None,
        "max_upload_size": max_upload,
        "org_shared_pool": org_pool,
    }


def _has_external_sharing(meta: dict[str, Any], self_permission_id: str | None) -> bool:
    if meta.get("shared") is True:
        return True
    perms = meta.get("permissions")
    if isinstance(perms, list) and perms:
        for perm in perms:
            if not isinstance(perm, dict):
                return True
            pid = str(perm.get("id") or "").strip()
            ptype = str(perm.get("type") or "").strip().lower()
            prole = str(perm.get("role") or "").strip().lower()
            if ptype in {"anyone", "domain"}:
                return True
            if self_permission_id and pid and pid != self_permission_id:
                return True
            if not self_permission_id and prole != "owner":
                return True
    return False


def list_folder_children_complete(
    storage: DriveStorage,
    parent_id: str,
    *,
    include_trashed: bool = False,
    name_filter: str | None = None,
    folders_only: bool = False,
    max_pages: int = DEFAULT_MAX_ENUM_PAGES,
) -> list[dict[str, Any]]:
    """Complete paginated enumeration under ``parent_id``; fails closed on ``incompleteSearch`` or truncation."""
    clauses = [f"'{storage._q(parent_id)}' in parents"]
    if not include_trashed:
        clauses.append("trashed = false")
    if folders_only:
        clauses.append(f"mimeType = '{FOLDER_MIME}'")
    if name_filter is not None:
        clauses.append(f"name = '{storage._q(name_filter)}'")
    q = " and ".join(clauses)

    items: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    page_token: str | None = None
    for _page in range(max_pages):
        params: dict[str, str] = {
            "q": q,
            "pageSize": "1000",
            "fields": _ENUM_FILE_FIELDS,
        }
        if page_token:
            params["pageToken"] = page_token
        try:
            resp = storage._request("GET", storage.base_url + "/files", params=params)
        except Exception as exc:
            raise APIError(
                "INCOMPLETE_ENUMERATION",
                f"Drive 目录分页列举中断（parent={parent_id}）：{str(exc)[:140]}",
                502,
                retryable=True,
            ) from exc
        if resp.status_code in {401, 403}:
            raise APIError(
                "DRIVE_ACCOUNT_REAUTH_REQUIRED",
                f"Drive 列举权限不足或凭据已失效（HTTP {resp.status_code}）",
                409,
            )
        if resp.status_code < 200 or resp.status_code >= 300:
            raise APIError(
                "INCOMPLETE_ENUMERATION",
                f"Drive 目录分页列举失败（HTTP {resp.status_code}）",
                502,
                retryable=True,
            )
        payload = storage._json(resp)
        if payload.get("incompleteSearch") is True:
            raise APIError(
                "INCOMPLETE_ENUMERATION",
                f"Drive API 返回 incompleteSearch=true（parent={parent_id}），禁止基于不完整清单继续",
                409,
            )
        batch = payload.get("files")
        if not isinstance(batch, list):
            raise APIError("INCOMPLETE_ENUMERATION", "Drive 目录列举响应缺少 files 列表", 502)
        for row in batch:
            if not isinstance(row, dict):
                continue
            fid = str(row.get("id") or "").strip()
            if fid and fid not in seen_ids:
                seen_ids.add(fid)
                items.append(row)
        next_tok = payload.get("nextPageToken")
        if not next_tok:
            return items
        if not isinstance(next_tok, str) or next_tok == page_token:
            raise APIError("INCOMPLETE_ENUMERATION", "Drive 分页游标异常，无法证明列举完整", 502)
        page_token = next_tok

    raise APIError(
        "INCOMPLETE_ENUMERATION",
        f"Drive 目录分页超出安全上限（{max_pages} 页），已阻断以防截断",
        409,
    )


def probe_physical_drive_identity(
    storage: DriveStorage,
    owner_id: str,
    *,
    subdir: str,
    oauth_config_id: str | None = None,
    is_target: bool = False,
) -> dict[str, Any]:
    """Strictly read-only probe of a physical Drive account's identity, quota, and Studio folder chain.

    NEVER creates folders or writes to Drive (§1.2, §6.1).
    """
    about = _fetch_drive_about(storage)
    user = about.get("user") if isinstance(about.get("user"), dict) else {}
    permission_id = str(user.get("permissionId") or "").strip()
    if not permission_id:
        raise APIError(
            "IDENTITY_UNVERIFIABLE",
            "Drive about.get 未返回可验证的 Google 用户 permissionId，已阻断",
            409,
        )

    quota = _parse_quota_info(about)
    blockers: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    shared_folders: list[dict[str, Any]] = []

    chain_names = ("AI-Studio", owner_id, subdir)
    verified_folders: dict[str, str | None] = {
        "ai_studio_id": None,
        "owner_folder_id": None,
        "subdir_folder_id": None,
    }
    key_names = ("ai_studio_id", "owner_folder_id", "subdir_folder_id")

    parent_id = "root"
    nearest_parent_id = "root"
    missing_segments: list[str] = []

    for idx, seg in enumerate(chain_names):
        matches = list_folder_children_complete(
            storage,
            parent_id,
            include_trashed=False,
            name_filter=seg,
            folders_only=False,
        )
        folder_matches = [m for m in matches if m.get("mimeType") == FOLDER_MIME]
        non_folder_matches = [m for m in matches if m.get("mimeType") != FOLDER_MIME]

        if non_folder_matches:
            blockers.append(
                {
                    "code": "CONFLICTING_NON_FOLDER_ENTRY",
                    "message": f"目录层级 {seg} 存在同名非目录项（共 {len(non_folder_matches)} 项），无法验证目录归属",
                    "segment": seg,
                    "parent_id": parent_id,
                }
            )
            break

        if len(folder_matches) > 1:
            blockers.append(
                {
                    "code": "DUPLICATE_FOLDER_CONFLICT",
                    "message": f"父目录 {parent_id} 下存在 {len(folder_matches)} 个同名目录「{seg}」，请先解决重名冲突",
                    "segment": seg,
                    "parent_id": parent_id,
                    "folder_ids": [str(m.get("id") or "") for m in folder_matches],
                }
            )
            break

        if not folder_matches:
            missing_segments = list(chain_names[idx:])
            break

        node = folder_matches[0]
        fid = str(node.get("id") or "").strip()
        if node.get("driveId"):
            blockers.append(
                {
                    "code": "SHARED_DRIVE_UNSUPPORTED",
                    "message": f"目录「{seg}」位于共享云端硬盘，不支持跨账号迁移",
                    "segment": seg,
                    "folder_id": fid,
                }
            )
            break
        if node.get("ownedByMe") is False:
            blockers.append(
                {
                    "code": "OWNERSHIP_UNVERIFIABLE",
                    "message": f"目录「{seg}」并非当前物理账号所有，已阻断",
                    "segment": seg,
                    "folder_id": fid,
                }
            )
            break
        if _has_external_sharing(node, permission_id):
            entry = {"segment": seg, "folder_id": fid, "name": seg}
            shared_folders.append(entry)
            if is_target:
                blockers.append(
                    {
                        "code": "SHARED_TARGET_BLOCKED",
                        "message": f"目标账号目录「{seg}」存在共享权限，首版要求目标目录有效权限仅含目标账号自身",
                        "segment": seg,
                        "folder_id": fid,
                    }
                )
            else:
                warnings.append(
                    {
                        "code": "SOURCE_FOLDER_SHARED",
                        "message": f"源账号目录「{seg}」存在既有共享权限，迁移不会复制或修改源端共享关系",
                        "segment": seg,
                        "folder_id": fid,
                    }
                )

        verified_folders[key_names[idx]] = fid
        nearest_parent_id = fid
        parent_id = fid

    return {
        "account_id": str(storage.account_id),
        "permission_id": permission_id,
        "oauth_config_id": oauth_config_id or "default",
        "subdir": subdir,
        "quota": quota,
        "folders": verified_folders,
        "folder_status": "missing" if missing_segments else "verified",
        "nearest_parent_id": nearest_parent_id,
        "missing_segments": missing_segments,
        "shared_folders": shared_folders,
        "blockers": blockers,
        "warnings": warnings,
    }


def verify_physical_identity_unchanged(
    storage: DriveStorage,
    expected_identity: dict[str, Any],
) -> dict[str, Any]:
    """Re-verify ``about.get`` against a frozen identity snapshot; fail closed if principal changed (T01)."""
    expected_acct = str(expected_identity.get("account_id") or "").strip()
    expected_pid = str(expected_identity.get("permission_id") or "").strip()
    actual_acct = str(getattr(storage, "account_id", "") or "").strip()
    if not expected_acct or not expected_pid or actual_acct != expected_acct:
        raise APIError(
            "PHYSICAL_ACCOUNT_CHANGED",
            "物理存储客户端绑定的账号 ID 与预演快照不一致",
            409,
        )
    about = _fetch_drive_about(storage)
    user = about.get("user") if isinstance(about.get("user"), dict) else {}
    actual_pid = str(user.get("permissionId") or "").strip()
    if not actual_pid or actual_pid != expected_pid:
        raise APIError(
            "PHYSICAL_ACCOUNT_CHANGED",
            "Google Drive 账号主体（permissionId）已变化或无法证明一致，已停止迁移",
            409,
        )
    return {
        "account_id": actual_acct,
        "permission_id": actual_pid,
        "quota": _parse_quota_info(about),
    }


# ---------------------------------------------------------------------------
# Eligibility & Read-Only Preview Engine (§2, §6.1, §7.1)
# ---------------------------------------------------------------------------


def _normalize_preview_options(raw_options: dict[str, Any] | None) -> dict[str, Any]:
    opts = dict(raw_options or {})
    encryption_mode = str(opts.get("encryption_mode") or "preserve").strip().lower()
    if encryption_mode not in VALID_ENCRYPTION_MODES:
        raise APIError("VALIDATION_ERROR", f"无效的 encryption_mode：{encryption_mode}", 422)
    transport = str(opts.get("transport") or "local").strip().lower()
    if transport not in VALID_TRANSPORTS:
        raise APIError("VALIDATION_ERROR", f"无效的 transport：{transport}", 422)
    source_disposition = str(opts.get("source_disposition") or "keep").strip().lower()
    if source_disposition not in VALID_SOURCE_DISPOSITIONS:
        raise APIError("VALIDATION_ERROR", f"无效的 source_disposition：{source_disposition}", 422)

    raw_scope = opts.get("include_scope", {})
    if not isinstance(raw_scope, dict):
        raise APIError("VALIDATION_ERROR", "include_scope 必须为对象", 422)
    # Older wizards sent the filter as native_outputs. Never expand a supplied
    # restriction to "all" when reading a legacy or ambiguous request.
    filters = [
        str(source["outputs_filter"]).strip().lower()
        for source in (raw_scope, opts)
        if "outputs_filter" in source
    ]
    legacy_outputs = raw_scope.get("native_outputs")
    if isinstance(legacy_outputs, str):
        filters.append(legacy_outputs.strip().lower())
    elif "native_outputs" in raw_scope and not isinstance(legacy_outputs, bool):
        raise APIError("VALIDATION_ERROR", "native_outputs 必须为布尔值或作品范围", 422)
    outputs_filter = filters[0] if filters else ("none" if legacy_outputs is False else "all")
    if outputs_filter not in VALID_OUTPUTS_FILTERS or len(set(filters)) > 1 or (
        isinstance(legacy_outputs, bool) and legacy_outputs != (outputs_filter != "none")
    ):
        raise APIError("VALIDATION_ERROR", "作品范围无效或存在冲突", 422)
    models_policy = str(
        raw_scope.get("models_with_source_policy")
        or opts.get("models_with_source_policy")
        or "convert_to_remote_only"
    ).strip().lower()
    if models_policy not in VALID_MODELS_WITH_SOURCE_POLICIES:
        raise APIError("VALIDATION_ERROR", f"无效的 models_with_source_policy：{models_policy}", 422)

    rebind_source = opts.get("rebind_source_account_delegation", True)
    if not isinstance(rebind_source, bool):
        raise APIError("VALIDATION_ERROR", "rebind_source_account_delegation 必须为布尔值", 422)
    switch_default_storage = opts.get("switch_default_storage", True)
    if not isinstance(switch_default_storage, bool):
        raise APIError("VALIDATION_ERROR", "switch_default_storage 必须为布尔值", 422)

    raw_target_write_policy = opts.get("target_new_write_encryption")
    if raw_target_write_policy is not None and not isinstance(raw_target_write_policy, bool):
        raise APIError("VALIDATION_ERROR", "target_new_write_encryption 必须为布尔值或 null", 422)

    raw_dataset_ids = raw_scope.get("dataset_ids", opts.get("dataset_ids"))
    dataset_ids = (
        sorted({str(did).strip() for did in raw_dataset_ids if isinstance(did, str) and did.strip()})
        if isinstance(raw_dataset_ids, list)
        else []
    )

    exclude_unreadable_opt = opts.get(
        "exclude_unreadable_optional",
        raw_scope.get("exclude_unreadable_optional", False),
    )
    if not isinstance(exclude_unreadable_opt, bool):
        raise APIError("VALIDATION_ERROR", "exclude_unreadable_optional 必须为布尔值", 422)

    raw_excluded_ids = opts.get("excluded_file_ids", raw_scope.get("excluded_file_ids"))
    if raw_excluded_ids is not None and (
        not isinstance(raw_excluded_ids, list)
        or not all(isinstance(fid, str) for fid in raw_excluded_ids)
    ):
        raise APIError("VALIDATION_ERROR", "excluded_file_ids 必须为字符串数组", 422)
    excluded_file_ids = (
        sorted({fid.strip() for fid in raw_excluded_ids if fid.strip()})
        if isinstance(raw_excluded_ids, list)
        else []
    )

    if "rebind_compute_account_ids" in opts and "rebind_account_ids" in opts:
        if opts["rebind_compute_account_ids"] != opts["rebind_account_ids"]:
            raise APIError("VALIDATION_ERROR", "算力账号改绑清单存在冲突", 422)
    raw_rebind_ids = opts.get("rebind_account_ids", opts.get("rebind_compute_account_ids"))
    if raw_rebind_ids is not None and (
        not isinstance(raw_rebind_ids, list)
        or not all(isinstance(aid, str) for aid in raw_rebind_ids)
    ):
        raise APIError("VALIDATION_ERROR", "rebind_account_ids 必须为字符串数组", 422)
    explicit_rebind_ids = (
        sorted({aid.strip() for aid in raw_rebind_ids if aid.strip()})
        if isinstance(raw_rebind_ids, list)
        else None
    )

    confirm_target_config_impact = bool(opts.get("confirm_target_config_impact", False))
    require_cutover = bool(opts.get("require_cutover", False))

    raw_colab_acct = opts.get("colab_account_id")
    if raw_colab_acct is None or raw_colab_acct == "":
        colab_account_id = None
    elif isinstance(raw_colab_acct, str) and raw_colab_acct.strip():
        colab_account_id = raw_colab_acct.strip()
    else:
        raise APIError("VALIDATION_ERROR", "colab_account_id 必须为字符串或 null", 422)

    raw_threshold = opts.get("small_file_local_threshold_mb", 4)
    if isinstance(raw_threshold, bool) or not isinstance(raw_threshold, int) or raw_threshold < 0:
        raise APIError("VALIDATION_ERROR", "small_file_local_threshold_mb 必须为非负整数", 422)

    return {
        "encryption_mode": encryption_mode,
        "transport": transport,
        "colab_account_id": colab_account_id if transport == "colab_cpu" else None,
        "source_disposition": source_disposition,
        "rebind_source_account_delegation": rebind_source,
        "rebind_account_ids": explicit_rebind_ids,
        "switch_default_storage": switch_default_storage,
        "target_new_write_encryption": raw_target_write_policy,
        "confirm_target_config_impact": confirm_target_config_impact,
        "require_cutover": require_cutover,
        "exclude_unreadable_optional": exclude_unreadable_opt,
        "excluded_file_ids": excluded_file_ids,
        "small_file_local_threshold_mb": raw_threshold,
        "include_scope": {
            "native_workspace": True,  # Mandatory (§2.2)
            "native_plugins": bool(raw_scope.get("native_plugins", True)),
            "native_outputs": outputs_filter != "none",
            "outputs_filter": outputs_filter,
            "native_input": bool(raw_scope.get("native_input", False)),
            "models_unlinked": bool(raw_scope.get("models_unlinked", True)),
            "models_with_source_policy": models_policy,
            "datasets": bool(raw_scope.get("datasets", False)),
            "dataset_ids": dataset_ids,
        },
    }


ENCRYPTABLE_CATEGORIES: frozenset[str] = frozenset(
    {"output", "workflow", "archived", "warmup", "input", "user"}
)


def _encrypted_category_target_dir(category: str, created_time: str | None = None) -> str:
    if category == "output":
        month = None
        if isinstance(created_time, str) and len(created_time) >= 7 and created_time[4] == "-":
            cand = created_time[:7]
            if cand[:4].isdigit() and cand[5:7].isdigit() and 1 <= int(cand[5:7]) <= 12:
                month = cand
        if not month:
            month = datetime.now(timezone.utc).strftime("%Y-%m")
        return f"output/_enc/{month}"
    if category == "workflow":
        return "user/_enc_workflows"
    if category == "archived":
        return "workflows-archived/_enc"
    if category == "warmup":
        return "warmup/_enc"
    if category == "input":
        return "input/_enc"
    if category == "user":
        return "user/_enc"
    raise APIError("VALIDATION_ERROR", f"不支持的加密目录类别：{category}", 422)


def _classify_native_relpath(relpath: str, fallback_category: str) -> tuple[str, bool, str]:
    """Map a ``<subdir>``-relative path to ``(category, in_managed_enc_dir, category_relpath)``."""
    parts = [seg for seg in relpath.strip("/").split("/") if seg]
    if len(parts) < 2:
        return fallback_category, False, relpath.strip("/")
    head = parts[0]
    rest = parts[1:]

    if head == "output":
        if rest[0] == "_enc" and len(rest) >= 2:
            return "output", True, "/".join(rest[1:])
        return "output", False, "/".join(rest)

    if head == "workflows-archived":
        if rest[0] == "_enc" and len(rest) >= 2:
            return "archived", True, "/".join(rest[1:])
        return "archived", False, "/".join(rest)

    if head == "warmup":
        if rest[0] == "_enc" and len(rest) >= 2:
            return "warmup", True, "/".join(rest[1:])
        return "warmup", False, "/".join(rest)

    if head == "input":
        if rest[0] == "_enc" and len(rest) >= 2:
            return "input", True, "/".join(rest[1:])
        return "input", False, "/".join(rest)

    if head == "user":
        if rest[0] == "_enc_workflows" and len(rest) >= 2:
            return "workflow", True, "/".join(rest[1:])
        if rest[0] == "_enc" and len(rest) >= 2:
            return "user", True, "/".join(rest[1:])
        if len(rest) >= 3 and rest[0] == "default" and rest[1] == "workflows":
            return "workflow", False, "/".join(rest[2:])
        return "user", False, "/".join(rest)

    return fallback_category, False, "/".join(rest)


def _is_native_reserved_collision(parent_rel: str, file_name: str) -> bool:
    segs = [s for s in parent_rel.strip("/").split("/") if s]
    if not segs and file_name == STAGING_RESERVED_DIR:
        return True
    if len(segs) == 1:
        top = segs[0]
        if top in {"output", "workflows-archived", "warmup", "input"} and file_name == "_enc":
            return True
        if top == "user" and file_name in {"_enc", "_enc_workflows"}:
            return True
    return False


def _supersedes_matches_plain_entry(
    sup: Any,
    plain_entry: dict[str, Any],
    *,
    scope: VaultScope,
) -> bool:
    if not isinstance(sup, dict):
        return False
    if str(sup.get("file_id") or "") != str(plain_entry.get("old_file_id") or ""):
        return False
    sup_scope = sup.get("scope_digest")
    if sup_scope and str(sup_scope) != scope.digest:
        return False
    sup_cat = sup.get("cat") or sup.get("category")
    if sup_cat and str(sup_cat) != str(plain_entry.get("category") or ""):
        return False
    sup_rel = sup.get("relpath")
    if sup_rel and str(sup_rel) != str(plain_entry.get("logical_relpath") or ""):
        return False
    raw_meta = (plain_entry.get("meta_json") or {}).get("raw_drive_meta") or {
        "version": plain_entry.get("source_version"),
        "headRevisionId": plain_entry.get("source_revision"),
    }
    if not supersedes_version_matches(raw_meta, sup):
        return False
    sup_md5 = sup.get("md5") or sup.get("remote_md5")
    actual_md5 = (plain_entry.get("meta_json") or {}).get("md5")
    if sup_md5 and str(sup_md5).lower() != str(actual_md5 or "").lower():
        return False
    sup_size = sup.get("size")
    if sup_size is not None and int(sup_size) != int(plain_entry.get("source_size") or 0):
        return False
    sup_ver = sup.get("version") or sup.get("remote_version")
    return bool(sup_ver not in (None, "", "unversioned") or sup_md5)


def _walk_subtree_files_readonly(
    storage: DriveStorage,
    root_folder_id: str,
    *,
    bucket: str,
    category: str,
    prefix: str,
    self_permission_id: str | None,
    max_depth: int = 12,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Read-only recursive enumeration with duplicate-folder, shortcut, and sharing checks."""
    files_out: list[dict[str, Any]] = []
    blockers: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    stack: list[tuple[str, str, int]] = [(root_folder_id, prefix.strip("/"), 0)]
    visited_folders: set[str] = {root_folder_id}

    while stack:
        folder_id, rel_prefix, depth = stack.pop()
        if depth > max_depth:
            blockers.append(
                {
                    "code": "MAX_DEPTH_EXCEEDED",
                    "message": f"目录深度超过安全上限（{max_depth}）：{rel_prefix or bucket}",
                    "path": rel_prefix,
                }
            )
            continue
        children = list_folder_children_complete(storage, folder_id, include_trashed=False)
        folder_names: dict[str, list[str]] = {}
        file_names: dict[str, list[str]] = {}
        for child in children:
            cid = str(child.get("id") or "").strip()
            cname = str(child.get("name") or "").strip()
            cmime = str(child.get("mimeType") or "")
            if not cid or not cname:
                continue
            if cname == STAGING_RESERVED_DIR:
                continue
            child_rel = f"{rel_prefix}/{cname}" if rel_prefix else cname
            if child.get("driveId"):
                blockers.append(
                    {
                        "code": "SHARED_DRIVE_UNSUPPORTED",
                        "message": f"对象「{child_rel}」位于共享云端硬盘，禁止自动迁移",
                        "file_id": cid,
                        "path": child_rel,
                    }
                )
                continue
            if cmime == SHORTCUT_MIME:
                warnings.append(
                    {
                        "code": "SHORTCUT_EXCLUDED",
                        "message": f"快捷方式「{child_rel}」已排除，不会自动跟随",
                        "file_id": cid,
                        "path": child_rel,
                    }
                )
                continue
            if cmime == FOLDER_MIME:
                folder_names.setdefault(cname, []).append(cid)
                if cid not in visited_folders:
                    visited_folders.add(cid)
                    stack.append((cid, child_rel, depth + 1))
                continue
            if cmime.startswith(GOOGLE_APPS_MIME_PREFIX):
                warnings.append(
                    {
                        "code": "GOOGLE_NATIVE_DOC_EXCLUDED",
                        "message": f"Google 原生文档「{child_rel}」已排除，不会自动转换",
                        "file_id": cid,
                        "path": child_rel,
                    }
                )
                continue

            if _is_native_reserved_collision(rel_prefix, cname):
                blockers.append(
                    {
                        "code": "CONFLICTING_NON_FOLDER_ENTRY",
                        "message": f"用户文件与受管保留目录重名：{child_rel}",
                        "file_id": cid,
                        "path": child_rel,
                    }
                )
                continue

            resolved_cat, in_enc_dir, logical_rel = _classify_native_relpath(child_rel, category)
            app_props = child.get("appProperties") if isinstance(child.get("appProperties"), dict) else {}
            is_enc = in_enc_dir or drive_encrypted_reader.is_encrypted_drive_candidate(
                name=cname,
                parent_relpath=rel_prefix,
                app_properties=app_props,
            )
            if not is_enc and resolved_cat in ENCRYPTABLE_CATEGORIES and _is_excluded_plaintext_name(cname):
                continue

            file_names.setdefault(cname, []).append(cid)
            if child.get("ownedByMe") is False:
                blockers.append(
                    {
                        "code": "OWNERSHIP_UNVERIFIABLE",
                        "message": f"文件「{child_rel}」非当前物理账号所有，无法验证归属",
                        "file_id": cid,
                        "path": child_rel,
                    }
                )
                continue
            if _has_external_sharing(child, self_permission_id):
                warnings.append(
                    {
                        "code": "SOURCE_FILE_SHARED",
                        "message": f"源文件「{child_rel}」存在既有共享权限，迁移不会修改或复制共享关系",
                        "file_id": cid,
                        "path": child_rel,
                    }
                )
            files_out.append(
                {
                    "old_file_id": cid,
                    "bucket": bucket,
                    "category": resolved_cat,
                    "in_managed_enc_dir": in_enc_dir,
                    "logical_relpath": logical_rel,
                    "parent_relpath": rel_prefix,
                    "source_parent_id": folder_id,
                    "source_name": cname,
                    "source_relpath": child_rel,
                    "source_version": str(child.get("version") or "") or None,
                    "source_revision": str(child.get("headRevisionId") or "") or None,
                    "source_digest": str(child.get("sha256Checksum") or child.get("md5Checksum") or "") or None,
                    "source_size": _parse_int_or_none(child.get("size")) or 0,
                    "source_encrypted": is_enc,
                    "source_key_id": str(app_props.get("cgs_kid") or "").strip() or None,
                    "target_path": child_rel,
                    "meta_json": {
                        "mime_type": cmime,
                        "md5": child.get("md5Checksum"),
                        "sha256": child.get("sha256Checksum"),
                        "logical_relpath": logical_rel,
                        "parent_relpath": rel_prefix,
                        "created_time": child.get("createdTime"),
                        "modified_time": child.get("modifiedTime"),
                        "app_properties": dict(app_props),
                        "can_download": (child.get("capabilities") or {}).get("canDownload", True),
                        "can_trash": (child.get("capabilities") or {}).get("canTrash", True),
                    },
                    "_raw_drive_meta": dict(child),
                }
            )

        for dup_name, dup_ids in folder_names.items():
            if len(dup_ids) > 1:
                blockers.append(
                    {
                        "code": "DUPLICATE_FOLDER_CONFLICT",
                        "message": f"目录 {rel_prefix or bucket} 下存在 {len(dup_ids)} 个同名子目录「{dup_name}」",
                        "folder_ids": dup_ids,
                        "path": f"{rel_prefix}/{dup_name}" if rel_prefix else dup_name,
                    }
                )
        for dup_name, dup_ids in file_names.items():
            if len(dup_ids) > 1:
                blockers.append(
                    {
                        "code": "DUPLICATE_FILE_CONFLICT",
                        "message": f"目录 {rel_prefix or bucket} 下存在 {len(dup_ids)} 个同名文件「{dup_name}」",
                        "file_ids": dup_ids,
                        "path": f"{rel_prefix}/{dup_name}" if rel_prefix else dup_name,
                    }
                )

    return files_out, blockers, warnings


def get_migration_eligibility(
    repo: Repository,
    owner_id: str,
    *,
    subdir: str | None = None,
    stage: str | None = None,
    allow_custom_colab_provider: bool = False,
) -> dict[str, Any]:
    """Return physical Drive accounts, delegation topology, encryption status, phase capabilities, and Colab CPU readiness (§7.2)."""
    from .drive_account_migration_colab import evaluate_colab_cpu_accounts

    resolved_subdir = native_drive_subdir(subdir)
    caps = get_migration_capabilities(stage)
    svc = AccountService(repo, owner_id)
    store = _store_of(repo)
    accounts = svc.list()
    credentials = repo.list("credentials", owner_id)

    cpu_eval = evaluate_colab_cpu_accounts(
        repo,
        owner_id,
        colab_cpu_capability_enabled=bool(caps.get("colab_cpu_enabled")),
        allow_custom_provider=allow_custom_colab_provider,
    )
    cpu_by_id = {str(e["account_id"]): e for e in cpu_eval["accounts"]}

    lib = ModelLibrary(repo, owner_id)
    try:
        default_storage_account_id = lib.storage_settings().get("account_id")
    finally:
        lib.close()
    resolved_default_storage = (
        svc.resolve_drive_account_id(default_storage_account_id)
        if default_storage_account_id
        else None
    )

    account_entries: list[dict[str, Any]] = []
    for acct in accounts:
        aid = str(acct.get("account_id") or "")
        if not aid or acct.get("archived"):
            continue
        own_cred = next(
            (
                c
                for c in credentials
                if c.get("purpose") == "drive"
                and c.get("provider", "google") == "google"
                and not c.get("revoked")
                and c.get("account_id") == aid
            ),
            None,
        )
        from .account_health import credential_state

        own_state, own_subreason = credential_state("drive", own_cred)
        own_usable = own_state == "healthy" and acct.get("enabled") is not False
        delegated_to = acct.get("drive_account_id")
        enc_cfg = drive_encryption_config.load_encryption_config(
            store, VaultScope(owner_id, aid, resolved_subdir)
        )
        account_entries.append(
            {
                "account_id": aid,
                "alias": acct.get("alias") or aid,
                "enabled": acct.get("enabled", True) is not False,
                "own_drive_connected": own_usable,
                "own_drive_auth_state": own_state,
                "own_drive_auth_subreason": own_subreason,
                "compute_drive_delegated_to": delegated_to,
                "is_independent_storage": not bool(delegated_to),
                "is_default_storage": aid in {default_storage_account_id, resolved_default_storage},
                "drive_dependents": list(acct.get("drive_dependents") or []),
                "encryption": {
                    "enabled": bool(enc_cfg.get("enabled")),
                    "ever_enabled": bool(enc_cfg.get("ever_enabled")),
                    "vault_initialized": bool(enc_cfg.get("vault_initialized")),
                    "active_key_id": enc_cfg.get("active_key_id"),
                    "input_sync_policy": enc_cfg.get("input_sync_policy"),
                    "policy_version": int(enc_cfg.get("policy_version") or 0),
                },
                "can_be_source": own_usable,
                "can_be_target": own_usable and not bool(delegated_to),
                "colab_connected": bool(acct.get("colab_connected")),
                "allow_allocation": bool(acct.get("allow_allocation")),
                "colab_cpu_qualified": bool((cpu_by_id.get(aid) or {}).get("qualified")),
                "confidential_channel_supported": bool((cpu_by_id.get(aid) or {}).get("confidential_channel_supported")),
                "allows_cpu_spec": bool((cpu_by_id.get(aid) or {}).get("allows_cpu_spec")),
                "cu_guard_eligible": bool((cpu_by_id.get(aid) or {}).get("cu_guard_eligible")),
                "colab_ineligible_reasons": list((cpu_by_id.get(aid) or {}).get("ineligible_reasons") or []),
            }
        )

    guard = get_active_migration_guard(store, owner_id)
    dataset_entries: list[dict[str, Any]] = []
    with store.db_lock(), store.Session() as session:
        ds_rows = session.scalars(
            select(TrainDatasetRow)
            .where(
                TrainDatasetRow.owner_id == owner_id,
                TrainDatasetRow.state != "deleted",
            )
            .order_by(TrainDatasetRow.created_at.desc())
        ).all()
        for dsr in ds_rows:
            ddata = dict(dsr.data or {})
            item_cnt = (
                session.scalar(
                    select(func.count())
                    .select_from(TrainDatasetItemRow)
                    .where(
                        TrainDatasetItemRow.owner_id == owner_id,
                        TrainDatasetItemRow.dataset_id == dsr.id,
                        TrainDatasetItemRow.state != "deleted",
                    )
                )
                or 0
            )
            dataset_entries.append(
                {
                    "id": dsr.id,
                    "name": str(ddata.get("name") or dsr.id),
                    "drive_account_id": ddata.get("drive_account_id"),
                    "item_count": int(item_cnt),
                }
            )
    return {
        "subdir": resolved_subdir,
        "capabilities": caps,
        "colab_cpu": cpu_eval,
        "default_storage_account_id": default_storage_account_id,
        "resolved_default_storage_account_id": resolved_default_storage,
        "active_guard": guard,
        "accounts": account_entries,
        "datasets": dataset_entries,
    }


def sweep_expired_migration_previews(
    store_or_repo,
    owner_id: str | None = None,
    *,
    now: datetime | None = None,
) -> int:
    """Mark unconsumed expired previews as ``expired``."""
    store = _store_of(store_or_repo)
    current = now or utcnow()
    swept = 0
    with store.db_lock(), store.Session.begin() as session:
        store.begin_immediate(session)
        stmt = select(DriveAccountMigrationPreviewRow).where(
            DriveAccountMigrationPreviewRow.state == "ready",
            DriveAccountMigrationPreviewRow.consumed_at.is_(None),
            DriveAccountMigrationPreviewRow.expires_at <= current,
        )
        if owner_id is not None:
            stmt = stmt.where(DriveAccountMigrationPreviewRow.owner_id == owner_id)
        for row in session.scalars(stmt).all():
            row.state = "expired"
            row.updated_at = current
            swept += 1
    return swept


def preview_account_migration(
    repo: Repository,
    owner_id: str,
    *,
    source_account_id: str,
    target_account_id: str,
    options: dict[str, Any] | None = None,
    subdir: str | None = None,
    source_storage: DriveStorage | None = None,
    target_storage: DriveStorage | None = None,
    vault: DriveVaultStore | None = None,
    ttl_seconds: int = DEFAULT_PREVIEW_TTL_SECONDS,
    stage: str | None = None,
    now: datetime | None = None,
    verify_external_source_fn: Callable[..., tuple[bool, str | None]] | None = None,
    allow_custom_colab_provider: bool = False,
    disk_usage_fn: Callable[[Path], Any] | None = None,
    colab_disk_budget_bytes: int | None = None,
) -> dict[str, Any]:
    """Strictly read-only preview across physical accounts A and B with immutable DB snapshot persistence (§6.1).

    - Never creates folders or writes to Drive on either A or B.
    - Never issues an executable ``preview_id`` if any hard blocker is detected.
    - Persists items and references into ``drive_account_migration_previews/items/refs`` on success.
    """
    require_migration_capability("preview_enabled", stage=stage)
    store = _store_of(repo)
    resolved_subdir = native_drive_subdir(subdir)
    opts = _normalize_preview_options(options)
    current = now or utcnow()

    sweep_expired_migration_previews(store, owner_id, now=current)

    src_id, src_alias, src_meta = drive_usage.resolve_physical_drive_account(repo, owner_id, source_account_id)
    dst_id, dst_alias, dst_meta = drive_usage.resolve_physical_drive_account(repo, owner_id, target_account_id)

    blockers: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    if src_id == dst_id:
        blockers.append(
            {
                "code": "SAME_LOCAL_ACCOUNT",
                "message": "源账号与目标账号不能为同一个本地账号",
            }
        )

    # Target B must be an independent storage account (no chained delegation, §1.2)
    if dst_meta.get("delegated_to"):
        blockers.append(
            {
                "code": "TARGET_ACCOUNT_DELEGATED",
                "message": f"目标账号 B 当前委托指向 {dst_meta['delegated_to']}，必须是独立存储账号，禁止链式委托",
            }
        )

    # Check active cross-account migration guard
    existing_guard = get_active_migration_guard(store, owner_id)
    if existing_guard is not None:
        blockers.append(
            {
                "code": "MIGRATION_ALREADY_ACTIVE",
                "message": f"当前存在未结束的跨账号迁移作业（{existing_guard['job_id']}，阶段：{existing_guard['guard_phase']}）",
            }
        )

    # Check idle preconditions on both scopes
    src_scope = VaultScope(owner_id, src_id, resolved_subdir)
    dst_scope = VaultScope(owner_id, dst_id, resolved_subdir)
    for label, sc in (("源账号", src_scope), ("目标账号", dst_scope)):
        idle, err_code, reason = drive_encryption_config.check_scope_idle(repo, sc)
        if not idle:
            blockers.append(
                {
                    "code": err_code or "DEPENDENCY_BLOCKED",
                    "message": f"{label}存在并发活动冲突：{reason}",
                }
            )

    # Transport phase gate warning/blocker
    caps = get_migration_capabilities(stage)
    if opts["transport"] == "colab_cpu" and not caps.get("colab_cpu_enabled"):
        blockers.append(
            {
                "code": "MIGRATION_PHASE_DISABLED",
                "message": "当前阶段尚未开放 Colab CPU 云端中转通道，请选择本机直传（local）",
            }
        )

    owns_src = source_storage is None
    owns_dst = target_storage is None
    src_drive = source_storage or DriveStorage.for_physical_account(repo, owner_id, src_id)
    dst_drive = target_storage or DriveStorage.for_physical_account(repo, owner_id, dst_id)

    try:
        if str(getattr(src_drive, "account_id", "")) != src_id:
            raise APIError("PHYSICAL_ACCOUNT_CHANGED", "源 DriveStorage 账号绑定与物理源账号不匹配", 409)
        if str(getattr(dst_drive, "account_id", "")) != dst_id:
            raise APIError("PHYSICAL_ACCOUNT_CHANGED", "目标 DriveStorage 账号绑定与物理目标账号不匹配", 409)

        src_identity = probe_physical_drive_identity(
            src_drive,
            owner_id,
            subdir=resolved_subdir,
            oauth_config_id=src_meta.get("oauth_config_id"),
            is_target=False,
        )
        dst_identity = probe_physical_drive_identity(
            dst_drive,
            owner_id,
            subdir=resolved_subdir,
            oauth_config_id=dst_meta.get("oauth_config_id"),
            is_target=True,
        )

        blockers.extend(src_identity["blockers"])
        warnings.extend(src_identity["warnings"])
        blockers.extend(dst_identity["blockers"])
        warnings.extend(dst_identity["warnings"])

        if src_identity["permission_id"] == dst_identity["permission_id"]:
            blockers.append(
                {
                    "code": "SAME_GOOGLE_PRINCIPAL",
                    "message": "源账号与目标账号授权指向同一个 Google 主体（permissionId 相同），已阻断跨账号迁移",
                    "permission_id": src_identity["permission_id"],
                }
            )

        # Inspect encryption configs & vaults read-only (§3.1)
        src_enc = drive_encryption_config.load_encryption_config(store, src_scope)
        dst_enc = drive_encryption_config.load_encryption_config(store, dst_scope)

        vault_store = vault or DriveVaultStore()
        src_key_ids: list[str] = []
        src_usable_key_ids: set[str] = set()
        dst_key_ids: list[str] = []
        dst_usable_key_ids: set[str] = set()
        dst_pending_key_ids: set[str] = set()
        dst_active_key_id: str | None = None
        dst_active_confirmed = False
        try:
            src_vst = vault_store.get_status(src_scope)
            if src_vst.vault_present:
                for k in src_vst.keys:
                    src_key_ids.append(k.key_id)
                    if k.state in {KEY_STATE_ACTIVE, KEY_STATE_DECRYPT_ONLY}:
                        src_usable_key_ids.add(k.key_id)
        except (DriveVaultError, drive_crypto.InvalidKeyError) as exc:
            blockers.append(
                {
                    "code": "VAULT_CORRUPT",
                    "message": f"源账号密钥环损坏或安全校验失败：{str(exc)[:140]}",
                }
            )
        try:
            dst_vst = vault_store.get_status(dst_scope)
            if dst_vst.vault_present:
                dst_active_key_id = dst_vst.active_key_id
                for k in dst_vst.keys:
                    dst_key_ids.append(k.key_id)
                    if k.state in {KEY_STATE_ACTIVE, KEY_STATE_DECRYPT_ONLY}:
                        dst_usable_key_ids.add(k.key_id)
                    elif k.state == KEY_STATE_PENDING:
                        dst_pending_key_ids.add(k.key_id)
                    if k.key_id == dst_vst.active_key_id and k.backup_confirmed:
                        dst_active_confirmed = True
        except (DriveVaultError, drive_crypto.InvalidKeyError) as exc:
            blockers.append(
                {
                    "code": "VAULT_CORRUPT",
                    "message": f"目标账号密钥环损坏或安全校验失败：{str(exc)[:140]}",
                }
            )

        if src_id != dst_id and not any(b["code"] == "VAULT_CORRUPT" for b in blockers):
            try:
                overlap = vault_store.inspect_scope_overlap(src_scope, dst_scope)
                if overlap["conflicting_key_ids"]:
                    blockers.append(
                        {
                            "code": "KEY_FINGERPRINT_CONFLICT",
                            "message": (
                                "源与目标密钥环存在指纹相同但密钥内容不一致的条目，已阻断迁移："
                                f"{', '.join(overlap['conflicting_key_ids'][:5])}"
                            ),
                            "key_ids": overlap["conflicting_key_ids"],
                        }
                    )
            except DriveVaultError as exc:
                blockers.append(
                    {
                        "code": "VAULT_CORRUPT",
                        "message": f"对比两端密钥环失败：{str(exc)[:140]}",
                    }
                )

        effective_dst_active_kid = dst_active_key_id or dst_enc.get("active_key_id")
        enc_mode = opts["encryption_mode"]
        if enc_mode in {"encrypt_plaintext_only", "reencrypt_all"}:
            if (
                not effective_dst_active_kid
                or not dst_active_confirmed
                or (dst_enc.get("active_key_id") and dst_enc["active_key_id"] != dst_active_key_id)
            ):
                blockers.append(
                    {
                        "code": "MISSING_KEY",
                        "message": f"模式 {enc_mode} 要求目标账号 B 先通过独立加密设置生成并确认备份活动密钥",
                    }
                )
        if enc_mode == "reencrypt_all":
            if effective_dst_active_kid and effective_dst_active_kid in set(src_key_ids):
                blockers.append(
                    {
                        "code": "KEY_ISOLATION_VIOLATION",
                        "message": "reencrypt_all 要求目标 B 活动密钥指纹不在源 A 密钥集合内",
                    }
                )
        if enc_mode == "preserve" and src_enc.get("enabled") and opts["target_new_write_encryption"] is None:
            warnings.append(
                {
                    "code": "TARGET_WRITE_POLICY_UNSPECIFIED",
                    "message": "源账号已启用客户端加密；保留模式（preserve）下须明确选择目标 B 的新写入加密策略",
                }
            )

        # Check target B for non-Studio _migration_staging directory conflict (§4.2)
        dst_subdir_id = dst_identity["folders"].get("subdir_folder_id")
        if dst_subdir_id:
            staging_hits = list_folder_children_complete(
                dst_drive, dst_subdir_id, include_trashed=False, name_filter=STAGING_RESERVED_DIR
            )
            for hit in staging_hits:
                ap = hit.get("appProperties") if isinstance(hit.get("appProperties"), dict) else {}
                if ap.get("studio_migration_staging") != "1":
                    blockers.append(
                        {
                            "code": "RESERVED_STAGING_CONFLICT",
                            "message": f"目标目录下存在非本系统创建的保留目录「{STAGING_RESERVED_DIR}」，已阻断",
                            "folder_id": hit.get("id"),
                        }
                    )

        # Enumerate source A managed files read-only
        scanned_raw_items: list[dict[str, Any]] = []
        refs_to_persist: list[dict[str, Any]] = []
        unscanned_scopes: list[str] = []
        superseded_plaintexts: list[dict[str, Any]] = []
        retained_unreadable: list[dict[str, Any]] = []
        retained_outputs_ids: list[str] = []
        retained_outputs_versions: dict[str, str | None] = {}

        src_subdir_id = src_identity["folders"].get("subdir_folder_id")
        if src_subdir_id:
            top_children = list_folder_children_complete(src_drive, src_subdir_id, include_trashed=False)
            top_by_name: dict[str, list[dict[str, Any]]] = {}
            for ch in top_children:
                top_by_name.setdefault(str(ch.get("name") or ""), []).append(ch)
            for name, group in top_by_name.items():
                if len(group) > 1 and name in {"user", "warmup", "workflows-archived", "output", "input", "plugins"}:
                    blockers.append(
                        {
                            "code": "DUPLICATE_FOLDER_CONFLICT",
                            "message": f"源原生目录下存在 {len(group)} 个同名目录「{name}」",
                            "folder_ids": [str(g.get("id") or "") for g in group],
                        }
                    )

            scope_cfg = opts["include_scope"]
            folder_plan: list[tuple[str, str, str]] = [
                ("user", "native_workspace", "user"),
                ("warmup", "native_workspace", "warmup"),
                ("workflows-archived", "native_workspace", "archived"),
            ]
            if scope_cfg["native_plugins"] and not caps.get("extended_assets_enabled"):
                folder_plan.append(("plugins", "native_plugins", "plugin"))
            if scope_cfg["native_outputs"]:
                folder_plan.append(("output", "native_outputs", "output"))
            else:
                # outputs_filter == "none": record retained source output IDs so gallery & old links still resolve (§2.2, §5.2)!
                out_hits = [g for g in top_by_name.get("output", []) if g.get("mimeType") == FOLDER_MIME]
                if len(out_hits) == 1:
                    out_list, out_blk, _ = _walk_subtree_files_readonly(
                        src_drive,
                        str(out_hits[0]["id"]),
                        bucket="native_outputs",
                        category="output",
                        prefix="output",
                        self_permission_id=src_identity["permission_id"],
                    )
                    blockers.extend(out_blk)
                    for oit in out_list:
                        retained_outputs_ids.append(oit["old_file_id"])
                        retained_outputs_versions[oit["old_file_id"]] = oit.get("source_version")
            if scope_cfg["native_input"]:
                if src_enc.get("input_sync_policy") == drive_encryption_config.INPUT_SYNC_POLICY_EPHEMERAL:
                    unscanned_scopes.append("native_input:ephemeral")
                    warnings.append(
                        {
                            "code": "INPUT_EPHEMERAL_UNSCANNED",
                            "message": "源账号输入同步策略为 ephemeral，未扫描历史 input/（不等同于零文件）",
                        }
                    )
                else:
                    folder_plan.append(("input", "native_input", "input"))

            for folder_name, bucket_name, cat_name in folder_plan:
                hits = [g for g in top_by_name.get(folder_name, []) if g.get("mimeType") == FOLDER_MIME]
                if len(hits) == 1:
                    f_list, f_blockers, f_warnings = _walk_subtree_files_readonly(
                        src_drive,
                        str(hits[0]["id"]),
                        bucket=bucket_name,
                        category=cat_name,
                        prefix=folder_name,
                        self_permission_id=src_identity["permission_id"],
                    )
                    scanned_raw_items.extend(f_list)
                    blockers.extend(f_blockers)
                    warnings.extend(f_warnings)

        # Authenticate headers of ALL encrypted candidates via DriveEncryptedReader (§3.1 rule 4-5)
        enc_candidates = [it for it in scanned_raw_items if it.get("source_encrypted")]
        plain_candidates = [it for it in scanned_raw_items if not it.get("source_encrypted")]

        reader = DriveEncryptedReader(vault=vault_store)
        header_results = (
            reader.inspect_headers_batch(
                src_drive,
                src_scope,
                [
                    RemoteObjectMeta.from_drive_dict(
                        it["_raw_drive_meta"],
                        parent_relpath=str(it.get("parent_relpath") or ""),
                    )
                    for it in enc_candidates
                ],
                use_cache=False,
            )
            if enc_candidates
            else []
        )

        excluded_ids_set = set(opts["excluded_file_ids"])
        readable_enc_items: list[tuple[dict[str, Any], Any]] = []
        seen_source_file_kids: set[str] = set()

        for enc_it, hres in zip(enc_candidates, header_results, strict=True):
            if hres.key_id:
                seen_source_file_kids.add(str(hres.key_id))
            expected_cat = enc_it["category"] if enc_it.get("in_managed_enc_dir") else None
            cat_mismatch = (
                hres.readable
                and hres.metadata is not None
                and expected_cat is not None
                and hres.metadata.cat != expected_cat
            )
            if hres.readable and hres.metadata is not None and not cat_mismatch:
                enc_it["category"] = hres.metadata.cat
                enc_it["logical_relpath"] = hres.metadata.relpath
                enc_it["source_key_id"] = hres.key_id
                enc_it["plain_size"] = int(hres.metadata.plain_size)
                enc_it["plain_sha256"] = str(hres.metadata.plain_sha256)
                enc_it["meta_json"]["mime_type"] = hres.metadata.mime
                enc_it["meta_json"]["logical_relpath"] = hres.metadata.relpath
                enc_it["meta_json"]["plain_size"] = int(hres.metadata.plain_size)
                enc_it["meta_json"]["plain_sha256"] = str(hres.metadata.plain_sha256)
                if "created_at" in hres.metadata.raw:
                    enc_it["meta_json"]["embedded_created_at"] = hres.metadata.raw["created_at"]
                readable_enc_items.append((enc_it, hres))
                continue

            # Unreadable or corrupt encrypted candidate — NEVER downgrade to plaintext (§3.1 rule 4)
            is_missing_key = hres.status == drive_encrypted_reader.STATUS_MISSING_KEY and not cat_mismatch
            unreadable_status = "blocked_missing_key" if is_missing_key else "corrupt"
            err_code = "MISSING_KEY" if is_missing_key else "CORRUPT_CIPHERTEXT"
            bucket_name = str(enc_it.get("bucket") or "")
            is_optional_bucket = bucket_name == "native_outputs"
            explicitly_excluded = is_optional_bucket and (
                opts["exclude_unreadable_optional"] or enc_it["old_file_id"] in excluded_ids_set
            )
            if explicitly_excluded:
                retained_unreadable.append(
                    {
                        "old_file_id": enc_it["old_file_id"],
                        "bucket": bucket_name,
                        "category": enc_it.get("category"),
                        "source_relpath": enc_it.get("source_relpath"),
                        "status": unreadable_status,
                        "key_id": hres.key_id,
                        "error_code": "CATEGORY_CONFLICT" if cat_mismatch else (hres.error_code or err_code),
                    }
                )
                continue

            blockers.append(
                {
                    "code": err_code,
                    "status": unreadable_status,
                    "file_id": enc_it["old_file_id"],
                    "bucket": bucket_name,
                    "category": enc_it.get("category"),
                    "key_id": hres.key_id,
                    "path": enc_it.get("source_relpath"),
                    "excludable": is_optional_bucket,
                    "message": (
                        f"文件「{enc_it.get('source_relpath')}」缺少解密读钥（key_id={hres.key_id}）"
                        if is_missing_key
                        else f"文件「{enc_it.get('source_relpath')}」密文头损坏或类别标记冲突（{hres.status}）"
                    ),
                }
            )

        if retained_unreadable:
            warnings.append(
                {
                    "code": "OPTIONAL_UNREADABLE_EXCLUDED",
                    "message": (
                        f"已按确认排除 {len(retained_unreadable)} 个不可读可选作品，原件保留在源端 A，"
                        "不会进入目标账号 B 目录或回收候选"
                    ),
                    "count": len(retained_unreadable),
                }
            )

        if enc_mode == "reencrypt_all" and effective_dst_active_kid and effective_dst_active_kid in seen_source_file_kids:
            if not any(b["code"] == "KEY_ISOLATION_VIOLATION" for b in blockers):
                blockers.append(
                    {
                        "code": "KEY_ISOLATION_VIOLATION",
                        "message": "reencrypt_all 要求目标 B 活动密钥指纹不在源 A 已加密文件的密钥集合内",
                    }
                )

        # Validate plaintext logical relpaths, case/Unicode collisions, and supersedes coexistence (§5.1)
        plain_by_canon: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for pf in plain_candidates:
            cat = str(pf.get("category") or "")
            if cat not in ENCRYPTABLE_CATEGORIES:
                continue
            try:
                norm_rel = drive_crypto.validate_relpath(cat, str(pf.get("logical_relpath") or ""))
                pf["logical_relpath"] = norm_rel
                pf["meta_json"]["logical_relpath"] = norm_rel
                pf["meta_json"]["raw_drive_meta"] = {
                    "version": pf.get("source_version"),
                    "headRevisionId": pf.get("source_revision"),
                }
                ckey = (cat, drive_crypto.canonical_collision_key(norm_rel))
                plain_by_canon.setdefault(ckey, []).append(pf)
            except drive_crypto.FormatError as exc:
                blockers.append(
                    {
                        "code": "INVALID_LOGICAL_PATH",
                        "file_id": pf["old_file_id"],
                        "path": pf.get("source_relpath"),
                        "message": f"源文件路径不符合规范：{exc}",
                    }
                )

        enc_by_canon: dict[tuple[str, str], list[tuple[dict[str, Any], Any]]] = {}
        for ef, hres in readable_enc_items:
            cat = str(ef.get("category") or "")
            ckey = (cat, drive_crypto.canonical_collision_key(str(ef.get("logical_relpath") or "")))
            enc_by_canon.setdefault(ckey, []).append((ef, hres))

        superseded_plain_ids: set[str] = set()
        for ckey, p_list in plain_by_canon.items():
            if len(p_list) > 1:
                blockers.append(
                    {
                        "code": "PATH_COLLISION_CONFLICT",
                        "category": ckey[0],
                        "file_ids": [p["old_file_id"] for p in p_list],
                        "message": f"存在大小写或 Unicode 规范化同路径冲突：{p_list[0].get('source_relpath')}",
                    }
                )
            e_list = enc_by_canon.get(ckey) or []
            if not e_list:
                continue
            if ckey[0] != "output" and len(e_list) > 1:
                blockers.append(
                    {
                        "code": "MULTIPLE_ENCRYPTED_CONFLICT",
                        "category": ckey[0],
                        "file_ids": [ef["old_file_id"] for ef, _ in e_list],
                        "message": f"同一逻辑路径存在多份密文冲突：{e_list[0][0].get('logical_relpath')}",
                    }
                )
                continue
            for pf in p_list:
                matched_ef = next(
                    (
                        ef
                        for ef, hres in e_list
                        if _supersedes_matches_plain_entry(
                            hres.metadata.raw.get("supersedes"), pf, scope=src_scope
                        )
                    ),
                    None,
                )
                if matched_ef is not None:
                    superseded_plain_ids.add(pf["old_file_id"])
                    superseded_plaintexts.append(
                        {
                            "old_file_id": pf["old_file_id"],
                            "category": pf["category"],
                            "source_relpath": pf["source_relpath"],
                            "superseded_by_file_id": matched_ef["old_file_id"],
                        }
                    )
                elif ckey[0] != "output":
                    blockers.append(
                        {
                            "code": "COEXISTENCE_CONFLICT",
                            "category": ckey[0],
                            "plaintext_file_id": pf["old_file_id"],
                            "encrypted_file_id": e_list[0][0]["old_file_id"],
                            "message": f"同一逻辑路径同时存在明文与密文且无有效 supersedes 证据：{pf['source_relpath']}",
                        }
                    )

        for ckey, e_list in enc_by_canon.items():
            if ckey[0] != "output" and ckey not in plain_by_canon and len(e_list) > 1:
                blockers.append(
                    {
                        "code": "MULTIPLE_ENCRYPTED_CONFLICT",
                        "category": ckey[0],
                        "file_ids": [ef["old_file_id"] for ef, _ in e_list],
                        "message": f"同一逻辑路径存在多份密文冲突：{e_list[0][0].get('logical_relpath')}",
                    }
                )

        if superseded_plaintexts:
            warnings.append(
                {
                    "code": "SUPERSEDED_PLAINTEXT_RETAINED",
                    "message": (
                        f"发现 {len(superseded_plaintexts)} 个已被密文替代的历史旧明文，默认保留在源端 A，"
                        "不会覆盖目标权威版本，也不会随权威版本自动进入回收"
                    ),
                    "count": len(superseded_plaintexts),
                }
            )

        # Assemble authoritative items & apply outputs_filter / optional exclusions (§2.2, §5.2)
        candidate_items: list[dict[str, Any]] = []
        for pf in plain_candidates:
            if pf["old_file_id"] in superseded_plain_ids:
                continue
            pf["plain_size"] = int(pf.get("source_size") or 0)
            candidate_items.append(pf)
        for ef, _hres in readable_enc_items:
            candidate_items.append(ef)

        # Reject attempting to exclude mandatory workspace files via excluded_file_ids
        if excluded_ids_set:
            mandatory_hit = [
                it["old_file_id"]
                for it in candidate_items
                if it["old_file_id"] in excluded_ids_set and it["bucket"] == "native_workspace"
            ]
            if mandatory_hit:
                blockers.append(
                    {
                        "code": "DEPENDENCY_BLOCKED",
                        "file_ids": mandatory_hit,
                        "message": "必需工作区文件（native_workspace）不允许跳过或排除",
                    }
                )

        outputs_filter = opts["include_scope"]["outputs_filter"]
        frozen_fav_ids: set[str] = set()
        if outputs_filter == "favorites":
            from . import native_outputs

            frozen_fav_ids = native_outputs._load_favorites(store, owner_id)
            fav_stems: set[tuple[str, str]] = set()
            for it in candidate_items:
                if it["bucket"] == "native_outputs" and it["old_file_id"] in frozen_fav_ids:
                    lrel = str(it.get("logical_relpath") or "")
                    parent_dir = lrel.rsplit("/", 1)[0] if "/" in lrel else ""
                    base_name = lrel.rsplit("/", 1)[-1]
                    stem = base_name.rsplit(".", 1)[0] if "." in base_name else base_name
                    if stem:
                        fav_stems.add((parent_dir, drive_crypto.canonical_collision_key(stem)))

            filtered_items: list[dict[str, Any]] = []
            for it in candidate_items:
                if it["old_file_id"] in excluded_ids_set and it["bucket"] != "native_workspace":
                    if it["bucket"] == "native_outputs":
                        retained_outputs_ids.append(it["old_file_id"])
                        retained_outputs_versions[it["old_file_id"]] = it.get("source_version")
                    continue
                if it["bucket"] != "native_outputs":
                    filtered_items.append(it)
                    continue
                if it["old_file_id"] in frozen_fav_ids:
                    filtered_items.append(it)
                    continue
                lrel = str(it.get("logical_relpath") or "")
                parent_dir = lrel.rsplit("/", 1)[0] if "/" in lrel else ""
                base_name = lrel.rsplit("/", 1)[-1]
                dot_idx = base_name.rfind(".")
                ext = base_name[dot_idx:].lower() if dot_idx > 0 else ""
                stem = base_name[:dot_idx] if dot_idx > 0 else ""
                if (
                    ext in {".json", ".txt", ".caption", ".webp"}
                    and stem
                    and (parent_dir, drive_crypto.canonical_collision_key(stem)) in fav_stems
                ):
                    it["meta_json"]["affiliated_favorite_sidecar"] = True
                    filtered_items.append(it)
                else:
                    retained_outputs_ids.append(it["old_file_id"])
                    retained_outputs_versions[it["old_file_id"]] = it.get("source_version")
            items_to_persist = filtered_items
        else:
            items_to_persist = []
            for it in candidate_items:
                if it["old_file_id"] in excluded_ids_set and it["bucket"] != "native_workspace":
                    if it["bucket"] == "native_outputs":
                        retained_outputs_ids.append(it["old_file_id"])
                        retained_outputs_versions[it["old_file_id"]] = it.get("source_version")
                    continue
                items_to_persist.append(it)

        for it in items_to_persist:
            it.pop("_raw_drive_meta", None)
            it.get("meta_json", {}).pop("raw_drive_meta", None)

        # Compute required historical keys & controlled key import plan (§2.1, §3.1)
        required_source_key_ids: set[str] = set()
        if enc_mode in {"preserve", "encrypt_plaintext_only"}:
            for it in items_to_persist:
                if it.get("source_encrypted") and it.get("source_key_id"):
                    required_source_key_ids.add(str(it["source_key_id"]))

        pending_required_on_b = sorted(required_source_key_ids & dst_pending_key_ids)
        if pending_required_on_b:
            blockers.append(
                {
                    "code": "TARGET_KEY_PENDING",
                    "key_ids": pending_required_on_b,
                    "message": (
                        "目标账号 B 存在待确认备份（pending）的同指纹密钥，请先确认备份或丢弃待定密钥后再预演："
                        f"{', '.join(pending_required_on_b)}"
                    ),
                }
            )
        missing_in_src_vault = sorted(required_source_key_ids - src_usable_key_ids)
        if missing_in_src_vault:
            blockers.append(
                {
                    "code": "MISSING_KEY",
                    "key_ids": missing_in_src_vault,
                    "message": f"源账号密钥环缺少所需历史读钥：{', '.join(missing_in_src_vault)}",
                }
            )
        keys_to_import = (
            sorted(required_source_key_ids - dst_usable_key_ids)
            if enc_mode in {"preserve", "encrypt_plaintext_only"}
            else []
        )
        if keys_to_import:
            warnings.append(
                {
                    "code": "KEY_IMPORT_IRREVERSIBLE_READONLY",
                    "message": (
                        f"启动作业后将向目标账号 B 导入 {len(keys_to_import)} 把历史只读密钥（decrypt_only）；"
                        "若中途取消或回滚，已导入的只读密钥将保留在 B 的密钥环中，不会自动删除或影响活动密钥"
                    ),
                    "key_ids": keys_to_import,
                }
            )

        # Compute delegation topology & default storage snapshot (§1.2, §2.3)
        all_accts = repo.list("accounts", owner_id)
        delegated_to_source: list[str] = []
        untouched_third_accounts: list[str] = []
        target_existing_dependents: list[str] = []
        for a in all_accts:
            aid = str(a.get("account_id") or a.get("id") or "")
            if not aid or a.get("archived"):
                continue
            deleg = str(a.get("drive_account_id") or "").strip() or None
            if aid != src_id and deleg == src_id:
                delegated_to_source.append(aid)
            elif aid != dst_id and deleg == dst_id:
                target_existing_dependents.append(aid)
            elif deleg and deleg not in {src_id, dst_id}:
                untouched_third_accounts.append(aid)

        default_rebind_candidates = set(delegated_to_source + ([src_id] if opts["rebind_source_account_delegation"] else []))
        if opts.get("rebind_account_ids") is not None:
            requested_rebinds = set(opts["rebind_account_ids"])
            invalid_rebinds = sorted(requested_rebinds - (set(delegated_to_source) | {src_id}))
            if invalid_rebinds:
                blockers.append(
                    {
                        "code": "DEPENDENCY_BLOCKED",
                        "account_ids": invalid_rebinds,
                        "message": f"仅允许改绑原指向源账号 A 的算力账号，拒绝未知或第三账号：{', '.join(invalid_rebinds)}",
                    }
                )
            rebind_account_ids = sorted(requested_rebinds & (set(delegated_to_source) | {src_id}))
        else:
            rebind_account_ids = sorted(default_rebind_candidates)

        lib = ModelLibrary(repo, owner_id)
        try:
            cur_default_storage = lib.storage_settings().get("account_id")
        finally:
            lib.close()
        effective_default_storage = cur_default_storage or AccountService.default_account_id(owner_id)
        if effective_default_storage == dst_id and dst_id not in target_existing_dependents:
            target_existing_dependents.append(f"default_storage:{dst_id}")
        will_switch_default_storage = bool(
            opts["switch_default_storage"] and effective_default_storage == src_id
        )

        # Inspect offloaded outputs on Source A (§5.2 #4)
        from app.db import NativeOffloadedOutputRow

        selected_offloaded_ids: list[str] = []
        retained_offloaded_ids: list[str] = []
        with store.db_lock(), store.Session() as off_sess:
            off_rows = list(
                off_sess.scalars(
                    select(NativeOffloadedOutputRow).where(NativeOffloadedOutputRow.owner_id == owner_id)
                ).all()
            )
        if outputs_filter == "favorites" and not frozen_fav_ids:
            from . import native_outputs

            frozen_fav_ids = native_outputs._load_favorites(store, owner_id)
        for orow in off_rows:
            o_acct = str(orow.account_id or "").strip() or effective_default_storage
            if o_acct != src_id:
                continue
            ofid = str(orow.file_id or "").strip()
            if not ofid:
                continue
            if outputs_filter == "all" and ofid not in excluded_ids_set:
                selected_offloaded_ids.append(ofid)
            elif outputs_filter == "favorites" and ofid in frozen_fav_ids and ofid not in excluded_ids_set:
                selected_offloaded_ids.append(ofid)
            else:
                retained_offloaded_ids.append(ofid)
        selected_offloaded_ids.sort()
        retained_offloaded_ids.sort()
        for ofid in selected_offloaded_ids:
            refs_to_persist.append(
                {
                    "item_id": None,
                    "entity_type": "offloaded_output",
                    "entity_id": ofid,
                    "role": "account_id",
                    "action": "migrate_offloaded_output",
                    "mapping_json": {"from": src_id, "to": dst_id},
                }
            )

        # Record delegation & default storage refs
        for aid in rebind_account_ids:
            refs_to_persist.append(
                {
                    "item_id": None,
                    "entity_type": "account_delegation",
                    "entity_id": aid,
                    "role": "drive_account_id",
                    "action": "rebind_delegation",
                    "mapping_json": {"from": src_id, "to": dst_id},
                }
            )
        if will_switch_default_storage:
            refs_to_persist.append(
                {
                    "item_id": None,
                    "entity_type": "default_storage",
                    "entity_id": f"model-storage:{owner_id}",
                    "role": "account_id",
                    "action": "switch_default_storage",
                    "mapping_json": {"from": cur_default_storage, "to": dst_id},
                }
            )

        # Phase 2 extended assets inspection: plugins, 3-tier models, whole datasets (§5.1, §5.4, §5.5)
        plugins_report: dict[str, Any] | None = None
        models_report: dict[str, Any] | None = None
        datasets_report: dict[str, Any] | None = None
        plugin_unreferenced_archive_ids: list[str] = []
        if caps.get("extended_assets_enabled"):
            from . import drive_account_migration_extended as ext_mig
            from .drive_account_migration_upload import _fetch_file_meta

            pl_res = ext_mig.inspect_plugins_for_preview(
                store,
                owner_id=owner_id,
                source_account_id=src_id,
                target_account_id=dst_id,
                src_drive=src_drive,
                dst_drive=dst_drive,
                src_subdir_id=src_subdir_id,
                dst_subdir_id=dst_subdir_id,
                src_permission_id=src_identity["permission_id"],
                dst_permission_id=dst_identity["permission_id"],
                include_plugins=bool(opts["include_scope"]["native_plugins"]),
                list_children_fn=list_folder_children_complete,
                has_external_sharing_fn=_has_external_sharing,
            )
            items_to_persist.extend(pl_res["items"])
            refs_to_persist.extend(pl_res["refs"])
            blockers.extend(pl_res["blockers"])
            warnings.extend(pl_res["warnings"])
            plugins_report = pl_res["report"]
            plugin_unreferenced_archive_ids = list(pl_res["unreferenced_archive_ids"])

            mod_res = ext_mig.inspect_models_for_preview(
                repo,
                owner_id=owner_id,
                source_account_id=src_id,
                target_account_id=dst_id,
                subdir=resolved_subdir,
                effective_default_storage=effective_default_storage,
                src_drive=src_drive,
                dst_drive=dst_drive,
                dst_owner_folder_id=dst_identity["folders"].get("owner_folder_id"),
                src_permission_id=src_identity["permission_id"],
                dst_permission_id=dst_identity["permission_id"],
                models_unlinked=bool(opts["include_scope"]["models_unlinked"]),
                models_with_source_policy=str(opts["include_scope"]["models_with_source_policy"]),
                list_children_fn=list_folder_children_complete,
                has_external_sharing_fn=_has_external_sharing,
                fetch_file_meta_fn=_fetch_file_meta,
                verify_external_source_fn=verify_external_source_fn,
            )
            items_to_persist.extend(mod_res["items"])
            refs_to_persist.extend(mod_res["refs"])
            blockers.extend(mod_res["blockers"])
            warnings.extend(mod_res["warnings"])
            models_report = {
                **mod_res["report"],
                "copied_model_ids": mod_res["copied_model_ids"],
                "converted_model_ids": mod_res["converted_model_ids"],
                "retained_model_ids": mod_res["retained_model_ids"],
                "non_ready_models": mod_res["non_ready_models"],
                "existing_remote_only": mod_res["existing_remote_only"],
            }

            ds_res = ext_mig.inspect_datasets_for_preview(
                store,
                owner_id=owner_id,
                source_account_id=src_id,
                target_account_id=dst_id,
                subdir=resolved_subdir,
                effective_default_storage=effective_default_storage,
                src_drive=src_drive,
                dst_drive=dst_drive,
                dst_owner_folder_id=dst_identity["folders"].get("owner_folder_id"),
                src_permission_id=src_identity["permission_id"],
                dst_permission_id=dst_identity["permission_id"],
                include_datasets=bool(opts["include_scope"]["datasets"]),
                requested_dataset_ids=list(opts["include_scope"]["dataset_ids"]),
                list_children_fn=list_folder_children_complete,
                has_external_sharing_fn=_has_external_sharing,
                fetch_file_meta_fn=_fetch_file_meta,
            )
            items_to_persist.extend(ds_res["items"])
            refs_to_persist.extend(ds_res["refs"])
            blockers.extend(ds_res["blockers"])
            warnings.extend(ds_res["warnings"])
            datasets_report = ds_res["report"]

        # Quota, plaintext landing & staging peak budget checks (§2.1, §6.1)
        total_source_bytes = 0
        estimated_target_bytes = 0
        max_single_target_bytes = 0
        plaintext_landing_bytes = 0
        plaintext_landing_by_bucket: dict[str, int] = {}

        for item in items_to_persist:
            src_sz = int(item.get("source_size") or 0)
            plain_sz = int(item.get("plain_size") if item.get("plain_size") is not None else src_sz)
            total_source_bytes += src_sz
            cat = str(item.get("category") or "user")
            lrel = str(item.get("logical_relpath") or item.get("source_relpath") or "")
            item_mime = str((item.get("meta_json") or {}).get("mime_type") or "application/octet-stream")
            created_ts = (item.get("meta_json") or {}).get("embedded_created_at") or (
                item.get("meta_json") or {}
            ).get("created_time") or (item.get("meta_json") or {}).get("modified_time")

            is_encryptable = cat in ENCRYPTABLE_CATEGORIES
            src_is_enc = bool(item.get("source_encrypted"))

            if not is_encryptable:
                crypto_op = "plain_copy"
                tgt_sz = src_sz
                target_kid = None
                target_path = str(item.get("source_relpath") or "")
            elif enc_mode == "preserve":
                if src_is_enc:
                    crypto_op = "cipher_passthrough"
                    tgt_sz = src_sz
                    target_kid = item.get("source_key_id")
                    enc_dir = _encrypted_category_target_dir(cat, created_ts)
                    target_path = f"{enc_dir}/{drive_crypto.generate_encrypted_filename()}"
                else:
                    crypto_op = "plain_copy"
                    tgt_sz = src_sz
                    target_kid = None
                    target_path = str(item.get("source_relpath") or "")
            elif enc_mode == "encrypt_plaintext_only":
                if src_is_enc:
                    crypto_op = "cipher_passthrough"
                    tgt_sz = src_sz
                    target_kid = item.get("source_key_id")
                    enc_dir = _encrypted_category_target_dir(cat, created_ts)
                    target_path = f"{enc_dir}/{drive_crypto.generate_encrypted_filename()}"
                else:
                    crypto_op = "seal_plaintext"
                    tgt_sz = estimate_encrypted_container_size_conservative(
                        plain_sz, category=cat, mime=item_mime, relpath=lrel
                    )
                    target_kid = effective_dst_active_kid
                    enc_dir = _encrypted_category_target_dir(cat, created_ts)
                    target_path = f"{enc_dir}/{drive_crypto.generate_encrypted_filename()}"
            else:  # reencrypt_all
                if src_is_enc:
                    crypto_op = "reencrypt_ciphertext"
                    tgt_sz = estimate_rekey_container_size_conservative(
                        plain_size=plain_sz,
                        known_source_cipher_size=src_sz,
                        category=cat,
                        mime=item_mime,
                        relpath=lrel,
                    )
                else:
                    crypto_op = "seal_plaintext"
                    tgt_sz = estimate_encrypted_container_size_conservative(
                        plain_sz, category=cat, mime=item_mime, relpath=lrel
                    )
                target_kid = effective_dst_active_kid
                enc_dir = _encrypted_category_target_dir(cat, created_ts)
                target_path = f"{enc_dir}/{drive_crypto.generate_encrypted_filename()}"

            if crypto_op == "plain_copy":
                b_key = str(item["bucket"])
                plaintext_landing_bytes += tgt_sz
                plaintext_landing_by_bucket[b_key] = plaintext_landing_by_bucket.get(b_key, 0) + tgt_sz

            from .drive_account_migration_colab import resolve_item_effective_transport

            item["target_path"] = target_path
            item["target_size"] = tgt_sz
            item["target_key_id"] = target_kid
            pre_origin = str(item.get("target_origin") or "created")
            item["target_origin"] = pre_origin
            item["effective_transport"] = resolve_item_effective_transport(
                transport=opts["transport"],
                small_file_local_threshold_mb=opts["small_file_local_threshold_mb"],
                source_size=item.get("source_size"),
                target_origin=pre_origin,
            )
            item.setdefault("meta_json", {})["crypto_op"] = crypto_op
            if pre_origin != "reused":
                estimated_target_bytes += tgt_sz
                max_single_target_bytes = max(max_single_target_bytes, tgt_sz)

        # Inspect Target B existing formal directories for conflicts or exact-digest reuse (§2.1, §6.1)
        from .drive_account_migration_cutover import (
            inspect_phase1b_uncovered_dependencies,
            scan_target_formal_tree_readonly,
        )

        dst_formal = scan_target_formal_tree_readonly(
            dst_drive,
            dst_scope=dst_scope,
            dst_subdir_id=dst_subdir_id,
            dst_permission_id=dst_identity["permission_id"],
            vault_store=vault_store,
        )
        blockers.extend(dst_formal["blockers"])
        warnings.extend(dst_formal["warnings"])

        if enc_mode == "preserve" and dst_enc.get("enabled"):
            has_plain_encryptable = any(
                it.get("category") in ENCRYPTABLE_CATEGORIES
                and (it.get("meta_json") or {}).get("crypto_op") == "plain_copy"
                for it in items_to_persist
            )
            if has_plain_encryptable:
                blockers.append(
                    {
                        "code": "INCOMPATIBLE_TARGET_ENCRYPTION_POLICY",
                        "message": "目标账号 B 已启用加密写入，preserve 模式迁入历史明文不兼容，请改选 encrypt_plaintext_only 或 reencrypt_all 重新预演",
                    }
                )

        if (
            opts["include_scope"]["native_input"]
            and src_enc.get("input_sync_policy") != drive_encryption_config.INPUT_SYNC_POLICY_EPHEMERAL
            and dst_enc.get("ever_enabled")
            and dst_enc.get("input_sync_policy") == drive_encryption_config.INPUT_SYNC_POLICY_EPHEMERAL
        ):
            blockers.append(
                {
                    "code": "INCOMPATIBLE_TARGET_INPUT_POLICY",
                    "message": "目标账号输入同步策略为 ephemeral，不支持恢复历史 input/，请先修改目标输入策略或取消勾选历史输入",
                }
            )

        for item in items_to_persist:
            if (item.get("meta_json") or {}).get("target_root") == "owner":
                continue
            tpath = str(item.get("target_path") or "")
            existing_b = dst_formal["by_relpath"].get(tpath)
            if existing_b is not None:
                b_sha = str((existing_b.get("meta_json") or {}).get("sha256") or "").strip().lower()
                b_md5 = str((existing_b.get("meta_json") or {}).get("md5") or "").strip().lower()
                s_sha = str((item.get("meta_json") or {}).get("sha256") or "").strip().lower()
                s_md5 = str((item.get("meta_json") or {}).get("md5") or "").strip().lower()
                same_digest = bool((b_sha and s_sha and b_sha == s_sha) or (b_md5 and s_md5 and b_md5 == s_md5))
                if (
                    (item.get("meta_json") or {}).get("crypto_op") == "plain_copy"
                    and same_digest
                    and int(existing_b.get("source_size") or 0) == int(item.get("source_size") or 0)
                ):
                    item["target_origin"] = "reused"
                    item["effective_transport"] = "none"
                    item["new_file_id"] = existing_b["old_file_id"]
                    item["target_digest"] = b_sha or None
                    estimated_target_bytes = max(0, estimated_target_bytes - int(item.get("target_size") or 0))
                else:
                    blockers.append(
                        {
                            "code": "TARGET_CONFLICT",
                            "file_id": item["old_file_id"],
                            "target_path": tpath,
                            "message": f"目标目录已存在同名不同内容文件「{tpath}」，为防覆盖已阻断",
                        }
                    )
                continue

            cat_it = str(item.get("category") or "")
            lrel_it = str(item.get("logical_relpath") or "")
            if cat_it in ENCRYPTABLE_CATEGORIES and cat_it != "output" and lrel_it:
                try:
                    norm_l = drive_crypto.validate_relpath(cat_it, lrel_it)
                    ckey = (cat_it, drive_crypto.canonical_collision_key(norm_l))
                    if ckey in dst_formal["by_logical_canon"]:
                        blockers.append(
                            {
                                "code": "TARGET_CONFLICT",
                                "file_id": item["old_file_id"],
                                "logical_relpath": norm_l,
                                "message": f"目标工作区已存在同逻辑路径对象「{norm_l}」，为防覆盖冲突已阻断",
                            }
                        )
                except drive_crypto.FormatError:
                    pass

        will_enable_b_enc = (
            enc_mode in {"encrypt_plaintext_only", "reencrypt_all"}
            or bool(dst_enc.get("enabled"))
            or bool(opts.get("target_new_write_encryption"))
        )
        if target_existing_dependents and will_enable_b_enc != bool(dst_enc.get("enabled")):
            warnings.append(
                {
                    "code": "TARGET_CONFIG_AFFECTS_DEPENDENTS",
                    "target_existing_dependents": sorted(target_existing_dependents),
                    "message": f"目标账号 B 已有使用者（{', '.join(sorted(target_existing_dependents))}），切流修改加密配置前需确认影响",
                }
            )

        uncovered_deps = inspect_phase1b_uncovered_dependencies(
            repo,
            owner_id,
            source_account_id=src_id,
            target_account_id=dst_id,
            subdir=resolved_subdir,
            src_drive=src_drive,
            dst_drive=dst_drive,
            src_subdir_id=src_subdir_id,
            dst_subdir_id=dst_subdir_id,
            src_permission_id=src_identity["permission_id"],
            dst_permission_id=dst_identity["permission_id"],
            include_native_input=bool(opts["include_scope"]["native_input"]),
            src_input_sync_policy=str(src_enc.get("input_sync_policy") or "encrypted"),
            rebind_source=(src_id in rebind_account_ids),
            switch_default_storage=will_switch_default_storage,
            effective_default_storage=effective_default_storage,
            vault_store=vault_store,
            stage=stage,
        )
        cutover_eligible = bool(caps.get("cutover_enabled")) and not uncovered_deps["has_uncovered"]
        if uncovered_deps["has_uncovered"]:
            if opts.get("require_cutover"):
                blockers.append(
                    {
                        "code": "DEPENDENCY_BLOCKED",
                        "uncovered_dependencies": uncovered_deps,
                        "message": "存在未覆盖依赖，当前阶段无法执行业务切流：" + "；".join(uncovered_deps["summary_messages"]),
                    }
                )
            elif caps.get("cutover_enabled"):
                warnings.append(
                    {
                        "code": "UNCOVERED_DEPENDENCIES_COPY_ONLY",
                        "uncovered_dependencies": uncovered_deps,
                        "message": "检测到当前阶段未覆盖的插件/模型/数据集/训练或输入依赖，仅允许隔离复制验证，禁止执行业务切流："
                        + "；".join(uncovered_deps["summary_messages"]),
                    }
                )

        quota_headroom = max(MIN_QUOTA_HEADROOM_BYTES, int(estimated_target_bytes * 0.02))
        required_target_bytes = estimated_target_bytes + quota_headroom
        dst_quota = dst_identity["quota"]
        if dst_quota["status"] in {"unavailable", "incomplete"}:
            blockers.append(
                {
                    "code": "TARGET_QUOTA_UNVERIFIABLE",
                    "message": "无法验证目标账号 B 的剩余存储配额，已暂停预演签发",
                }
            )
        elif dst_quota["status"] == "known":
            free_bytes = int(dst_quota.get("free_bytes") or 0)
            if required_target_bytes > free_bytes:
                blockers.append(
                    {
                        "code": "TARGET_QUOTA_EXCEEDED",
                        "message": f"目标账号 B 可用空间不足（需要 {required_target_bytes} B，可用 {free_bytes} B）",
                        "required_bytes": required_target_bytes,
                        "free_bytes": free_bytes,
                    }
                )
        max_upload_limit = dst_quota.get("max_upload_size")
        if max_upload_limit is not None and max_single_target_bytes > max_upload_limit:
            blockers.append(
                {
                    "code": "MAX_UPLOAD_SIZE_EXCEEDED",
                    "message": f"存在单文件体积（{max_single_target_bytes} B）超过目标 Drive 上限（{max_upload_limit} B）",
                }
            )

        # Per-backend staging peak, Colab CPU qualification & traffic breakdown (§2.3, §3.3, §6.1, T10, T11)
        from .drive_account_migration_colab import (
            DEFAULT_COLAB_VM_SCRATCH_BUDGET_BYTES,
            build_colab_trust_boundary_disclosure,
            compute_item_peak_staging_bytes,
            evaluate_colab_cpu_accounts,
        )
        from .drive_account_migration_worker import DISK_RESERVE_BYTES as COLAB_VM_DISK_RESERVE_BYTES

        max_vps_item_peak = 0
        max_colab_item_peak = 0
        has_local_created = False
        has_colab_created = False
        has_seal_on_colab = False
        has_reencrypt_on_colab = False
        est_vps_dl = 0
        est_vps_ul = 0
        est_colab_dl = 0
        est_colab_ul = 0
        est_readback = 0
        local_files_count = 0
        colab_files_count = 0
        reused_files_count = 0

        for it in items_to_persist:
            origin_i = str(it.get("target_origin") or "created")
            if origin_i in {"reused", "metadata_only"}:
                it["effective_transport"] = "none"
                reused_files_count += 1
                continue
            eff_t = str(it.get("effective_transport") or "local")
            src_sz_i = max(0, int(it.get("source_size") or 0))
            tgt_sz_i = max(0, int(it.get("target_size") or src_sz_i))
            c_op_i = str((it.get("meta_json") or {}).get("crypto_op") or "plain_copy")
            item_peak = compute_item_peak_staging_bytes(
                crypto_op=c_op_i,
                source_size=src_sz_i,
                target_size=tgt_sz_i,
                plain_size=it.get("plain_size"),
            )
            if eff_t == "colab_cpu":
                has_colab_created = True
                colab_files_count += 1
                max_colab_item_peak = max(max_colab_item_peak, item_peak)
                est_colab_dl += src_sz_i
                est_colab_ul += tgt_sz_i
                est_readback += tgt_sz_i
                if c_op_i in {"seal_plaintext", "reencrypt_ciphertext"}:
                    est_readback += src_sz_i
                if c_op_i == "seal_plaintext":
                    has_seal_on_colab = True
                elif c_op_i == "reencrypt_ciphertext":
                    has_reencrypt_on_colab = True
            else:
                has_local_created = True
                local_files_count += 1
                max_vps_item_peak = max(max_vps_item_peak, item_peak)
                est_vps_dl += src_sz_i
                est_vps_ul += tgt_sz_i

        staging_peak_bytes = (max_vps_item_peak + (64 * 1024 * 1024)) if has_local_created else 0
        staging_dir = app_settings.data_dir / "migration-staging"
        try:
            probe_path = staging_dir if staging_dir.exists() else app_settings.data_dir
            probe_path.mkdir(parents=True, exist_ok=True)
            usage_fn = disk_usage_fn or shutil.disk_usage
            disk_free = int(usage_fn(probe_path).free)
            if has_local_created and staging_peak_bytes > disk_free:
                blockers.append(
                    {
                        "code": "INSUFFICIENT_STAGING_DISK",
                        "message": f"本机暂存盘可用空间不足（预计峰值 {staging_peak_bytes} B，当前可用 {disk_free} B）",
                        "staging_peak_bytes": staging_peak_bytes,
                        "disk_free_bytes": disk_free,
                    }
                )
        except OSError:
            disk_free = None

        colab_staging_peak_bytes = (
            max_colab_item_peak + COLAB_VM_DISK_RESERVE_BYTES if has_colab_created else 0
        )
        vm_budget = int(colab_disk_budget_bytes or DEFAULT_COLAB_VM_SCRATCH_BUDGET_BYTES)
        if has_colab_created and colab_staging_peak_bytes > vm_budget:
            blockers.append(
                {
                    "code": "INSUFFICIENT_COLAB_DISK",
                    "message": f"云端中转临时盘预计峰值（{colab_staging_peak_bytes} B）超出 Colab CPU 安全容量上限（{vm_budget} B）",
                    "colab_staging_peak_bytes": colab_staging_peak_bytes,
                    "colab_disk_budget_bytes": vm_budget,
                }
            )

        colab_trust_boundary: dict[str, Any] | None = None
        if opts["transport"] == "colab_cpu":
            if caps.get("colab_cpu_enabled"):
                cpu_eval = evaluate_colab_cpu_accounts(
                    repo,
                    owner_id,
                    source_account_id=src_id,
                    target_account_id=dst_id,
                    requested_colab_account_id=opts.get("colab_account_id"),
                    colab_cpu_capability_enabled=True,
                    allow_custom_provider=allow_custom_colab_provider,
                    clock=lambda: current.timestamp(),
                )
                warnings.extend(cpu_eval["selection_warnings"])
                if cpu_eval["selection_blocker"] is not None:
                    blockers.append(cpu_eval["selection_blocker"])
                else:
                    opts["effective_colab_account_id"] = cpu_eval["selected_account_id"]
                colab_trust_boundary = build_colab_trust_boundary_disclosure(
                    repo,
                    owner_id,
                    source_account_id=src_id,
                    effective_colab_account_id=cpu_eval["selected_account_id"],
                    effective_colab_account_alias=cpu_eval["selected_account_alias"],
                    encryption_mode=enc_mode,
                    colab_item_count=colab_files_count,
                    has_seal_plaintext_on_colab=has_seal_on_colab,
                    has_reencrypt_on_colab=has_reencrypt_on_colab,
                    now_epoch=current.timestamp(),
                )

        topology_snapshot = {
            "source_account_id": src_id,
            "source_alias": src_alias,
            "target_account_id": dst_id,
            "target_alias": dst_alias,
            "rebind_account_ids": rebind_account_ids,
            "untouched_third_accounts": sorted(untouched_third_accounts),
            "target_existing_dependents": sorted(target_existing_dependents),
            "current_default_storage_account_id": cur_default_storage,
            "effective_default_storage_account_id": effective_default_storage,
            "will_switch_default_storage": will_switch_default_storage,
        }
        scope_snapshot = {
            "owner_id": owner_id,
            "subdir": resolved_subdir,
            "source_identity": {
                k: v for k, v in src_identity.items() if k not in {"blockers", "warnings"}
            },
            "target_identity": {
                k: v for k, v in dst_identity.items() if k not in {"blockers", "warnings"}
            },
            "source_encryption": src_enc,
            "target_encryption": dst_enc,
            "source_key_ids": sorted(src_key_ids),
            "target_key_ids": sorted(dst_key_ids),
            "target_active_key_id": effective_dst_active_kid,
            "target_active_key_confirmed": dst_active_confirmed,
            "required_source_key_ids": sorted(required_source_key_ids),
            "keys_to_import": keys_to_import,
            "superseded_plaintexts": superseded_plaintexts,
            "retained_unreadable": retained_unreadable,
            "retained_outputs_ids": sorted(set(retained_outputs_ids)),
            "retained_outputs_versions": retained_outputs_versions,
            "selected_offloaded_ids": selected_offloaded_ids,
            "retained_offloaded_ids": retained_offloaded_ids,
            "plugins_report": plugins_report,
            "plugin_unreferenced_archive_ids": plugin_unreferenced_archive_ids,
            "models_report": models_report,
            "datasets_report": datasets_report,
            "uncovered_dependencies": uncovered_deps,
            "cutover_eligible": cutover_eligible,
            "colab_trust_boundary": colab_trust_boundary,
            "topology": topology_snapshot,
            "unscanned_scopes": unscanned_scopes,
        }

        bucket_counts: dict[str, int] = {}
        bucket_bytes: dict[str, int] = {}
        for it in items_to_persist:
            b = str(it["bucket"])
            bucket_counts[b] = bucket_counts.get(b, 0) + 1
            bucket_bytes[b] = bucket_bytes.get(b, 0) + int(it.get("source_size") or 0)

        estimates = {
            "total_files": len(items_to_persist),
            "local_files_count": local_files_count,
            "colab_cpu_files_count": colab_files_count,
            "reused_files_count": reused_files_count,
            "total_source_bytes": total_source_bytes,
            "estimated_target_bytes": estimated_target_bytes,
            "required_target_bytes_with_headroom": required_target_bytes,
            "plaintext_landing_bytes": plaintext_landing_bytes,
            "plaintext_landing_by_bucket": plaintext_landing_by_bucket,
            "staging_peak_bytes": staging_peak_bytes,
            "vps_staging_peak_bytes": staging_peak_bytes,
            "colab_staging_peak_bytes": colab_staging_peak_bytes,
            "vps_disk_free_bytes": disk_free,
            "estimated_download_bytes": total_source_bytes,
            "estimated_upload_bytes": estimated_target_bytes,
            "estimated_vps_download_bytes": est_vps_dl,
            "estimated_vps_upload_bytes": est_vps_ul,
            "estimated_colab_download_bytes": est_colab_dl,
            "estimated_colab_upload_bytes": est_colab_ul,
            "estimated_readback_bytes": est_readback,
            "estimated_retry_allowance_bytes": int((total_source_bytes + estimated_target_bytes) * 0.05),
            "bucket_counts": bucket_counts,
            "bucket_bytes": bucket_bytes,
        }

        # Hard blockers prevent issuing an executable preview_id (§6.1)
        if blockers:
            return {
                "preview_id": None,
                "can_proceed": False,
                "expires_at": None,
                "snapshot_digest": None,
                "blockers": blockers,
                "warnings": warnings,
                "scope": scope_snapshot,
                "options": opts,
                "trust_boundary": colab_trust_boundary,
                "estimates": estimates,
                "capabilities": caps,
            }

        # Compute immutable snapshot digest & persist atomically
        digest_payload = {
            "owner_id": owner_id,
            "kind": "initial",
            "scope": scope_snapshot,
            "options": opts,
            "items": [
                {
                    "old_file_id": it["old_file_id"],
                    "bucket": it["bucket"],
                    "category": it.get("category"),
                    "source_parent_id": it["source_parent_id"],
                    "source_version": it["source_version"],
                    "source_revision": it["source_revision"],
                    "source_digest": it["source_digest"],
                    "source_size": it["source_size"],
                    "source_encrypted": bool(it.get("source_encrypted")),
                    "source_key_id": it.get("source_key_id"),
                }
                for it in sorted(items_to_persist, key=lambda x: x["old_file_id"])
            ],
            "refs": sorted(
                refs_to_persist,
                key=lambda r: (r["entity_type"], r["entity_id"], r["role"]),
            ),
        }
        snapshot_digest = _sha256_json(digest_payload)
        preview_id = f"migprev-{uuid.uuid4().hex[:24]}"
        expires_at = current + timedelta(seconds=max(60, int(ttl_seconds)))

        report_doc = {
            "warnings": warnings,
            "estimates": estimates,
            "topology": topology_snapshot,
            "unscanned_scopes": unscanned_scopes,
            "superseded_plaintexts": superseded_plaintexts,
            "retained_unreadable": retained_unreadable,
            "retained_outputs_count": len(retained_outputs_ids),
            "keys_to_import": keys_to_import,
        }

        with store.db_lock(), store.Session.begin() as session:
            store.begin_immediate(session)
            session.add(
                DriveAccountMigrationPreviewRow(
                    id=preview_id,
                    owner_id=owner_id,
                    kind="initial",
                    job_id=None,
                    expires_at=expires_at,
                    consumed_at=None,
                    snapshot_digest=snapshot_digest,
                    scope_json=scope_snapshot,
                    options_json=opts,
                    report_json=report_doc,
                    state="ready",
                    created_at=current,
                    updated_at=current,
                )
            )
            persisted_item_ids_by_old: dict[str, str] = {}
            for it in items_to_persist:
                item_uid = uuid.uuid4().hex
                persisted_item_ids_by_old[str(it["old_file_id"])] = item_uid
                session.add(
                    DriveAccountMigrationItemRow(
                        id=item_uid,
                        preview_id=preview_id,
                        job_id=None,
                        owner_id=owner_id,
                        old_file_id=it["old_file_id"],
                        bucket=it["bucket"],
                        category=it.get("category"),
                        group_id=it.get("group_id"),
                        source_parent_id=it.get("source_parent_id"),
                        source_name=it.get("source_name"),
                        source_relpath=it.get("source_relpath"),
                        source_version=it.get("source_version"),
                        source_revision=it.get("source_revision"),
                        source_digest=it.get("source_digest"),
                        source_size=it.get("source_size"),
                        source_key_id=it.get("source_key_id"),
                        source_encrypted=bool(it.get("source_encrypted")),
                        target_path=it.get("target_path"),
                        new_file_id=it.get("new_file_id"),
                        target_digest=it.get("target_digest"),
                        target_size=it.get("target_size"),
                        target_key_id=it.get("target_key_id"),
                        plain_sha256=it.get("plain_sha256"),
                        plain_size=it.get("plain_size"),
                        target_origin=str(it.get("target_origin") or "created"),
                        effective_transport=it.get("effective_transport"),
                        checkpoint="pending",
                        state="pending",
                        cleanup_eligible=False,
                        meta_json=it.get("meta_json") or {},
                        created_at=current,
                        updated_at=current,
                    )
                )
            for ref in refs_to_persist:
                resolved_item_id = ref.get("item_id")
                if not resolved_item_id and ref.get("old_file_id_ref"):
                    resolved_item_id = persisted_item_ids_by_old.get(str(ref["old_file_id_ref"]))
                session.add(
                    DriveAccountMigrationRefRow(
                        id=uuid.uuid4().hex,
                        preview_id=preview_id,
                        job_id=None,
                        owner_id=owner_id,
                        item_id=resolved_item_id,
                        entity_type=ref["entity_type"],
                        entity_id=ref["entity_id"],
                        role=ref["role"],
                        group_id=ref.get("group_id"),
                        expected_version=ref.get("expected_version"),
                        action=ref["action"],
                        mapping_json=ref.get("mapping_json") or {},
                        created_at=current,
                        updated_at=current,
                    )
                )

        return {
            "preview_id": preview_id,
            "can_proceed": True,
            "expires_at": utc_isoformat(expires_at),
            "snapshot_digest": snapshot_digest,
            "blockers": [],
            "warnings": warnings,
            "scope": scope_snapshot,
            "options": opts,
            "trust_boundary": colab_trust_boundary,
            "estimates": estimates,
            "capabilities": caps,
        }
    finally:
        if owns_src and getattr(src_drive, "_owns_client", False):
            src_drive.client.close()
        if owns_dst and getattr(dst_drive, "_owns_client", False):
            dst_drive.client.close()


# ---------------------------------------------------------------------------
# Preview Consumption, Atomic Job Creation, Idempotency & Lease Fencing (T03)
# ---------------------------------------------------------------------------


def consume_preview_and_create_job(
    store_or_repo,
    owner_id: str,
    *,
    preview_id: str,
    idempotency_key: str,
    request_payload: dict[str, Any] | None = None,
    phase_mode: str = "standard",
    vault: DriveVaultStore | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Atomically check idempotency, consume an immutable preview, acquire owner guard, and create a job.

    Order of checks (§7.2):
    1. Caller identity/owner validation
    2. Idempotency command ledger check (replay returns original result even if preview later expired)
    3. Preview validity, expiry, and one-time consumption + owner-level guard acquisition
    """
    owner = str(owner_id or "").strip()
    pid = str(preview_id or "").strip()
    idem = str(idempotency_key or "").strip()
    if not owner or not pid:
        raise APIError("VALIDATION_ERROR", "owner_id 与 preview_id 不能为空", 422)
    if not idem:
        raise APIError("IDEMPOTENCY_KEY_REQUIRED", "创建迁移作业必须提供 Idempotency-Key", 422)

    store = _store_of(store_or_repo)
    current = now or utcnow()
    canonical_req = {
        "preview_id": pid,
        "phase_mode": phase_mode,
        "payload": dict(request_payload or {}),
    }
    req_hash = _sha256_json(canonical_req)

    try:
        with store.db_lock(), store.Session.begin() as session:
            store.begin_immediate(session)

            # 1. Check idempotency ledger BEFORE checking preview expiry (§7.2)
            existing_cmd = session.scalar(
                select(DriveAccountMigrationCommandRow).where(
                    DriveAccountMigrationCommandRow.owner_id == owner,
                    DriveAccountMigrationCommandRow.idempotency_key == idem,
                ).with_for_update()
            )
            if existing_cmd is not None:
                if existing_cmd.request_hash != req_hash:
                    raise APIError("IDEMPOTENCY_CONFLICT", "相同 Idempotency-Key 已用于不同请求参数", 409)
                if isinstance(existing_cmd.result_json, dict):
                    return {**existing_cmd.result_json, "replayed": True}
                return {"job_id": existing_cmd.job_id, "state": existing_cmd.state, "replayed": True}

            # 2. Load & validate preview
            prow = session.scalar(
                select(DriveAccountMigrationPreviewRow).where(
                    DriveAccountMigrationPreviewRow.id == pid,
                    DriveAccountMigrationPreviewRow.owner_id == owner,
                ).with_for_update()
            )
            if prow is None:
                raise APIError("PREVIEW_NOT_FOUND", "迁移预演快照不存在或不属于当前用户", 404)
            if prow.kind != "initial":
                raise APIError("PREVIEW_KIND_MISMATCH", "只能使用初始迁移预演创建作业", 409)
            if prow.consumed_at is not None or prow.state == "consumed":
                raise APIError("PREVIEW_ALREADY_CONSUMED", "该预演快照已被消费，请重新预演", 409)
            exp = _as_utc(prow.expires_at)
            if exp is None or exp <= current or prow.state == "expired":
                prow.state = "expired"
                prow.updated_at = current
                raise APIError("PREVIEW_EXPIRED", "预演快照已过期，请重新执行预演", 409)

            scope_doc = prow.scope_json if isinstance(prow.scope_json, dict) else {}
            topology = scope_doc.get("topology") if isinstance(scope_doc.get("topology"), dict) else {}
            src_id = str(topology.get("source_account_id") or "").strip()
            dst_id = str(topology.get("target_account_id") or "").strip()
            subdir = str(scope_doc.get("subdir") or native_drive_subdir()).strip()
            if not src_id or not dst_id:
                raise APIError("PREVIEW_CORRUPT", "预演快照缺少源或目标物理账号信息", 409)

            # 2b. Verify explicit key-import consent & policy/key version stability since preview (§3.1, §6.1)
            payload_dict = dict(request_payload or {})
            effective_phase_mode = (
                "copy_only"
                if (
                    phase_mode == "copy_only"
                    or payload_dict.get("copy_only") is True
                    or payload_dict.get("confirm_copy_only") is True
                )
                else phase_mode
            )
            keys_to_import = list(scope_doc.get("keys_to_import") or [])
            if keys_to_import and payload_dict.get("confirm_key_import") is not True:
                raise APIError(
                    "KEY_IMPORT_CONFIRMATION_REQUIRED",
                    "本次迁移需从源账号向目标账号导入历史只读密钥，必须显式确认 confirm_key_import=true",
                    422,
                )

            src_scope = VaultScope(owner, src_id, subdir)
            dst_scope = VaultScope(owner, dst_id, subdir)
            src_cfg_row = session.get(SettingRow, drive_encryption_config.config_setting_id(src_scope))
            dst_cfg_row = session.get(SettingRow, drive_encryption_config.config_setting_id(dst_scope))
            cur_src_pv = int((src_cfg_row.data or {}).get("policy_version") or 0) if src_cfg_row else 0
            cur_dst_pv = int((dst_cfg_row.data or {}).get("policy_version") or 0) if dst_cfg_row else 0
            exp_src_pv = int((scope_doc.get("source_encryption") or {}).get("policy_version") or 0)
            exp_dst_pv = int((scope_doc.get("target_encryption") or {}).get("policy_version") or 0)
            if cur_src_pv != exp_src_pv or cur_dst_pv != exp_dst_pv:
                raise APIError(
                    "POLICY_VERSION_CONFLICT",
                    "源或目标账号的加密策略版本在预演后已发生变化，请重新执行预演",
                    409,
                )

            expected_dst_kid = scope_doc.get("target_active_key_id")
            opts_doc = dict(prow.options_json) if isinstance(prow.options_json, dict) else {}
            if opts_doc.get("transport") == "colab_cpu":
                require_migration_capability("colab_cpu_enabled")
                if payload_dict.get("confirm_colab_trust_boundary") is not True:
                    raise APIError(
                        "COLAB_TRUST_BOUNDARY_CONFIRMATION_REQUIRED",
                        "使用 Colab CPU 云端中转必须明确确认信任边界与令牌/密钥下发告知（confirm_colab_trust_boundary=true）",
                        422,
                    )
                opts_doc["colab_trust_accepted"] = True
                opts_doc["colab_trust_accepted_at"] = utc_isoformat(current)
            enc_mode = str(opts_doc.get("encryption_mode") or "preserve")
            if expected_dst_kid or enc_mode in {"encrypt_plaintext_only", "reencrypt_all"}:
                vstore = vault or DriveVaultStore()
                try:
                    dst_vst = vstore.get_status(dst_scope)
                except (DriveVaultError, drive_crypto.InvalidKeyError) as exc:
                    raise APIError("VAULT_CORRUPT", f"目标密钥环检查失败：{str(exc)[:140]}", 409) from exc
                if dst_vst.active_key_id != expected_dst_kid:
                    raise APIError(
                        "KEY_VERSION_CHANGED",
                        "目标账号活动密钥在预演后已发生变化（轮换或失效），请重新执行预演",
                        409,
                    )
                if enc_mode in {"encrypt_plaintext_only", "reencrypt_all"}:
                    active_entry = next((k for k in dst_vst.keys if k.key_id == dst_vst.active_key_id), None)
                    if active_entry is None or not active_entry.backup_confirmed:
                        raise APIError(
                            "MISSING_KEY",
                            "目标账号活动密钥尚未确认备份，禁止启动迁移",
                            409,
                        )

            frozen_items = list(
                session.scalars(
                    select(DriveAccountMigrationItemRow).where(DriveAccountMigrationItemRow.preview_id == pid)
                ).all()
            )
            total_src_bytes = sum(max(0, int(r.source_size or 0)) for r in frozen_items)

            job_id = f"migjob-{uuid.uuid4().hex[:24]}"

            # 3. Create job row & acquire cross-process owner guard (PK owner_id enforces <= 1 active job)
            job = DriveAccountMigrationJobRow(
                id=job_id,
                owner_id=owner,
                preview_id=pid,
                idempotency_key=idem,
                request_hash=req_hash,
                source_account_id=src_id,
                target_account_id=dst_id,
                subdir=subdir,
                source_identity_json=scope_doc.get("source_identity") or {},
                target_identity_json=scope_doc.get("target_identity") or {},
                topology_json=topology,
                options_json=opts_doc,
                progress_json={
                    "stage": "queued",
                    "total_items": len(frozen_items),
                    "pending_items": len(frozen_items),
                    "in_progress_items": 0,
                    "completed_items": 0,
                    "failed_items": 0,
                    "conflict_items": 0,
                    "cancelled_items": 0,
                    "source_bytes_total": total_src_bytes,
                    "source_bytes_completed": 0,
                    "download_bytes": 0,
                    "upload_bytes": 0,
                    "readback_bytes": 0,
                    "retry_count": 0,
                },
                key_prep_json={
                    "keys_ready": False,
                    "planned_import_key_ids": keys_to_import,
                    "required_source_key_ids": list(scope_doc.get("required_source_key_ids") or []),
                    "expected_target_active_key_id": expected_dst_kid,
                },
                publish_guard_json={},
                cutover_summary_json={},
                cutover_committed_at=None,
                validation_json={},
                finalization_json={},
                phase_mode=effective_phase_mode,
                state="queued",
                version=0,
                lease_epoch=0,
                lease_token=None,
                lease_until=None,
                created_at=current,
                updated_at=current,
            )
            session.add(job)
            session.flush()

            acquire_migration_guard_in_tx(
                session,
                owner_id=owner,
                job_id=job_id,
                source_account_id=src_id,
                target_account_id=dst_id,
                subdir=subdir,
                guard_phase="active",
                now=current,
            )

            # 4. Mark preview consumed & backfill job_id onto frozen items and refs
            prow.consumed_at = current
            prow.state = "consumed"
            prow.job_id = job_id
            prow.updated_at = current

            for item_row in frozen_items:
                item_row.job_id = job_id
                item_row.updated_at = current

            for ref_row in session.scalars(
                select(DriveAccountMigrationRefRow).where(DriveAccountMigrationRefRow.preview_id == pid)
            ).all():
                ref_row.job_id = job_id
                ref_row.updated_at = current

            result_summary = public_migration_job(job)
            session.add(
                DriveAccountMigrationCommandRow(
                    id=uuid.uuid4().hex,
                    owner_id=owner,
                    idempotency_key=idem,
                    action="create_job",
                    request_hash=req_hash,
                    job_id=job_id,
                    state="completed",
                    result_json=result_summary,
                    created_at=current,
                    updated_at=current,
                )
            )
            session.flush()
            return {**result_summary, "replayed": False}
    except IntegrityError as exc:
        # Handle race condition between concurrent processes cleanly
        with store.db_lock(), store.Session() as session:
            existing_cmd = session.scalar(
                select(DriveAccountMigrationCommandRow).where(
                    DriveAccountMigrationCommandRow.owner_id == owner,
                    DriveAccountMigrationCommandRow.idempotency_key == idem,
                )
            )
            if existing_cmd is not None:
                if existing_cmd.request_hash != req_hash:
                    raise APIError("IDEMPOTENCY_CONFLICT", "相同 Idempotency-Key 已用于不同请求参数", 409) from exc
                if isinstance(existing_cmd.result_json, dict):
                    return {**existing_cmd.result_json, "replayed": True}
            existing_guard = session.get(DriveAccountMigrationGuardRow, owner)
            if existing_guard is not None:
                raise APIError(
                    "MIGRATION_ALREADY_ACTIVE",
                    f"并发冲突：当前用户已有未结束的迁移作业（{existing_guard.job_id}）",
                    409,
                ) from exc
        raise APIError("CONFLICT", "迁移作业创建发生并发冲突，请刷新后重试", 409) from exc


def acquire_job_lease(
    store_or_repo,
    owner_id: str,
    job_id: str,
    *,
    expected_states: tuple[str, ...] | set[str] | frozenset[str] = ("queued", "preparing", "running"),
    ttl_seconds: int = DEFAULT_LEASE_TTL_SECONDS,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Acquire or take over a job lease by incrementing ``lease_epoch`` and issuing a fresh token (§4.2)."""
    store = _store_of(store_or_repo)
    current = now or utcnow()
    lease_until = current + timedelta(seconds=max(10, int(ttl_seconds)))
    token = secrets.token_urlsafe(32)
    with store.db_lock(), store.Session.begin() as session:
        store.begin_immediate(session)
        job = session.scalar(
            select(DriveAccountMigrationJobRow).where(
                DriveAccountMigrationJobRow.id == job_id,
                DriveAccountMigrationJobRow.owner_id == owner_id,
            ).with_for_update()
        )
        if job is None:
            raise APIError("NOT_FOUND", "迁移作业不存在", 404)
        if job.state not in expected_states:
            raise APIError(
                "INVALID_JOB_STATE",
                f"作业当前状态（{job.state}）不允许获取执行租约",
                409,
            )
        existing_until = _as_utc(job.lease_until)
        if job.lease_token and existing_until is not None and existing_until > current:
            raise APIError(
                "LEASE_HELD",
                "迁移作业当前正由另一执行器持有有效租约",
                409,
            )
        job.lease_epoch = int(job.lease_epoch or 0) + 1
        job.lease_token = token
        job.lease_until = lease_until
        job.version = int(job.version or 0) + 1
        job.updated_at = current
        session.flush()
        return {
            "job_id": job.id,
            "state": job.state,
            "version": job.version,
            "lease_epoch": job.lease_epoch,
            "lease_token": token,
            "lease_until": utc_isoformat(lease_until),
        }


def renew_job_lease(
    store_or_repo,
    owner_id: str,
    job_id: str,
    *,
    lease_epoch: int,
    lease_token: str,
    ttl_seconds: int = DEFAULT_LEASE_TTL_SECONDS,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Renew an active lease only if ``(lease_epoch, lease_token)`` still matches and has not expired."""
    store = _store_of(store_or_repo)
    current = now or utcnow()
    lease_until = current + timedelta(seconds=max(10, int(ttl_seconds)))
    with store.db_lock(), store.Session.begin() as session:
        store.begin_immediate(session)
        job = session.scalar(
            select(DriveAccountMigrationJobRow).where(
                DriveAccountMigrationJobRow.id == job_id,
                DriveAccountMigrationJobRow.owner_id == owner_id,
            ).with_for_update()
        )
        if job is None:
            raise APIError("NOT_FOUND", "迁移作业不存在", 404)
        existing_until = _as_utc(job.lease_until)
        if (
            int(job.lease_epoch or 0) != int(lease_epoch)
            or not job.lease_token
            or not secrets.compare_digest(job.lease_token, str(lease_token or ""))
            or existing_until is None
            or existing_until <= current
        ):
            raise APIError("LEASE_LOST", "执行租约已失效或被新代次接管，必须停止外部请求", 409)
        job.lease_until = lease_until
        job.updated_at = current
        session.flush()
        return {
            "job_id": job.id,
            "version": job.version,
            "lease_epoch": job.lease_epoch,
            "lease_until": utc_isoformat(lease_until),
        }


def advance_job_state(
    store_or_repo,
    owner_id: str,
    job_id: str,
    *,
    expected_state: str,
    expected_version: int,
    lease_epoch: int,
    lease_token: str,
    new_state: str,
    guard_phase: str | None = None,
    publish_scope: dict[str, Any] | None = None,
    progress_patch: dict[str, Any] | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Optimistically advance job state fenced by ``(state, version, lease_epoch, lease_token, lease_until)``."""
    store = _store_of(store_or_repo)
    current = now or utcnow()
    with store.db_lock(), store.Session.begin() as session:
        store.begin_immediate(session)
        job = session.scalar(
            select(DriveAccountMigrationJobRow).where(
                DriveAccountMigrationJobRow.id == job_id,
                DriveAccountMigrationJobRow.owner_id == owner_id,
            ).with_for_update()
        )
        if job is None:
            raise APIError("NOT_FOUND", "迁移作业不存在", 404)
        existing_until = _as_utc(job.lease_until)
        if (
            job.state != expected_state
            or int(job.version or 0) != int(expected_version)
            or int(job.lease_epoch or 0) != int(lease_epoch)
            or not job.lease_token
            or not secrets.compare_digest(job.lease_token, str(lease_token or ""))
            or existing_until is None
            or existing_until <= current
        ):
            raise APIError(
                "LEASE_LOST",
                "作业状态、版本或执行租约已变化，旧执行器禁止推进检查点",
                409,
            )
        job.state = new_state
        if new_state == "paused":
            job.paused_from_state = expected_state
        if isinstance(progress_patch, dict):
            job.progress_json = {**(job.progress_json or {}), **progress_patch}
        job.version = int(job.version or 0) + 1
        job.updated_at = current
        if guard_phase is not None:
            update_migration_guard_phase_in_tx(
                session,
                owner_id=owner_id,
                job_id=job_id,
                guard_phase=guard_phase,
                publish_scope=publish_scope,
                now=current,
            )
        session.flush()
        return public_migration_job(job)


def detect_scope_drift_after_pause(
    frozen_item_ids: set[str],
    current_remote_ids: set[str],
    *,
    core_remote_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Enforce 'preview only shrinks, never expands' invariant (§1.3, §4.2, T03).

    Newly added remote files are NEVER merged into an existing job. If any new core file
    appeared since the preview was frozen, resuming/cutting over is blocked with ``SOURCE_DRIFTED``.
    """
    added_ids = sorted(current_remote_ids - frozen_item_ids)
    removed_ids = sorted(frozen_item_ids - current_remote_ids)
    added_core_ids = (
        sorted((current_remote_ids & core_remote_ids) - frozen_item_ids)
        if core_remote_ids is not None
        else added_ids
    )
    blocked = bool(added_core_ids)
    return {
        "drifted": bool(added_ids or removed_ids),
        "blocked": blocked,
        "error_code": "SOURCE_DRIFTED" if blocked else None,
        "added_file_ids": added_ids,
        "added_core_file_ids": added_core_ids,
        "removed_file_ids": removed_ids,
        "requires_repreview": blocked,
    }


# ---------------------------------------------------------------------------
# Single-Transaction Cross-Account Cutover & Restart Reconciliation (§4.4, T06)
# ---------------------------------------------------------------------------


def execute_cross_account_cutover(
    store_or_repo,
    owner_id: str,
    *,
    job_id: str,
    expected_version: int,
    lease_epoch: int,
    lease_token: str,
    manifest_digest: str,
    cutover_plan: dict[str, Any],
    fault_hook: Callable[[str], None] | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Commit all DB business references, target encryption config, delegations, and commit proof in ONE TX (§4.4).

    Strictly forbidden inside this transaction:
    - Any network I/O
    - Any Vault file writes
    - Any implicit-commit Repository calls

    Any failed precondition, rowcount mismatch, or injected crash rolls back the entire transaction.
    """
    owner = str(owner_id or "").strip()
    store = _store_of(store_or_repo)
    current = now or utcnow()
    now_iso = utc_isoformat(current)
    plan = dict(cutover_plan or {})

    def _maybe_fault(stage_name: str) -> None:
        if fault_hook is not None:
            fault_hook(stage_name)

    with drive_outputs_governance._reference_migration_locks(store):
        with store.db_lock(), store.Session.begin() as session:
            store.begin_immediate(session)

            # 1. Lock owner guard and job in deterministic order; validate state/version/lease/digest/uncommitted
            guard = session.scalar(
                select(DriveAccountMigrationGuardRow)
                .where(DriveAccountMigrationGuardRow.owner_id == owner)
                .with_for_update()
            )
            if guard is None or guard.job_id != job_id:
                raise APIError("LEASE_LOST", "迁移占位记录缺失或不匹配，禁止提交切流", 409)

            job = session.scalar(
                select(DriveAccountMigrationJobRow)
                .where(
                    DriveAccountMigrationJobRow.id == job_id,
                    DriveAccountMigrationJobRow.owner_id == owner,
                )
                .with_for_update()
            )
            if job is None:
                raise APIError("NOT_FOUND", "迁移作业不存在", 404)
            if job.phase_mode == "copy_only":
                raise APIError(
                    "MIGRATION_PHASE_DISABLED",
                    "隔离复制验证作业（Phase 1A）禁止升级或执行业务切流",
                    409,
                )
            if job.cutover_committed_at is not None:
                raise APIError("CUTOVER_ALREADY_COMMITTED", "该迁移作业已完成切流提交，禁止重复切流", 409)
            if job.state not in {"publishing", "cutting_over"}:
                raise APIError("INVALID_JOB_STATE", f"作业状态 {job.state} 不允许执行切流事务", 409)
            existing_until = _as_utc(job.lease_until)
            if (
                int(job.version or 0) != int(expected_version)
                or int(job.lease_epoch or 0) != int(lease_epoch)
                or not job.lease_token
                or not secrets.compare_digest(job.lease_token, str(lease_token or ""))
                or existing_until is None
                or existing_until <= current
            ):
                raise APIError("LEASE_LOST", "切流事务前版本或执行租约校验失败", 409)

            expected_manifest = str((job.publish_guard_json or {}).get("manifest_digest") or "").strip()
            if expected_manifest and expected_manifest != str(manifest_digest or "").strip():
                raise APIError("MANIFEST_DIGEST_MISMATCH", "发布清单摘要不匹配，已拒绝提交切流", 409)

            src_acct = str(job.source_account_id)
            dst_acct = str(job.target_account_id)
            subdir = str(job.subdir)
            src_scope = VaultScope(owner, src_acct, subdir)
            dst_scope = VaultScope(owner, dst_acct, subdir)

            # 2. Re-verify DB encryption policy versions, Vault prepared fingerprints, and migration-internal topology
            src_cfg_id = drive_encryption_config.config_setting_id(src_scope)
            dst_cfg_id = drive_encryption_config.config_setting_id(dst_scope)
            src_cfg_row = session.scalar(
                select(SettingRow).where(SettingRow.id == src_cfg_id, SettingRow.owner_id == owner).with_for_update()
            )
            dst_cfg_row = session.scalar(
                select(SettingRow).where(SettingRow.id == dst_cfg_id, SettingRow.owner_id == owner).with_for_update()
            )
            cur_src_pv = int((src_cfg_row.data or {}).get("policy_version") or 0) if src_cfg_row else 0
            cur_dst_pv = int((dst_cfg_row.data or {}).get("policy_version") or 0) if dst_cfg_row else 0

            if "expected_source_policy_version" in plan and cur_src_pv != int(plan["expected_source_policy_version"]):
                raise APIError("POLICY_VERSION_CONFLICT", "源账号加密策略版本已变化，已中止切流", 409)
            if "expected_target_policy_version" in plan and cur_dst_pv != int(plan["expected_target_policy_version"]):
                raise APIError("POLICY_VERSION_CONFLICT", "目标账号加密策略版本已变化，已中止切流", 409)

            expected_vault_fps = plan.get("expected_prepared_vault_fingerprints")
            if expected_vault_fps is not None:
                key_prep = job.key_prep_json if isinstance(job.key_prep_json, dict) else {}
                prepared_fps = set(str(k) for k in (key_prep.get("target_key_ids") or []))
                if not key_prep.get("keys_ready") or not set(str(k) for k in expected_vault_fps).issubset(prepared_fps):
                    raise APIError("MISSING_KEY", "目标 Vault 已准备密钥指纹快照校验未通过，禁止提交切流", 409)

            model_updates = list(plan.get("model_updates") or [])
            dataset_updates = list(plan.get("dataset_updates") or [])
            covered_model_ids = {str(m["model_id"]) for m in model_updates if isinstance(m, dict) and m.get("model_id")}
            retained_model_ids = {str(m) for m in (plan.get("retained_model_ids") or []) if m}
            covered_dataset_ids = {str(d["dataset_id"]) for d in dataset_updates if isinstance(d, dict) and d.get("dataset_id")}
            retained_dataset_ids = {str(d) for d in (plan.get("retained_dataset_ids") or []) if d}

            rebind_ids = list(plan.get("rebind_account_ids") or [])
            switch_default_storage = bool(plan.get("switch_default_storage", False))

            topo = account_lifecycle.validate_cross_account_cutover_in_tx(
                session,
                owner,
                source_account_id=src_acct,
                target_account_id=dst_acct,
                subdir=subdir,
                rebind_account_ids=rebind_ids,
                switch_default_storage=switch_default_storage,
                covered_model_ids=covered_model_ids,
                retained_model_ids=retained_model_ids,
                covered_dataset_ids=covered_dataset_ids,
                retained_dataset_ids=retained_dataset_ids,
                expected_default_storage_account_id=plan.get("expected_default_storage_account_id"),
            )
            _maybe_fault("after_validation")

            # 3. Write B encryption config in settings (A's encryption config & Vault remain completely untouched!)
            target_enc_patch = plan.get("target_encryption_config")
            if isinstance(target_enc_patch, dict):
                prev_dst_data = dict(dst_cfg_row.data or {}) if dst_cfg_row is not None else {}
                new_enabled = bool(target_enc_patch.get("enabled", prev_dst_data.get("enabled", False)))
                new_policy = str(
                    target_enc_patch.get("input_sync_policy")
                    or prev_dst_data.get("input_sync_policy")
                    or drive_encryption_config.INPUT_SYNC_POLICY_ENCRYPTED
                )
                if new_policy not in drive_encryption_config.VALID_INPUT_SYNC_POLICIES:
                    raise APIError("VALIDATION_ERROR", f"无效的目标 input_sync_policy：{new_policy}", 422)
                dst_enc_payload = {
                    "kind": "drive_encryption_config",
                    "scope": dst_scope.to_dict(),
                    "scope_digest": dst_scope.digest,
                    "enabled": new_enabled,
                    "input_sync_policy": new_policy,
                    "policy_version": cur_dst_pv + 1,
                    "active_key_id": target_enc_patch.get("active_key_id", prev_dst_data.get("active_key_id")),
                    "vault_initialized": bool(
                        target_enc_patch.get("vault_initialized", prev_dst_data.get("vault_initialized", False))
                    ),
                    "ever_enabled": bool(
                        prev_dst_data.get("ever_enabled")
                        or target_enc_patch.get("ever_enabled")
                        or new_enabled
                    ),
                    "updated_at": now_iso,
                }
                if dst_cfg_row is None:
                    session.add(
                        SettingRow(
                            id=dst_cfg_id,
                            owner_id=owner,
                            data=dst_enc_payload,
                            version=0,
                            created_at=current,
                            updated_at=current,
                        )
                    )
                else:
                    dst_cfg_row.data = dst_enc_payload
                    dst_cfg_row.version = int(dst_cfg_row.version or 0) + 1
                    dst_cfg_row.updated_at = current
            _maybe_fault("after_target_encryption_config")

            # 4. Batch rewrite outputs, redirects, ImgBed, workflow prefs/covers/caches, workspace entries, locations
            ref_summary = drive_outputs_governance.migrate_output_references_batch_in_session(
                session,
                owner,
                source_account_id=src_acct,
                target_account_id=dst_acct,
                native_subdir=subdir,
                file_id_map=plan.get("file_id_map") or {},
                output_file_ids=plan.get("output_file_ids"),
                redirect_metadata=plan.get("redirect_metadata") or {"reason": "cross_account_migration"},
                workflow_migrations=plan.get("workflow_migrations"),
                workspace_entries=plan.get("workspace_entries"),
                migrated_output_locations=plan.get("migrated_output_locations"),
                retained_output_locations=plan.get("retained_output_locations"),
                offloaded_file_ids=plan.get("offloaded_file_ids"),
                migration_job_id=job_id,
                migrate_workflow_prefs=bool(plan.get("migrate_workflow_prefs", True)),
                now=current,
            )
            _maybe_fault("after_output_references")

            # 3b. Migrate account-isolated plugin settings onto B (leaving A untouched, §5.1)
            plugin_settings_migrated = False
            pl_mig = plan.get("plugin_settings_migration")
            if isinstance(pl_mig, dict) and pl_mig.get("source_settings_key") and pl_mig.get("target_settings_key"):
                src_pl_key = str(pl_mig["source_settings_key"])
                dst_pl_key = str(pl_mig["target_settings_key"])
                src_pl_row = session.scalar(
                    select(SettingRow)
                    .where(SettingRow.id == src_pl_key, SettingRow.owner_id == owner)
                    .with_for_update()
                )
                if src_pl_row is not None and isinstance(src_pl_row.data, dict):
                    src_pl_data = dict(src_pl_row.data)
                    if isinstance(src_pl_data.get("pending_commit"), dict) and src_pl_data["pending_commit"].get("id"):
                        raise APIError(
                            "PLUGIN_PENDING_MUTATION",
                            "切流事务检测到源账号存在未完成的插件变更日志，已回滚",
                            409,
                        )
                    dst_pl_row = session.scalar(
                        select(SettingRow)
                        .where(SettingRow.id == dst_pl_key, SettingRow.owner_id == owner)
                        .with_for_update()
                    )
                    dst_prev_pl = dict(dst_pl_row.data or {}) if dst_pl_row is not None else {}
                    merged_pl = {**dst_prev_pl, **src_pl_data, "drive_account_id": dst_acct, "updated_at": now_iso}
                    merged_pl.pop("pending_commit", None)
                    if dst_pl_row is None:
                        session.add(
                            SettingRow(
                                id=dst_pl_key,
                                owner_id=owner,
                                data=merged_pl,
                                version=0,
                                created_at=current,
                                updated_at=current,
                            )
                        )
                    else:
                        dst_pl_row.data = merged_pl
                        dst_pl_row.version = int(dst_pl_row.version or 0) + 1
                        dst_pl_row.updated_at = current
                    plugin_settings_migrated = True

            # 4b. Batch update models (keeping stable model_id, verifying exact expected count & version)
            models_updated = 0
            for mspec in model_updates:
                mid = str(mspec.get("model_id") or "").strip()
                if not mid:
                    raise APIError("VALIDATION_ERROR", "model_updates 项缺少 model_id", 422)
                mrow = session.scalar(
                    select(ModelLibraryRow)
                    .where(ModelLibraryRow.id == mid, ModelLibraryRow.owner_id == owner)
                    .with_for_update()
                )
                if mrow is None:
                    raise APIError("DEPENDENCY_BLOCKED", f"待切流模型索引 {mid} 不存在，事务已回滚", 409)
                if mspec.get("expected_version") is not None and int(mrow.version or 0) != int(mspec["expected_version"]):
                    raise APIError("SOURCE_DRIFTED", f"模型索引 {mid} 版本已变化，事务已回滚", 409)
                mpatch = dict(mspec.get("patch") or {})
                patch_row(mrow, mpatch, now=current)
                models_updated += 1
            if models_updated != len(model_updates):
                raise APIError("CUTOVER_ROWCOUNT_MISMATCH", "模型索引更新行数不符，事务已回滚", 409)

            # 4c. Batch update datasets & dataset items atomically (prohibiting partial/mixed updates)
            datasets_updated = 0
            dataset_items_updated = 0
            for dspec in dataset_updates:
                did = str(dspec.get("dataset_id") or "").strip()
                if not did:
                    raise APIError("VALIDATION_ERROR", "dataset_updates 项缺少 dataset_id", 422)
                drow = session.scalar(
                    select(TrainDatasetRow)
                    .where(TrainDatasetRow.id == did, TrainDatasetRow.owner_id == owner)
                    .with_for_update()
                )
                if drow is None or drow.state == "deleted":
                    raise APIError("DEPENDENCY_BLOCKED", f"待切流数据集 {did} 不存在或已删除，事务已回滚", 409)
                if dspec.get("expected_version") is not None and int(drow.version or 0) != int(dspec["expected_version"]):
                    raise APIError("DATASET_DRIFTED", f"数据集 {did} 版本在切流事务前发生变化，事务已回滚", 409)
                dpatch = dict(dspec.get("patch") or {})
                dpatch["drive_account_id"] = dst_acct
                patch_row(drow, dpatch, now=current)
                datasets_updated += 1

                item_id_map = dspec.get("item_drive_file_map") if isinstance(dspec.get("item_drive_file_map"), dict) else {}
                exp_member_vers = (
                    dspec.get("expected_member_versions")
                    if isinstance(dspec.get("expected_member_versions"), dict)
                    else None
                )
                ds_items = session.scalars(
                    select(TrainDatasetItemRow).where(
                        TrainDatasetItemRow.owner_id == owner,
                        TrainDatasetItemRow.dataset_id == did,
                        TrainDatasetItemRow.state != "deleted",
                    ).with_for_update()
                ).all()
                if item_id_map and {ds_item.id for ds_item in ds_items} != set(item_id_map.keys()):
                    raise APIError(
                        "DATASET_DRIFTED",
                        f"数据集 {did} 成员集合在切流前发生变化，禁止部分更新数据集",
                        409,
                    )
                for ds_item in ds_items:
                    if item_id_map and ds_item.id not in item_id_map:
                        raise APIError(
                            "DEPENDENCY_BLOCKED",
                            f"数据集 {did} 成员 {ds_item.id} 缺失目标映射，禁止部分更新数据集",
                            409,
                        )
                    if exp_member_vers is not None and ds_item.id in exp_member_vers:
                        if int(ds_item.version or 0) != int(exp_member_vers[ds_item.id]):
                            raise APIError(
                                "DATASET_DRIFTED",
                                f"数据集 {did} 成员 {ds_item.id} 标注或版本已变化，事务已回滚",
                                409,
                            )
                    ipatch: dict[str, Any] = {"drive_account_id": dst_acct}
                    if ds_item.id in item_id_map:
                        ipatch["drive_file_id"] = item_id_map[ds_item.id]
                    patch_row(ds_item, ipatch, now=current)
                    dataset_items_updated += 1
            _maybe_fault("after_models_and_datasets")

            # 5. Rebind ONLY confirmed delegations & default storage
            accounts_map = topo["accounts"]
            rebound_accounts: list[str] = []
            for aid in topo["rebind_account_ids"]:
                arow = accounts_map[aid]
                patch_row(arow, {"drive_account_id": dst_acct}, now=current)
                rebound_accounts.append(aid)

            default_storage_switched = False
            if switch_default_storage:
                srow = topo["storage_row"]
                if srow is None:
                    srow = GpuFileRow(
                        id=topo["storage_ident"],
                        owner_id=owner,
                        data={},
                        version=0,
                        created_at=current,
                        updated_at=current,
                    )
                    session.add(srow)
                patch_row(srow, {"kind": "model_library_storage", "account_id": dst_acct}, now=current)
                default_storage_switched = True
            _maybe_fault("after_rebind_before_commit")

            # 6. Write cutover_committed_at, final summary, pending cache invalidation, transition to validating
            final_mapping_digest = _sha256_json(
                {
                    "job_id": job_id,
                    "manifest_digest": manifest_digest,
                    "file_id_map": plan.get("file_id_map") or {},
                    "rebound_accounts": sorted(rebound_accounts),
                    "default_storage_switched": default_storage_switched,
                    "models_updated": models_updated,
                    "datasets_updated": datasets_updated,
                }
            )
            cutover_summary = {
                "committed_at": now_iso,
                "manifest_digest": manifest_digest,
                "final_mapping_digest": final_mapping_digest,
                "source_account_id": src_acct,
                "target_account_id": dst_acct,
                "subdir": subdir,
                "ref_summary": ref_summary,
                "plugin_settings_migrated": plugin_settings_migrated,
                "models_updated": models_updated,
                "datasets_updated": datasets_updated,
                "dataset_items_updated": dataset_items_updated,
                "rebound_accounts": sorted(rebound_accounts),
                "default_storage_switched": default_storage_switched,
                "cache_invalidation_pending": True,
                "cache_invalidation_accounts": [src_acct, dst_acct],
            }
            job.cutover_committed_at = current
            job.cutover_summary_json = cutover_summary
            job.state = "validating"
            job.version = int(job.version or 0) + 1
            job.updated_at = current

            guard.guard_phase = "validating"
            guard.publish_scope_json = {**(guard.publish_scope_json or {}), "committed": True}
            guard.version = int(guard.version or 0) + 1
            guard.updated_at = current

            session.flush()
            _maybe_fault("before_commit")

    # Post-commit: replayable cache invalidation (crash here leaves cutover_committed_at durable in DB!)
    _maybe_fault("after_commit_before_cache_invalidation")
    replay_post_cutover_cache_invalidation(store, owner, job_id)
    return cutover_summary


def replay_post_cutover_cache_invalidation(
    store_or_repo,
    owner_id: str,
    job_id: str,
) -> bool:
    """Idempotently invalidate caches recorded in ``job.cutover_summary_json`` after DB commit (§4.5)."""
    store = _store_of(store_or_repo)
    with store.db_lock(), store.Session() as session:
        job = session.scalar(
            select(DriveAccountMigrationJobRow).where(
                DriveAccountMigrationJobRow.id == job_id,
                DriveAccountMigrationJobRow.owner_id == owner_id,
            )
        )
        if job is None or job.cutover_committed_at is None:
            return False
        summary = dict(job.cutover_summary_json or {})
        accounts_to_clear = list(summary.get("cache_invalidation_accounts") or [job.source_account_id, job.target_account_id])
        subdir = str(job.subdir or native_drive_subdir())

    from . import google, native_config, native_outputs, native_workspace_cache
    from .repository import Repository

    repo_for_cache = Repository(store) if hasattr(store, "Session") else None
    for acct in accounts_to_clear:
        invalidate_drive_caches(owner_id, store=store, account_id=acct)
        native_outputs.invalidate_native_outputs_cache(owner_id, store=store, account_id=acct, subdir=subdir)
        drive_usage.invalidate_drive_usage_cache(owner_id, acct, store=store)
        google.invalidate_token_cache(store, owner_id, acct)
        try:
            native_workspace_cache.invalidate_workspace_cache(owner_id, repo=repo_for_cache, drive_account_id=acct)
        except Exception:
            pass
    try:
        from . import drive_storage_governance

        drive_storage_governance.invalidate_model_reference_cache(owner_id)
    except Exception:
        pass
    try:
        native_config.invalidate_cache(store, owner_id)
    except Exception:
        pass

    with store.db_lock(), store.Session.begin() as session:
        store.begin_immediate(session)
        job = session.scalar(
            select(DriveAccountMigrationJobRow).where(
                DriveAccountMigrationJobRow.id == job_id,
                DriveAccountMigrationJobRow.owner_id == owner_id,
            ).with_for_update()
        )
        if job is not None and isinstance(job.cutover_summary_json, dict):
            job.cutover_summary_json = {
                **job.cutover_summary_json,
                "cache_invalidation_pending": False,
                "cache_invalidated_at": utc_isoformat(utcnow()),
            }
            job.updated_at = utcnow()
    return True


def reconcile_cutover_status_on_restart(
    store_or_repo,
    owner_id: str,
    job_id: str,
) -> dict[str, Any]:
    """Read primary DB ``cutover_committed_at`` as sole source of truth after crash/restart (§4.1, T06).

    - Committed (``cutover_committed_at is not None``): NEVER roll back; replay cache invalidation if pending
      and remain in post-commit validation/repair path.
    - Uncommitted (``cutover_committed_at is None``): maintain B publish protection guard and mark/report
      uncommitted recovery path while A remains completely valid.
    """
    store = _store_of(store_or_repo)
    with store.db_lock(), store.Session() as session:
        job = session.scalar(
            select(DriveAccountMigrationJobRow).where(
                DriveAccountMigrationJobRow.id == job_id,
                DriveAccountMigrationJobRow.owner_id == owner_id,
            )
        )
        if job is None:
            raise APIError("NOT_FOUND", "迁移作业不存在", 404)
        guard = session.get(DriveAccountMigrationGuardRow, owner_id)
        committed = job.cutover_committed_at is not None
        summary = dict(job.cutover_summary_json or {})
        cache_pending = bool(summary.get("cache_invalidation_pending"))
        state = job.state
        guard_phase = guard.guard_phase if guard is not None else None

    if committed:
        if cache_pending:
            replay_post_cutover_cache_invalidation(store, owner_id, job_id)
        return {
            "job_id": job_id,
            "committed": True,
            "state": state,
            "guard_phase": guard_phase,
            "cache_invalidation_replayed": cache_pending,
            "recommended_action": "continue_validation",
            "can_rollback_publish": False,
        }

    return {
        "job_id": job_id,
        "committed": False,
        "state": state,
        "guard_phase": guard_phase,
        "cache_invalidation_replayed": False,
        "recommended_action": "reconcile_or_withdraw_publish" if state in {"publishing", "cutting_over"} else "resume_or_cancel",
        "can_rollback_publish": True,
    }


# ---------------------------------------------------------------------------
# Job-Scoped Physical Cleanup Scope Validator (§6.4, T02)
# ---------------------------------------------------------------------------


def validate_migration_source_trash_candidates(
    store_or_repo,
    owner_id: str,
    *,
    job_id: str,
    requested_file_ids: list[str] | None,
) -> list[dict[str, Any]]:
    """Validate strict job-scoped source trash/delete candidate intersection (§6.4, T02).

    Rejects:
    - Empty / non-list ``requested_file_ids``
    - Unknown job, wrong owner, uncommitted cutover
    - Any file ID belonging to target B, another job, another owner, ``metadata_only``,
      ``reused``/non-eligible items, or any unrelated file in A's Drive/Trash.
    """
    owner = str(owner_id or "").strip()
    jid = str(job_id or "").strip()
    if not isinstance(requested_file_ids, list) or not requested_file_ids:
        raise APIError("VALIDATION_ERROR", "必须提供非空的源端待清理文件 ID 白名单", 422)
    cleaned_ids: list[str] = []
    for raw in requested_file_ids:
        if not isinstance(raw, str) or not raw.strip():
            raise APIError("VALIDATION_ERROR", "文件 ID 列表包含空值或非法项", 422)
        if raw.strip() not in cleaned_ids:
            cleaned_ids.append(raw.strip())

    store = _store_of(store_or_repo)
    with store.db_lock(), store.Session() as session:
        job = session.scalar(
            select(DriveAccountMigrationJobRow).where(
                DriveAccountMigrationJobRow.id == jid,
                DriveAccountMigrationJobRow.owner_id == owner,
            )
        )
        if job is None:
            raise APIError("NOT_FOUND", "指定的迁移作业不存在或不属于当前用户", 404)
        if job.cutover_committed_at is None:
            raise APIError(
                "TRASH_SCOPE_RESTRICTED",
                "迁移作业尚未完成切流提交，禁止进入源端回收或永久删除流程",
                409,
            )

        rows = session.scalars(
            select(DriveAccountMigrationItemRow).where(
                DriveAccountMigrationItemRow.job_id == jid,
                DriveAccountMigrationItemRow.owner_id == owner,
                DriveAccountMigrationItemRow.old_file_id.in_(cleaned_ids),
            )
        ).all()
        by_old_id = {r.old_file_id: r for r in rows}

        approved: list[dict[str, Any]] = []
        rejected: list[str] = []
        for fid in cleaned_ids:
            item = by_old_id.get(fid)
            if (
                item is None
                or not item.cleanup_eligible
                or item.target_origin == "metadata_only"
                or not item.new_file_id
                or item.new_file_id == fid
            ):
                rejected.append(fid)
                continue
            tev = dict(item.trash_evidence_json or {})
            tstate = str(tev.get("state") or "")
            if (
                item.checkpoint in {"uncertain_reconcile", "trash_intent", "reconciled_external_trash"}
                or tstate in {
                    "uncertain_reconcile",
                    "trash_intent",
                    "unknown_404",
                    "reconciled_external_trash",
                    "permanently_deleted",
                    "restricted",
                    "failed",
                }
                or tev.get("eligible_for_permanent_delete") is False
            ):
                rejected.append(fid)
                continue
            approved.append(
                {
                    "item_id": item.id,
                    "old_file_id": item.old_file_id,
                    "new_file_id": item.new_file_id,
                    "source_account_id": job.source_account_id,
                    "target_account_id": job.target_account_id,
                    "source_parent_id": item.source_parent_id,
                    "source_version": item.source_version,
                    "source_digest": item.source_digest,
                    "target_origin": item.target_origin,
                    "trash_evidence": tev,
                }
            )

        if rejected:
            raise APIError(
                "TRASH_SCOPE_RESTRICTED",
                f"以下文件 ID 不属于本迁移作业可安全清理的源端白名单，已全部拒绝：{', '.join(rejected[:10])}",
                409,
            )
        return approved


# ---------------------------------------------------------------------------
# Redacted Public Serializers (§7.2 — NEVER leak secrets, tokens, or paths)
# ---------------------------------------------------------------------------


def _compute_available_actions(row: DriveAccountMigrationJobRow) -> list[str]:
    caps = get_migration_capabilities()
    st = str(row.state or "")
    actions: list[str] = []
    if not caps.get("copy_enabled"):
        return actions
    if st in {"queued", "preparing", "running"}:
        actions.extend(["pause", "cancel"])
        if st == "queued" and _STAGE_ORDER.get(caps["stage"], 0) >= 4:
            actions.append("transport-preview")
    elif st == "paused":
        actions.extend(["resume", "retry-failed", "cancel"])
        if _STAGE_ORDER.get(caps["stage"], 0) >= 4:
            actions.append("transport-preview")
    elif st == "awaiting_cutover":
        actions.append("cancel")
        if row.phase_mode != "copy_only" and caps.get("cutover_enabled"):
            actions.extend(["cutover-preview", "cutover"])
    elif st in {"copy_verified", "cancelled"}:
        actions.append("cleanup-preview")
    elif st == "failed" and row.cutover_committed_at is None:
        actions.extend(["retry-failed", "cleanup-preview"])
    elif st == "validating" and caps.get("cutover_enabled"):
        actions.extend(["validate", "accept"])
    elif st == "repair_required":
        if row.cutover_committed_at is not None and caps.get("cutover_enabled"):
            actions.append("validate")
        elif row.cutover_committed_at is None:
            actions.append("cancel")
    elif st == "awaiting_cleanup":
        if caps.get("cutover_enabled"):
            actions.append("accept")
        if caps.get("source_trash_enabled"):
            actions.extend(["cleanup-preview", "cleanup", "source-cleanup-report"])
    elif st == "trashing_source":
        if caps.get("source_trash_enabled"):
            actions.extend(["cleanup-reconcile", "source-cleanup-report"])
    elif st == "completed_with_errors":
        if caps.get("source_trash_enabled"):
            actions.extend(["cleanup-reconcile", "cleanup-preview", "cleanup", "source-cleanup-report"])
    elif st == "completed":
        if caps.get("source_trash_enabled"):
            actions.append("source-cleanup-report")
    return actions


def public_migration_job(row: DriveAccountMigrationJobRow) -> dict[str, Any]:
    kp = dict(row.key_prep_json or {})
    redacted_key_prep = {
        "keys_ready": bool(kp.get("keys_ready")),
        "planned_import_key_ids": list(kp.get("planned_import_key_ids") or []),
        "imported_key_ids": list(kp.get("imported_key_ids") or []),
        "added_readonly_key_ids": list(kp.get("added_readonly_key_ids") or []),
        "target_active_key_id": kp.get("expected_target_active_key_id"),
    }
    return {
        "id": row.id,
        "owner_id": row.owner_id,
        "preview_id": row.preview_id,
        "source_account_id": row.source_account_id,
        "target_account_id": row.target_account_id,
        "subdir": row.subdir,
        "phase_mode": row.phase_mode,
        "state": row.state,
        "paused_from_state": row.paused_from_state,
        "version": int(row.version or 0),
        "lease_epoch": int(row.lease_epoch or 0),
        "available_actions": _compute_available_actions(row),
        "options": dict(row.options_json or {}),
        "topology": dict(row.topology_json or {}),
        "progress": dict(row.progress_json or {}),
        "key_prep": redacted_key_prep,
        "cutover_committed_at": utc_isoformat(row.cutover_committed_at),
        "cutover_summary": dict(row.cutover_summary_json or {}),
        "validation": dict(row.validation_json or {}),
        "finalization": dict(row.finalization_json or {}),
        "created_at": utc_isoformat(row.created_at),
        "updated_at": utc_isoformat(row.updated_at),
    }


def public_migration_item(row: DriveAccountMigrationItemRow) -> dict[str, Any]:
    meta = dict(row.meta_json or {})
    tev = dict(row.trash_evidence_json or {})
    redacted_tev = (
        {
            "state": tev.get("state"),
            "trashed_by_job": bool(tev.get("trashed_by_job")),
            "eligible_for_permanent_delete": bool(tev.get("eligible_for_permanent_delete"))
            if "eligible_for_permanent_delete" in tev
            else None,
            "trashed_at": tev.get("trashed_at"),
            "permanently_deleted_at": tev.get("permanently_deleted_at"),
            "reason": tev.get("reason"),
        }
        if tev
        else None
    )
    return {
        "id": row.id,
        "preview_id": row.preview_id,
        "job_id": row.job_id,
        "old_file_id": row.old_file_id,
        "bucket": row.bucket,
        "category": row.category,
        "group_id": row.group_id,
        "source_relpath": row.source_relpath,
        "source_size": row.source_size,
        "source_encrypted": bool(row.source_encrypted),
        "source_key_id": row.source_key_id,
        "target_path": row.target_path,
        "new_file_id": row.new_file_id,
        "target_size": row.target_size,
        "target_key_id": row.target_key_id,
        "plain_size": row.plain_size,
        "plain_sha256": row.plain_sha256,
        "target_origin": row.target_origin,
        "effective_transport": row.effective_transport,
        "checkpoint": row.checkpoint,
        "state": row.state,
        "error_code": row.error_code,
        "error_message": meta.get("error_message"),
        "cleanup_eligible": bool(row.cleanup_eligible),
        "trash_evidence": redacted_tev,
        "created_at": utc_isoformat(row.created_at),
        "updated_at": utc_isoformat(row.updated_at),
    }


def list_migration_jobs(
    store_or_repo,
    owner_id: str,
    *,
    limit: int = 20,
    offset: int = 0,
) -> dict[str, Any]:
    store = _store_of(store_or_repo)
    safe_limit = max(1, min(int(limit), 100))
    safe_offset = max(0, int(offset))
    with store.db_lock(), store.Session() as session:
        total = (
            session.scalar(
                select(func.count())
                .select_from(DriveAccountMigrationJobRow)
                .where(DriveAccountMigrationJobRow.owner_id == owner_id)
            )
            or 0
        )
        rows = session.scalars(
            select(DriveAccountMigrationJobRow)
            .where(DriveAccountMigrationJobRow.owner_id == owner_id)
            .order_by(DriveAccountMigrationJobRow.created_at.desc())
            .offset(safe_offset)
            .limit(safe_limit)
        ).all()
        return {
            "total": int(total),
            "limit": safe_limit,
            "offset": safe_offset,
            "items": [public_migration_job(r) for r in rows],
        }


def get_migration_job(store_or_repo, owner_id: str, job_id: str) -> dict[str, Any]:
    store = _store_of(store_or_repo)
    with store.db_lock(), store.Session() as session:
        row = session.scalar(
            select(DriveAccountMigrationJobRow).where(
                DriveAccountMigrationJobRow.id == job_id,
                DriveAccountMigrationJobRow.owner_id == owner_id,
            )
        )
        if row is None:
            raise APIError("NOT_FOUND", "迁移作业不存在", 404)
        return public_migration_job(row)


def list_migration_job_items(
    store_or_repo,
    owner_id: str,
    job_id: str,
    *,
    bucket: str | None = None,
    state: str | None = None,
    limit: int = 100,
    offset: int = 0,
) -> dict[str, Any]:
    store = _store_of(store_or_repo)
    safe_limit = max(1, min(int(limit), 500))
    safe_offset = max(0, int(offset))
    with store.db_lock(), store.Session() as session:
        job = session.scalar(
            select(DriveAccountMigrationJobRow.id).where(
                DriveAccountMigrationJobRow.id == job_id,
                DriveAccountMigrationJobRow.owner_id == owner_id,
            )
        )
        if job is None:
            raise APIError("NOT_FOUND", "迁移作业不存在", 404)
        conds = [
            DriveAccountMigrationItemRow.job_id == job_id,
            DriveAccountMigrationItemRow.owner_id == owner_id,
        ]
        if bucket:
            conds.append(DriveAccountMigrationItemRow.bucket == bucket)
        if state:
            conds.append(DriveAccountMigrationItemRow.state == state)
        total = (
            session.scalar(select(func.count()).select_from(DriveAccountMigrationItemRow).where(*conds)) or 0
        )
        rows = session.scalars(
            select(DriveAccountMigrationItemRow)
            .where(*conds)
            .order_by(DriveAccountMigrationItemRow.created_at.asc(), DriveAccountMigrationItemRow.id.asc())
            .offset(safe_offset)
            .limit(safe_limit)
        ).all()
        return {
            "job_id": job_id,
            "total": int(total),
            "limit": safe_limit,
            "offset": safe_offset,
            "items": [public_migration_item(r) for r in rows],
        }


# ---------------------------------------------------------------------------
# Phase 1A Execution, Control & Target Staged Cleanup Re-Exports
# ---------------------------------------------------------------------------

from .drive_account_migration_cleanup import (  # noqa: E402, F401
    MIGRATION_SOURCE_CLEANUP_TOGGLE_ENV,
    build_source_cleanup_report,
    execute_source_trash_cleanup,
    is_source_cleanup_feature_toggle_enabled,
    preview_source_trash_cleanup,
    reconcile_source_trash_cleanup,
)
from .drive_account_migration_controls import (  # noqa: E402, F401
    cancel_migration_job,
    pause_migration_job,
    preview_migration_transport,
    resume_migration_job,
    retry_failed_migration_items,
)
from .drive_account_migration_copy import (  # noqa: E402, F401
    prepare_job_keys,
    run_account_migration_job,
)
from .drive_account_migration_cutover import (  # noqa: E402, F401
    accept_migration_job,
    execute_migration_cutover,
    inspect_phase1b_uncovered_dependencies,
    preview_migration_cutover,
    scan_target_formal_tree_readonly,
    validate_migration_job,
    withdraw_uncommitted_published_items,
)
from .drive_account_migration_target_cleanup import (  # noqa: E402, F401
    execute_migration_cleanup,
    execute_target_staged_cleanup,
    preview_migration_cleanup,
    preview_target_staged_cleanup,
)
from .drive_account_migration_upload import (  # noqa: E402, F401
    verify_job_scope_and_verified_targets,
)
