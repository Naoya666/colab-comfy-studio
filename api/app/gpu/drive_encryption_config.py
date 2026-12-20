"""Scoped non-secret configuration, idle preconditions, and vault orchestration for Drive encryption.

Zero FastAPI dependencies so workers, VPS readers, Colab bootstrap, and HTTP routes can share
the exact same fail-closed configuration and scope checks without importing web frameworks.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from sqlalchemy import select

from ..db import (
    DriveCleanupJobRow,
    DriveEncryptionJobRow,
    DriveWorkspaceEntryRow,
    Store,
    utc_isoformat,
)
from ..errors import APIError
from . import drive_usage
from .drive_crypto import InvalidKeyError
from .drive_vault import (
    DriveVaultError,
    DriveVaultStore,
    VaultBackupMismatchError,
    VaultBackupUnconfirmedError,
    VaultCorruptError,
    VaultKeyConflictError,
    VaultKeyNotFoundError,
    VaultMissingError,
    VaultNoActiveKeyError,
    VaultScope,
    VaultScopeMismatchError,
    VaultSecurityError,
    VaultStateError,
)
from .native_drive_scope import native_drive_subdir
from .repository import Repository

INPUT_SYNC_POLICY_ENCRYPTED = "encrypted"
INPUT_SYNC_POLICY_EPHEMERAL = "ephemeral"
VALID_INPUT_SYNC_POLICIES = frozenset({INPUT_SYNC_POLICY_ENCRYPTED, INPUT_SYNC_POLICY_EPHEMERAL})

ACTIVE_ENCRYPTION_JOB_STATES = frozenset({"queued", "running", "paused"})
ACTIVE_CLEANUP_JOB_STATES = frozenset({"queued", "running", "reconciling", "needs_reconcile"})
_ACTIVE_INSTANCE_STATES = frozenset(
    {
        "creating",
        "starting",
        "warming",
        "ready",
        "busy",
        "retained_idle",
        "releasing",
        "cleanup_pending",
        "quarantined",
        "unknown",
        "transferring",
        "reconnecting",
    }
)
_TERMINAL_LEASE_STATES = frozenset({"deleted", "expired", "failed", "released"})
_TERMINAL_JOB_STATES = frozenset(
    {
        "completed",
        "succeeded",
        "failed",
        "failed_final",
        "cancelled",
        "cancelled_local",
        "blocked",
        "expired",
    }
)

_UNSET: Any = object()


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def config_setting_id(scope: VaultScope) -> str:
    """Return scoped ``settings.id`` (58 chars <= 64) for non-secret encryption config."""
    return f"drive-enc:{scope.digest[:48]}"


def _vault_store(vault: DriveVaultStore | None) -> DriveVaultStore:
    return vault if vault is not None else DriveVaultStore()


def _translate_vault_error(exc: Exception) -> APIError:
    if isinstance(exc, VaultSecurityError):
        return APIError("VAULT_SECURITY_ERROR", f"密钥环存储安全校验失败：{exc}", 500)
    if isinstance(exc, VaultScopeMismatchError):
        return APIError("VAULT_SCOPE_MISMATCH", "密钥环作用域与当前账号或目录不匹配，已阻止操作", 409)
    if isinstance(exc, VaultCorruptError):
        return APIError("VAULT_CORRUPT", "密钥环文件已损坏，已阻止自动重建，请核查持久卷或通过离线工具恢复", 409)
    if isinstance(exc, VaultMissingError):
        return APIError("VAULT_MISSING", "当前作用域的密钥环文件缺失，请先导入备份密钥恢复", 409)
    if isinstance(exc, VaultKeyNotFoundError):
        return APIError("KEY_NOT_FOUND", "当前作用域的密钥环中未找到指定密钥版本", 404)
    if isinstance(exc, VaultKeyConflictError):
        return APIError("KEY_FINGERPRINT_CONFLICT", "密钥指纹冲突：已存在同指纹但内容不同的密钥，已拒绝导入", 409)
    if isinstance(exc, VaultBackupMismatchError):
        return APIError("BACKUP_MISMATCH", "提交的备份文件与当前作用域下的目标密钥不匹配", 422)
    if isinstance(exc, VaultBackupUnconfirmedError):
        return APIError("KEY_BACKUP_UNCONFIRMED", "该密钥版本尚未完成完整备份回填确认，无法激活或开启加密", 409)
    if isinstance(exc, VaultNoActiveKeyError):
        return APIError("NO_ACTIVE_KEY", "当前作用域尚未设置已确认备份的活动密钥", 409)
    if isinstance(exc, VaultStateError):
        return APIError("INVALID_KEY_STATE", str(exc)[:240], 409)
    if isinstance(exc, InvalidKeyError):
        return APIError("INVALID_KEY_FILE", f"密钥文件格式或校验失败：{exc}", 422)
    if isinstance(exc, DriveVaultError):
        return APIError("VAULT_ERROR", str(exc)[:240], 500)
    raise exc


def resolve_encryption_scope(
    repo: Repository,
    owner_id: str,
    *,
    account_id: str | None = None,
    subdir: str | None = None,
    require_connected: bool = True,
) -> tuple[VaultScope | None, str | None]:
    """Resolve ``(owner_id, drive_account_id, native_drive_subdir)`` fail-closed."""
    try:
        resolved_subdir = native_drive_subdir(subdir)
    except ValueError as exc:
        raise APIError("INVALID_DRIVE_SUBDIR", str(exc)[:240], 422) from exc

    explicit_account = str(account_id).strip() if account_id is not None and str(account_id).strip() else None
    if explicit_account is not None:
        resolved_id, alias, _meta = drive_usage.resolve_explicit_drive_account(repo, owner_id, explicit_account)
        normalized_id = resolved_id if resolved_id else "default"
        return VaultScope(owner_id, normalized_id, resolved_subdir), alias or normalized_id

    resolved_id, alias = drive_usage.resolve_owner_drive_account(repo, owner_id)
    if resolved_id is None and alias is None:
        if require_connected:
            raise APIError("DRIVE_ACCOUNT_NOT_CONNECTED", "尚未连接可用的 Google Drive 账号", 409)
        return None, None
    normalized_id = resolved_id if resolved_id else "default"
    return VaultScope(owner_id, normalized_id, resolved_subdir), alias or normalized_id


def load_encryption_config(store: Store, scope: VaultScope) -> dict[str, Any]:
    """Load and strictly validate scoped non-secret encryption config from ``settings``."""
    row = store.get("settings", config_setting_id(scope), scope.owner_id)
    if row is None:
        return {
            "enabled": False,
            "input_sync_policy": INPUT_SYNC_POLICY_ENCRYPTED,
            "policy_version": 0,
            "active_key_id": None,
            "vault_initialized": False,
            "ever_enabled": False,
            "updated_at": None,
        }

    stored_digest = row.get("scope_digest")
    if stored_digest != scope.digest:
        raise APIError("DRIVE_ENCRYPTION_CONFIG_CORRUPT", "客户端加密配置作用域校验失败", 500)

    enabled = row.get("enabled")
    if not isinstance(enabled, bool):
        raise APIError("DRIVE_ENCRYPTION_CONFIG_CORRUPT", "客户端加密配置 enabled 字段无效", 500)

    policy = row.get("input_sync_policy")
    if not isinstance(policy, str) or policy not in VALID_INPUT_SYNC_POLICIES:
        raise APIError("DRIVE_ENCRYPTION_CONFIG_CORRUPT", "客户端加密配置 input_sync_policy 字段无效", 500)

    policy_version = row.get("policy_version")
    if not isinstance(policy_version, int) or isinstance(policy_version, bool) or policy_version < 0:
        raise APIError("DRIVE_ENCRYPTION_CONFIG_CORRUPT", "客户端加密配置 policy_version 字段无效", 500)

    active_key_id = row.get("active_key_id")
    if active_key_id is not None and not isinstance(active_key_id, str):
        raise APIError("DRIVE_ENCRYPTION_CONFIG_CORRUPT", "客户端加密配置 active_key_id 字段无效", 500)

    return {
        "enabled": enabled,
        "input_sync_policy": policy,
        "policy_version": policy_version,
        "active_key_id": active_key_id,
        "vault_initialized": bool(row.get("vault_initialized")),
        "ever_enabled": bool(row.get("ever_enabled") or enabled),
        "updated_at": row.get("updated_at"),
    }


def _save_encryption_config(store: Store, scope: VaultScope, config_data: dict[str, Any]) -> dict[str, Any]:
    record_id = config_setting_id(scope)
    now_iso = _utcnow_iso()
    payload = {
        "kind": "drive_encryption_config",
        "scope": scope.to_dict(),
        "scope_digest": scope.digest,
        "enabled": bool(config_data["enabled"]),
        "input_sync_policy": str(config_data["input_sync_policy"]),
        "policy_version": int(config_data["policy_version"]),
        "active_key_id": config_data.get("active_key_id"),
        "vault_initialized": bool(config_data.get("vault_initialized")),
        "ever_enabled": bool(config_data.get("ever_enabled") or config_data["enabled"]),
        "updated_at": now_iso,
    }
    if store.get("settings", record_id, scope.owner_id) is None:
        store.create("settings", scope.owner_id, payload, record_id=record_id)
    else:
        store.update("settings", record_id, payload, scope.owner_id)
    return load_encryption_config(store, scope)


def _row_matches_scope_account(row: dict[str, Any], scope: VaultScope) -> bool:
    """Return True if a runtime/job/lease row belongs to ``scope`` or has no pinned account (fail-closed)."""
    pinned = (
        row.get("native_drive_account_id")
        or row.get("drive_account_id")
        or row.get("account_id")
    )
    if pinned is None or not str(pinned).strip():
        return True
    return str(pinned).strip() == scope.drive_account_id


def check_scope_idle(
    repo: Repository,
    scope: VaultScope,
    *,
    ignore_account_migration_job_id: str | None = None,
) -> tuple[bool, str | None, str | None]:
    """Verify no active session, lease, job, migration, or cleanup blocks config changes.

    Returns ``(is_idle, error_code, human_reason)``.
    """
    owner_id = scope.owner_id
    for inst in repo.list("instances", owner_id):
        if inst.get("runtime_deleted"):
            continue
        if (
            ignore_account_migration_job_id
            and inst.get("migration_relay") is True
            and str(inst.get("migration_job_id") or "") == str(ignore_account_migration_job_id)
        ):
            continue
        state = str(inst.get("state") or "").lower()
        if state in _ACTIVE_INSTANCE_STATES and _row_matches_scope_account(inst, scope):
            return False, "ACTIVE_SESSION_CONFLICT", "当前存在运行中或未释放的 ComfyUI 实例，请先排空并关闭会话"

    for lease in repo.list("leases", owner_id):
        if (
            ignore_account_migration_job_id
            and lease.get("migration_relay") is True
            and str(lease.get("migration_job_id") or "") == str(ignore_account_migration_job_id)
        ):
            continue
        state = str(lease.get("state") or "").lower()
        if state and state not in _TERMINAL_LEASE_STATES and _row_matches_scope_account(lease, scope):
            return False, "ACTIVE_SESSION_CONFLICT", "当前存在活跃或未清理的计算租约，请先关闭会话后再修改加密配置"

    for job in repo.list("jobs", owner_id):
        state = str(job.get("state") or "").lower()
        if state not in _TERMINAL_JOB_STATES and _row_matches_scope_account(job, scope):
            return False, "ACTIVE_SESSION_CONFLICT", "当前存在排队或运行中的任务，请等待任务结束或取消后再修改加密配置"

    store = repo.store
    with store.db_lock(), store.Session() as session:
        active_mig = session.scalar(
            select(DriveEncryptionJobRow)
            .where(
                DriveEncryptionJobRow.owner_id == owner_id,
                DriveEncryptionJobRow.account_id == scope.drive_account_id,
                DriveEncryptionJobRow.subdir == scope.native_drive_subdir,
                DriveEncryptionJobRow.state.in_(tuple(ACTIVE_ENCRYPTION_JOB_STATES)),
            )
            .limit(1)
        )
        if active_mig is not None:
            return (
                False,
                "ACTIVE_MIGRATION_CONFLICT",
                f"当前存在进行中或暂停中的加密迁移任务（{active_mig.id}），请先完成或取消后再修改配置",
            )

        active_cleanup = session.scalar(
            select(DriveCleanupJobRow)
            .where(
                DriveCleanupJobRow.owner_id == owner_id,
                DriveCleanupJobRow.state.in_(tuple(ACTIVE_CLEANUP_JOB_STATES)),
            )
            .limit(1)
        )
        if active_cleanup is not None and (
            not active_cleanup.account_id or active_cleanup.account_id == scope.drive_account_id
        ):
            return (
                False,
                "ACTIVE_CLEANUP_CONFLICT",
                "当前存在进行中的 Drive 存储清理任务，请待完成后再修改加密配置",
            )

    from .drive_account_migration import get_active_migration_guard

    acct_mig_guard = get_active_migration_guard(store, owner_id)
    if acct_mig_guard is not None and (
        not ignore_account_migration_job_id
        or str(acct_mig_guard.get("job_id") or "") != str(ignore_account_migration_job_id)
    ):
        return (
            False,
            "ACCOUNT_MIGRATION_IN_PROGRESS",
            f"当前存在未结束的跨账号 Drive 迁移作业（{acct_mig_guard['job_id']}，阶段：{acct_mig_guard['guard_phase']}），请先完成或取消后再修改加密配置",
        )

    return True, None, None


def _active_migration_summary(store: Store, scope: VaultScope) -> dict[str, Any] | None:
    with store.db_lock(), store.Session() as session:
        row = session.scalar(
            select(DriveEncryptionJobRow)
            .where(
                DriveEncryptionJobRow.owner_id == scope.owner_id,
                DriveEncryptionJobRow.account_id == scope.drive_account_id,
                DriveEncryptionJobRow.subdir == scope.native_drive_subdir,
                DriveEncryptionJobRow.state.in_(tuple(ACTIVE_ENCRYPTION_JOB_STATES)),
            )
            .order_by(DriveEncryptionJobRow.created_at.desc())
            .limit(1)
        )
        if row is None:
            return None
        return {
            "id": row.id,
            "direction": row.direction,
            "state": row.state,
            "policy_version": row.policy_version,
            "target_key_id": row.target_key_id,
            "progress": row.progress_json or {},
            "created_at": utc_isoformat(row.created_at),
            "updated_at": utc_isoformat(row.updated_at),
        }


def _missing_key_ids_for_scope(store: Store, scope: VaultScope) -> list[str]:
    with store.db_lock(), store.Session() as session:
        rows = session.scalars(
            select(DriveWorkspaceEntryRow.key_id)
            .where(
                DriveWorkspaceEntryRow.owner_id == scope.owner_id,
                DriveWorkspaceEntryRow.account_id == scope.drive_account_id,
                DriveWorkspaceEntryRow.subdir == scope.native_drive_subdir,
                DriveWorkspaceEntryRow.state == "missing_key",
                DriveWorkspaceEntryRow.key_id.is_not(None),
            )
            .distinct()
        ).all()
        return sorted({str(kid) for kid in rows if isinstance(kid, str) and kid})


def get_encryption_status(
    repo: Repository,
    owner_id: str,
    *,
    account_id: str | None = None,
    subdir: str | None = None,
    vault: DriveVaultStore | None = None,
) -> dict[str, Any]:
    """Return full non-secret status for a Drive encryption scope."""
    scope, alias = resolve_encryption_scope(
        repo,
        owner_id,
        account_id=account_id,
        subdir=subdir,
        require_connected=False,
    )
    if scope is None:
        return {
            "connected": False,
            "scope": None,
            "enabled": False,
            "input_sync_policy": INPUT_SYNC_POLICY_ENCRYPTED,
            "policy_version": 0,
            "ever_enabled": False,
            "vault_present": False,
            "vault_error": None,
            "vault_error_message": None,
            "active_key_id": None,
            "keys": [],
            "missing_key_ids": [],
            "active_migration_job": None,
            "idle": True,
            "blocking_reason": None,
            "updated_at": None,
        }

    cfg = load_encryption_config(repo.store, scope)
    vstore = _vault_store(vault)

    vault_present = False
    vault_error: str | None = None
    vault_error_message: str | None = None
    vault_active_key_id: str | None = None
    keys_payload: list[dict[str, Any]] = []

    try:
        vst = vstore.get_status(scope)
        vault_present = vst.vault_present
        vault_active_key_id = vst.active_key_id
        keys_payload = [k.to_dict() for k in vst.keys]
        if not vault_present and (cfg["enabled"] or cfg["vault_initialized"] or cfg["active_key_id"]):
            vault_error = "vault_missing"
            vault_error_message = "密钥环文件缺失，已阻止自动重建；请通过 .key 备份导入恢复"
    except VaultScopeMismatchError:
        vault_error = "vault_scope_mismatch"
        vault_error_message = "密钥环作用域与当前账号或目录不匹配"
    except VaultCorruptError:
        vault_error = "vault_corrupt"
        vault_error_message = "密钥环文件已损坏，已阻止自动重建"
    except VaultSecurityError:
        vault_error = "vault_security_error"
        vault_error_message = "密钥环路径或文件权限不符合安全要求（需 0700/0600 且禁止符号链接）"

    is_idle, _idle_code, idle_reason = check_scope_idle(repo, scope)
    missing_kids = _missing_key_ids_for_scope(repo.store, scope)
    active_mig = _active_migration_summary(repo.store, scope)

    # Vault is the sole authoritative source for active_key_id when present and healthy.
    effective_active_key_id = vault_active_key_id if vault_present and vault_error is None else None

    return {
        "connected": True,
        "scope": {
            "owner_id": scope.owner_id,
            "drive_account_id": scope.drive_account_id,
            "drive_account_alias": alias,
            "native_drive_subdir": scope.native_drive_subdir,
            "scope_digest": scope.digest,
        },
        "enabled": cfg["enabled"],
        "input_sync_policy": cfg["input_sync_policy"],
        "policy_version": cfg["policy_version"],
        "ever_enabled": cfg["ever_enabled"],
        "vault_present": vault_present,
        "vault_error": vault_error,
        "vault_error_message": vault_error_message,
        "active_key_id": effective_active_key_id,
        "keys": keys_payload,
        "missing_key_ids": missing_kids,
        "active_migration_job": active_mig,
        "idle": is_idle,
        "blocking_reason": idle_reason,
        "updated_at": cfg["updated_at"],
    }


def generate_encryption_key(
    repo: Repository,
    owner_id: str,
    *,
    account_id: str | None = None,
    subdir: str | None = None,
    replace_pending: bool = False,
    vault: DriveVaultStore | None = None,
) -> dict[str, Any]:
    """Generate a new ``pending`` key version and return its one-time ``CGS-VAULT-KEY-1`` backup."""
    scope, _ = resolve_encryption_scope(repo, owner_id, account_id=account_id, subdir=subdir, require_connected=True)
    assert scope is not None
    cfg = load_encryption_config(repo.store, scope)
    # Fail-closed: if settings already expect a vault, never silently recreate a missing vault file.
    allow_create = not (cfg["enabled"] or cfg["vault_initialized"] or cfg["active_key_id"])
    vstore = _vault_store(vault)

    try:
        gen = vstore.generate_key(scope, replace_pending=replace_pending, allow_create=allow_create)
    except (DriveVaultError, InvalidKeyError) as exc:
        raise _translate_vault_error(exc) from exc

    if not cfg["vault_initialized"]:
        _save_encryption_config(repo.store, scope, {**cfg, "vault_initialized": True})

    kid = gen.key_info.key_id
    return {
        "scope_digest": scope.digest,
        "key": gen.key_info.to_dict(),
        "backup_filename": f"cgs-drive-key-{kid[:12]}.key",
        "backup_content": gen.backup_json,
        "policy_version": cfg["policy_version"],
    }


def discard_pending_encryption_key(
    repo: Repository,
    owner_id: str,
    *,
    account_id: str | None = None,
    subdir: str | None = None,
    key_id: str | None = None,
    vault: DriveVaultStore | None = None,
) -> dict[str, Any]:
    """Discard unactivated pending key version(s) for ``scope``."""
    scope, _ = resolve_encryption_scope(repo, owner_id, account_id=account_id, subdir=subdir, require_connected=True)
    assert scope is not None
    vstore = _vault_store(vault)
    try:
        discarded = vstore.discard_pending_key(scope, key_id=key_id)
    except (DriveVaultError, InvalidKeyError) as exc:
        raise _translate_vault_error(exc) from exc
    return {
        "scope_digest": scope.digest,
        "discarded_key_ids": discarded,
    }


def import_encryption_key(
    repo: Repository,
    owner_id: str,
    *,
    backup_content: str,
    account_id: str | None = None,
    subdir: str | None = None,
    vault: DriveVaultStore | None = None,
) -> dict[str, Any]:
    """Strictly validate and import a ``CGS-VAULT-KEY-1`` key file as ``decrypt_only``."""
    if not isinstance(backup_content, str) or not backup_content.strip():
        raise APIError("INVALID_KEY_FILE", "backup_content 不能为空", 422)
    scope, _ = resolve_encryption_scope(repo, owner_id, account_id=account_id, subdir=subdir, require_connected=True)
    assert scope is not None
    cfg = load_encryption_config(repo.store, scope)
    vstore = _vault_store(vault)

    try:
        # allow_create=True supports §4.3 disaster recovery on a fresh VPS, while corrupt files still fail closed.
        imported = vstore.import_key(scope, backup_content, allow_create=True)
        vst = vstore.get_status(scope)
    except (DriveVaultError, InvalidKeyError) as exc:
        raise _translate_vault_error(exc) from exc

    if not cfg["vault_initialized"]:
        _save_encryption_config(repo.store, scope, {**cfg, "vault_initialized": True})

    return {
        "scope_digest": scope.digest,
        "key": imported.key_info.to_dict(),
        "already_existed": imported.already_existed,
        "active_key_id": vst.active_key_id,
    }


def confirm_encryption_key_backup(
    repo: Repository,
    owner_id: str,
    *,
    key_id: str,
    backup_content: str,
    account_id: str | None = None,
    subdir: str | None = None,
    vault: DriveVaultStore | None = None,
) -> dict[str, Any]:
    """Verify complete ``CGS-VAULT-KEY-1`` backup file against ``key_id`` in this exact scope."""
    if not isinstance(key_id, str) or not key_id.strip():
        raise APIError("VALIDATION_ERROR", "key_id 不能为空", 422)
    if not isinstance(backup_content, str) or not backup_content.strip():
        raise APIError("INVALID_KEY_FILE", "backup_content 不能为空", 422)
    scope, _ = resolve_encryption_scope(repo, owner_id, account_id=account_id, subdir=subdir, require_connected=True)
    assert scope is not None
    vstore = _vault_store(vault)

    try:
        info = vstore.confirm_backup(scope, key_id.strip(), backup_content)
    except (DriveVaultError, InvalidKeyError) as exc:
        raise _translate_vault_error(exc) from exc

    return {
        "scope_digest": scope.digest,
        "key": info.to_dict(),
    }


def update_encryption_config(
    repo: Repository,
    owner_id: str,
    *,
    expected_policy_version: int,
    confirmed: bool,
    enabled: bool | Any = _UNSET,
    input_sync_policy: str | Any = _UNSET,
    active_key_id: str | Any = _UNSET,
    account_id: str | None = None,
    subdir: str | None = None,
    vault: DriveVaultStore | None = None,
) -> dict[str, Any]:
    """Atomically update Drive encryption config with optimistic locking, idle checks, and backup gate."""
    if not isinstance(expected_policy_version, int) or isinstance(expected_policy_version, bool) or expected_policy_version < 0:
        raise APIError("VALIDATION_ERROR", "expected_policy_version 必须为非负整数", 422)
    if confirmed is not True:
        raise APIError("CONFIRMATION_REQUIRED", "修改客户端加密配置需要显式确认（confirmed=true）", 422)
    if enabled is _UNSET and input_sync_policy is _UNSET and active_key_id is _UNSET:
        raise APIError("VALIDATION_ERROR", "请至少指定 enabled、input_sync_policy 或 active_key_id 之一", 422)

    if enabled is not _UNSET and not isinstance(enabled, bool):
        raise APIError("VALIDATION_ERROR", "enabled 必须为布尔值", 422)
    if input_sync_policy is not _UNSET:
        if not isinstance(input_sync_policy, str) or input_sync_policy not in VALID_INPUT_SYNC_POLICIES:
            raise APIError(
                "VALIDATION_ERROR",
                f"input_sync_policy 必须为 {sorted(VALID_INPUT_SYNC_POLICIES)} 之一",
                422,
            )
    if active_key_id is not _UNSET:
        if not isinstance(active_key_id, str) or not active_key_id.strip():
            raise APIError("VALIDATION_ERROR", "active_key_id 必须为有效的密钥指纹", 422)
        active_key_id = active_key_id.strip()

    scope, _ = resolve_encryption_scope(repo, owner_id, account_id=account_id, subdir=subdir, require_connected=True)
    assert scope is not None
    vstore = _vault_store(vault)

    with repo.store.admission_lock(timeout=2.0) as acquired:
        if not acquired:
            raise APIError("CONFLICT", "系统正在处理其他并发准入或配置变更，请稍后重试", 409)

        cfg = load_encryption_config(repo.store, scope)
        if cfg["policy_version"] != expected_policy_version:
            raise APIError(
                "POLICY_VERSION_CONFLICT",
                "加密配置版本已过期，请刷新最新状态后重试",
                409,
                detail={
                    "expected_policy_version": expected_policy_version,
                    "current_policy_version": cfg["policy_version"],
                },
            )

        is_idle, idle_code, idle_reason = check_scope_idle(repo, scope)
        if not is_idle:
            raise APIError(idle_code or "ACTIVE_SESSION_CONFLICT", idle_reason or "当前存在活跃任务，无法切换配置", 409)

        try:
            vst = vstore.get_status(scope)
        except (DriveVaultError, InvalidKeyError) as exc:
            raise _translate_vault_error(exc) from exc

        next_enabled = cfg["enabled"] if enabled is _UNSET else bool(enabled)
        next_policy = cfg["input_sync_policy"] if input_sync_policy is _UNSET else str(input_sync_policy)
        requested_active_kid = active_key_id if active_key_id is not _UNSET else None

        # If activating/rotating a key OR enabling encryption, enforce vault presence + backup confirmation.
        effective_active_kid = vst.active_key_id
        if requested_active_kid is not None:
            try:
                activated = vstore.activate_key(scope, requested_active_kid)
            except (DriveVaultError, InvalidKeyError) as exc:
                raise _translate_vault_error(exc) from exc
            effective_active_kid = activated.key_id
        elif next_enabled:
            if not vst.vault_present:
                raise APIError("VAULT_MISSING", "请先生成并备份主密钥，再开启客户端加密", 409)
            if effective_active_kid is None:
                raise APIError("KEY_BACKUP_UNCONFIRMED", "请先完成主密钥备份回填确认并激活密钥，再开启客户端加密", 409)
            # Re-verify active key is confirmed in vault.
            active_info = next((k for k in vst.keys if k.key_id == effective_active_kid), None)
            if active_info is None or not active_info.backup_confirmed:
                raise APIError("KEY_BACKUP_UNCONFIRMED", "活动密钥尚未完成备份确认，无法开启客户端加密", 409)

        _save_encryption_config(
            repo.store,
            scope,
            {
                "enabled": next_enabled,
                "input_sync_policy": next_policy,
                "policy_version": cfg["policy_version"] + 1,
                "active_key_id": effective_active_kid,
                "vault_initialized": cfg["vault_initialized"] or vst.vault_present or requested_active_kid is not None,
                "ever_enabled": cfg["ever_enabled"] or next_enabled,
            },
        )

    return get_encryption_status(
        repo,
        owner_id,
        account_id=account_id,
        subdir=subdir,
        vault=vstore,
    )
