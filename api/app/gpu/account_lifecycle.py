"""Owner-scoped binding inventory and atomic account replacement."""
from __future__ import annotations

import hashlib
import time

from sqlalchemy import func, select

from app.db import DriveEncryptionJobRow, SettingRow, utc_isoformat, utcnow
from app.errors import APIError

from .account_health import (
    account_credential,
    account_error,
    colab_account_eligibility,
    is_drive_account_usable,
)
from .accounts import AccountService
from .ccu import transaction
from .credential_lifecycle import (
    account_projection,
    confirm_remote_revoke,
    invalidate_drive_caches,
    patch_row,
    reset_alerts,
)
from .model_transfer_colab import transfer_settings_id
from .repository import (
    GpuAccountRow,
    GpuCredentialRow,
    GpuFileRow,
    GpuInstanceRow,
    GpuLeaseRow,
    GpuOperationRow,
    ModelLibraryRow,
)
from .train_repository import (
    ACTIVE_FIZGIG_SESSION_STATES,
    ACTIVE_TRAIN_RUN_STATES,
    FizgigSessionRow,
    TrainDatasetRow,
    TrainRunRow,
    is_uncleaned_train_run_row,
)

_COMPUTE_BINDINGS = {"native_api", "model_transfer"}
_COPY_FIELDS = {"drive_account_id", "allow_allocation", "workflows"}
_ACTIVE_ENCRYPTION_JOB_STATES = ("queued", "running", "paused")


def _encryption_account_matches(owner: str, account_id: str, candidate: str | None) -> bool:
    cand = str(candidate or "").strip()
    if not cand:
        return False
    if cand == account_id:
        return True
    return cand == "default" and account_id == AccountService.default_account_id(owner)


def _find_active_drive_encryption_protections(
    session,
    owner: str,
    account_id: str,
) -> tuple[list[str], list[dict[str, str]]]:
    """Return ``(enabled_subdirs, active_migration_jobs)`` protecting ``account_id``."""
    enabled_subdirs: list[str] = []
    seen_subdirs: set[str] = set()
    for srow in session.scalars(select(SettingRow).where(SettingRow.owner_id == owner)).all():
        sdata = srow.data if isinstance(srow.data, dict) else None
        if not sdata or sdata.get("kind") != "drive_encryption_config":
            continue
        if sdata.get("enabled") is not True:
            continue
        scope_obj = sdata.get("scope") if isinstance(sdata.get("scope"), dict) else {}
        if not _encryption_account_matches(owner, account_id, scope_obj.get("drive_account_id")):
            continue
        subdir = str(scope_obj.get("native_drive_subdir") or "native-comfy")
        if subdir not in seen_subdirs:
            seen_subdirs.add(subdir)
            enabled_subdirs.append(subdir)

    active_jobs: list[dict[str, str]] = []
    for jrow in session.scalars(
        select(DriveEncryptionJobRow).where(
            DriveEncryptionJobRow.owner_id == owner,
            DriveEncryptionJobRow.state.in_(_ACTIVE_ENCRYPTION_JOB_STATES),
        )
    ).all():
        if _encryption_account_matches(owner, account_id, jrow.account_id):
            active_jobs.append(
                {
                    "id": str(jrow.id),
                    "direction": str(jrow.direction),
                    "state": str(jrow.state),
                    "subdir": str(jrow.subdir),
                }
            )
    return enabled_subdirs, active_jobs


def _owned(session, model, owner, ident):
    row = session.get(model, ident)
    return row if row and row.owner_id == owner else None


def _accounts(session, owner):
    return {row.id: row for row in session.scalars(select(GpuAccountRow).where(GpuAccountRow.owner_id == owner))}


def _scope_match(owner, account_id, row):
    return (row.account_id or (row.data or {}).get("account_id") or AccountService.default_account_id(owner)) == account_id


def _inventory(session, owner, account_id, accounts):
    bindings = []
    targets = {}
    specs = (
        ("native_api", "原生 ComfyUI API 默认算力账号", "settings", SettingRow, f"native-api:{owner}"),
        ("model_transfer", "模型库云端下载专用账号", "gpu_files", GpuFileRow, transfer_settings_id(owner)),
    )
    for kind, label, storage, model, ident in specs:
        row = _owned(session, model, owner, ident)
        data = row.data or {} if row else {}
        policy = data.get("policy") if isinstance(data.get("policy"), dict) else {}
        if account_id in (data.get("account_id"), policy.get("account_id")):
            targets[kind] = row
            bindings.append({"kind": kind, "label": label, "storage": storage, "record_id": ident,
                             "supports_auto_pool": True, "purpose": "colab", "blocking": False})
    ident = hashlib.sha256(f"model-storage:{owner}".encode()).hexdigest()
    storage = _owned(session, GpuFileRow, owner, ident)
    storage_id = (storage.data or {}).get("account_id") if storage else None
    storage_id = storage_id or AccountService.default_account_id(owner)
    resolved = (accounts[storage_id].data or {}).get("drive_account_id") if storage_id in accounts else None
    active_datasets = session.scalars(
        select(TrainDatasetRow).where(
            TrainDatasetRow.owner_id == owner,
            TrainDatasetRow.state != "deleted",
        )
    ).all()
    uncleaned_runs = [
        row
        for row in session.scalars(
            select(TrainRunRow).where(
                TrainRunRow.owner_id == owner,
                TrainRunRow.state != "deleted",
            )
        ).all()
        if is_uncleaned_train_run_row(row)
    ]
    active_fizgig_sessions = session.scalars(
        select(FizgigSessionRow).where(
            FizgigSessionRow.owner_id == owner,
            FizgigSessionRow.state.in_(tuple(ACTIVE_FIZGIG_SESSION_STATES)),
        )
    ).all()
    if account_id in {storage_id, resolved}:
        count = session.scalar(select(func.count()).select_from(ModelLibraryRow).where(ModelLibraryRow.owner_id == owner)) or 0
        dataset_count = sum(
            1
            for ds in active_datasets
            if (ds.data or {}).get("drive_account_id") in {None, "", storage_id, resolved, account_id}
        )
        run_count = sum(
            1
            for run in uncleaned_runs
            if (run.data or {}).get("drive_account_id") in {None, "", storage_id, resolved, account_id}
        )
        session_count = sum(
            1
            for sess in active_fizgig_sessions
            if (sess.data or {}).get("drive_account_id") in {None, "", storage_id, resolved, account_id}
        )
        reasons = []
        if count:
            reasons.append(f"已有 {count} 项模型索引")
        if dataset_count:
            reasons.append(f"已有 {dataset_count} 个炼丹数据集")
        if run_count:
            reasons.append(f"已有 {run_count} 条未清理的炼丹记录")
        if session_count:
            reasons.append(f"已有 {session_count} 个活跃的原生 Fizgig 会话")
        block_reason = f"{'且'.join(reasons)}，须先迁移或清理后再解绑" if reasons else None
        targets["model_library_storage"] = storage
        bindings.append({"kind": "model_library_storage", "label": "模型库与炼丹 Google Drive 存储账号",
                         "storage": "gpu_files", "record_id": ident, "purpose": "drive",
                         "model_count": count, "dataset_count": dataset_count,
                         "train_run_count": run_count, "fizgig_session_count": session_count,
                         "supports_auto_pool": False,
                         "blocking": (count > 0 or dataset_count > 0 or run_count > 0 or session_count > 0),
                         **({"block_reason": block_reason} if block_reason else {})})
    else:
        bound_datasets = [
            ds for ds in active_datasets
            if (ds.data or {}).get("drive_account_id") == account_id
        ]
        if bound_datasets:
            ds_count = len(bound_datasets)
            bindings.append({
                "kind": "train_datasets",
                "label": "炼丹数据集 Google Drive 存储绑定",
                "storage": "train_datasets",
                "record_id": bound_datasets[0].id,
                "purpose": "drive",
                "dataset_count": ds_count,
                "supports_auto_pool": False,
                "blocking": True,
                "block_reason": f"已有 {ds_count} 个炼丹数据集存储在此 Drive 账号，须先迁移或删除数据集",
            })
        bound_runs = [
            run for run in uncleaned_runs
            if (run.data or {}).get("drive_account_id") == account_id
        ]
        if bound_runs:
            r_count = len(bound_runs)
            bindings.append({
                "kind": "train_runs",
                "label": "炼丹产物 Google Drive 存储绑定",
                "storage": "train_runs",
                "record_id": bound_runs[0].id,
                "purpose": "drive",
                "train_run_count": r_count,
                "supports_auto_pool": False,
                "blocking": True,
                "block_reason": f"已有 {r_count} 条未清理的炼丹记录存储在此 Drive 账号，须先清理产物后再解绑",
            })
        bound_sessions = [
            sess for sess in active_fizgig_sessions
            if (sess.data or {}).get("drive_account_id") == account_id
        ]
        if bound_sessions:
            s_count = len(bound_sessions)
            bindings.append({
                "kind": "fizgig_sessions",
                "label": "原生 Fizgig 会话 Google Drive 存储绑定",
                "storage": "fizgig_sessions",
                "record_id": bound_sessions[0].id,
                "purpose": "drive",
                "fizgig_session_count": s_count,
                "supports_auto_pool": False,
                "blocking": True,
                "block_reason": f"已有 {s_count} 个活跃的原生 Fizgig 会话绑定此 Drive 账号，请先关闭会话",
            })
    active_compute_train_runs = sum(
        1
        for run in uncleaned_runs
        if run.state in ACTIVE_TRAIN_RUN_STATES and (run.data or {}).get("account_id") == account_id
    )
    active_compute_fizgig = sum(
        1
        for sess in active_fizgig_sessions
        if (sess.data or {}).get("account_id") == account_id
    )
    if active_compute_train_runs or active_compute_fizgig:
        parts = []
        if active_compute_train_runs:
            parts.append(f"{active_compute_train_runs} 个活跃炼丹任务")
        if active_compute_fizgig:
            parts.append(f"{active_compute_fizgig} 个活跃原生 Fizgig 会话")
        bindings.append({
            "kind": "training_compute_active",
            "label": "活跃炼丹/原生 Fizgig 算力占用",
            "storage": "train_runs",
            "record_id": account_id,
            "purpose": "colab",
            "active_train_runs": active_compute_train_runs,
            "active_fizgig_sessions": active_compute_fizgig,
            "supports_auto_pool": False,
            "blocking": True,
            "block_reason": f"此算力账号仍有 {'、'.join(parts)} 正在运行或排队，请先停止后再归档",
        })
    enc_subdirs, enc_jobs = _find_active_drive_encryption_protections(session, owner, account_id)
    if enc_subdirs or enc_jobs:
        enc_reasons: list[str] = []
        if enc_subdirs:
            enc_reasons.append(f"已启用 Google Drive 客户端加密（目录：{'、'.join(enc_subdirs)}）")
        if enc_jobs:
            enc_reasons.append(f"存在 {len(enc_jobs)} 个进行中或暂停中的加密迁移任务")
        bindings.append({
            "kind": "drive_encryption",
            "label": "Google Drive 客户端加密保护",
            "storage": "settings",
            "record_id": enc_jobs[0]["id"] if enc_jobs else f"drive-encryption:{account_id}",
            "purpose": "drive",
            "encryption_enabled_subdirs": enc_subdirs,
            "active_migration_jobs": enc_jobs,
            "supports_auto_pool": False,
            "blocking": True,
            "block_reason": f"该 Drive 账号{'且'.join(enc_reasons)}，请先完成或取消迁移任务并关闭客户端加密后再归档、断开或切换账号",
        })
    dependents = [
        {"account_id": row.id, "alias": (row.data or {}).get("alias") or row.id}
        for row in accounts.values()
        if row.id != account_id and not (row.data or {}).get("archived")
        and (row.data or {}).get("drive_account_id") == account_id
    ]
    for dependent in dependents:
        bindings.append({"kind": "drive_dependents", "label": dependent["alias"], "storage": "gpu_accounts",
                         "record_id": dependent["account_id"], "purpose": "drive",
                         "supports_auto_pool": False, "blocking": True})
    instances = session.scalars(select(GpuInstanceRow).where(
        GpuInstanceRow.owner_id == owner, GpuInstanceRow.account_id == account_id,
        GpuInstanceRow.state.not_in(("deleted", "released")),
    )).all()
    active_leases = session.scalar(select(func.count()).select_from(GpuLeaseRow).where(
        GpuLeaseRow.owner_id == owner, GpuLeaseRow.account_id == account_id,
        GpuLeaseRow.state.not_in(("deleted", "released")),
    ))
    return {
        "account_id": account_id, "active_instances": len(instances), "active_leases": active_leases,
        "quarantined_auth_lost_instances": sum(
            row.state == "quarantined" and (row.data or {}).get("quarantine_reason") == "credential_revoked"
            for row in instances
        ),
        "bindings": bindings, "drive_dependents": dependents,
    }, targets


def bindings(service, account_id):
    service.require(account_id)
    repo, owner = service.repo, service.owner_id
    with repo.store.db_lock(), repo.store.Session() as session:
        return _inventory(session, owner, account_id, _accounts(session, owner))[0]


def protect_library_storage(service, account_id):
    if not hasattr(service.repo, "store"):
        return
    _check_library(bindings(service, account_id))


def protect_encryption_account_mutation(service, account_id: str) -> None:
    """Block disabling, delegating, or switching away from a Drive account with active encryption/migration."""
    if not hasattr(service.repo, "store") or not account_id:
        return
    repo, owner = service.repo, service.owner_id
    with repo.store.db_lock(), repo.store.Session() as session:
        enc_subdirs, enc_jobs = _find_active_drive_encryption_protections(session, owner, account_id)
    if enc_subdirs or enc_jobs:
        parts: list[str] = []
        if enc_subdirs:
            parts.append(f"已启用 Google Drive 客户端加密（目录：{'、'.join(enc_subdirs)}）")
        if enc_jobs:
            parts.append(f"存在 {len(enc_jobs)} 个进行中或暂停中的加密迁移任务")
        raise APIError(
            "DRIVE_ENCRYPTION_ACCOUNT_IN_USE",
            f"该 Drive 账号{'且'.join(parts)}，请先完成或取消迁移任务并关闭客户端加密后再修改或切换 Drive 账号",
            409,
        )


def _check_drive_encryption(inventory):
    for item in inventory["bindings"]:
        if item["kind"] == "drive_encryption" and item.get("blocking"):
            reason = item.get("block_reason") or "该 Drive 账号存在活动客户端加密配置或迁移任务，禁止静默归档或切换"
            raise APIError("DRIVE_ENCRYPTION_ACCOUNT_IN_USE", reason, 409)


def _check_library(inventory):
    _check_drive_encryption(inventory)
    for item in inventory["bindings"]:
        if item["kind"] in {"model_library_storage", "train_datasets", "train_runs", "fizgig_sessions"} and item.get("blocking"):
            reason = item.get("block_reason") or "模型库已有模型索引，请先迁移文件与索引"
            raise APIError("MODEL_LIBRARY_STORAGE_IN_USE", reason, 409)


def _check_archive(inventory, *, clear_bindings=False):
    if inventory["active_instances"] or inventory["active_leases"] or any(
        item["kind"] == "training_compute_active" and item.get("blocking")
        for item in inventory["bindings"]
    ):
        raise APIError("ACCOUNT_HAS_ACTIVE_RESOURCES", "账号仍有活动资源，请先确认释放或核销凭证隔离实例", 409)
    _check_library(inventory)
    if inventory["drive_dependents"]:
        raise APIError("ACCOUNT_DRIVE_IN_USE", "其他账号正在使用此 Google Drive，请先迁移共享存储绑定", 409)
    if not clear_bindings and any(item["kind"] in _COMPUTE_BINDINGS for item in inventory["bindings"]):
        raise APIError("ACCOUNT_HAS_BINDINGS", "请先迁移默认算力绑定，或确认切回自动账号池", 409,
                       detail={"bindings": inventory["bindings"]})


def _set_binding(session, owner, item, row, source, target):
    kind = item["kind"]
    if kind == "model_library_storage":
        if row is None:
            row = GpuFileRow(id=item["record_id"], owner_id=owner, data={}, version=0)
            session.add(row)
        patch_row(row, {"kind": kind, "account_id": target})
        return
    data = row.data or {}
    patch = {}
    if data.get("account_id") == source:
        patch["account_id"] = target
    if isinstance(data.get("policy"), dict) and data["policy"].get("account_id") == source:
        patch["policy"] = {**data["policy"], "account_id": target}
    patch_row(row, patch)


def _archive_in_tx(session, owner, row, credentials, *, target=None, replacement=False):
    kept = []
    for credential in credentials:
        data = credential.data or {}
        purpose = data.get("purpose")
        if not _scope_match(owner, row.id, credential):
            continue
        if purpose == "_oauth_state":
            patch_row(credential, {"used_at": time.time(), "encrypted_code_verifier": None})
        if purpose in {"colab", "drive"} and data.get("provider", "google") == "google" and not data.get("revoked"):
            patch_row(credential, {
                "revoked": True, "encrypted_access_token": None, "encrypted_refresh_token": None,
                "encrypted_client_secret": None, "expires_at": 0, "auth_state": "not_connected",
                "disconnect_remote_confirmed": False, "disconnect_status": "archived_local_only",
            })
            kept.append((credential.id, credential.version, data))
    for purpose in ("colab", "drive"):
        reset_alerts(session, owner, row.id, purpose)
    reason = "replaced_by_new_account" if replacement else "manual"
    if not replacement and any(data.get("auth_subreason") == "token_expired_or_revoked" for _, _, data in kept):
        reason = "credential_revoked"
    patch_row(row, {
        **account_projection("colab", "not_connected"), **account_projection("drive", "not_connected"),
        "archived": True, "archived_at": utc_isoformat(utcnow()), "enabled": False, "allow_allocation": False,
        "last_error_code": None, "drive_account_id": None, "replaced_by_account_id": target,
        "archived_reason": reason,
    })
    anomaly = _owned(session, SettingRow, owner, f"cu-anomalies:{owner}")
    if anomaly:
        patch_row(anomaly, {"items": [item for item in (anomaly.data or {}).get("items", []) if item.get("account_id") != row.id]})
    return kept


def _validate_body(action, body):
    options = {
        "archive": {"clear_bindings", "revoke_remote"},
        "unarchive": set(),
        "replace": {"target_account_id", "migrate_kinds", "copy_account_settings", "archive_source", "revoke_remote"},
    }[action]
    if set(body) - options:
        raise APIError("VALIDATION_ERROR", "账号生命周期参数无效", 422)
    if any(key in body and not isinstance(body[key], bool) for key in ("clear_bindings", "revoke_remote", "archive_source")):
        raise APIError("VALIDATION_ERROR", "归档与撤销参数必须为布尔值", 422)
    if action != "replace":
        return
    target = body.get("target_account_id")
    kinds = body.get("migrate_kinds", [])
    copy = body.get("copy_account_settings", {})
    if (target is not None and (not isinstance(target, str) or not target.strip())) or (
        not isinstance(kinds, list) or any(not isinstance(kind, str) for kind in kinds)
        or set(kinds) - (_COMPUTE_BINDINGS | {"drive_dependents", "model_library_storage"})
    ) or (not isinstance(copy, dict) or set(copy) - _COPY_FIELDS or any(type(flag) is not bool for flag in copy.values())):
        raise APIError("VALIDATION_ERROR", "换号目标、绑定类型或继承设置无效", 422)
    if not target and (set(kinds) - _COMPUTE_BINDINGS or any(copy.values())):
        raise APIError("ACCOUNT_TARGET_REQUIRED", "此迁移需要选择目标账号", 409)
    if body.get("revoke_remote") and not body.get("archive_source"):
        raise APIError("VALIDATION_ERROR", "撤销远端授权需同时归档原账号", 422)


def _replace_in_tx(session, repo, owner, source, target, inventory, records, accounts, credentials, body):
    kinds = set(body.get("migrate_kinds", []))
    copy = body.get("copy_account_settings", {})
    if kinds & {"model_library_storage", "drive_dependents"}:
        _check_drive_encryption(inventory)
    if "model_library_storage" in kinds:
        _check_library(inventory)
    if target:
        row = accounts.get(target)
        if target == source.id or not row:
            raise APIError("ACCOUNT_TARGET_INVALID", "请选择同一用户下的其他账号", 409)
        data = repo._row(row)
        if data.get("archived") or data.get("enabled") is False or data.get("disabled"):
            raise account_error("ACCOUNT_ARCHIVED" if data.get("archived") else "ACCOUNT_DISABLED")
        creds = [repo._row(item) for item in credentials]
        own_drive = account_credential(data, "drive", creds)
        if kinds & _COMPUTE_BINDINGS:
            usable, code = colab_account_eligibility(data, creds, require_allow_allocation=False)
            if not usable:
                raise account_error(code)
        if kinds & {"drive_dependents", "model_library_storage"}:
            if data.get("drive_account_id"):
                raise APIError("DRIVE_ACCOUNT_DELEGATED", "目标账号必须拥有独立 Drive 授权", 409)
            usable, code = is_drive_account_usable(data, drive_credential=own_drive)
            if not usable:
                raise account_error(code)
        source_data = source.data or {}
        patch = {name: source_data[name] for name in ("allow_allocation", "workflows")
                 if copy.get(name) and name in source_data}
        if copy.get("allow_allocation") and "disallowed_allocations" in source_data:
            patch["disallowed_allocations"] = list(source_data.get("disallowed_allocations") or [])
        shared = source_data.get("drive_account_id")
        if copy.get("drive_account_id") and shared and shared != target and not data.get("drive_account_id") and not own_drive:
            shared_row = repo._row(accounts.get(shared))
            if shared_row and not shared_row.get("drive_account_id"):
                usable, code = is_drive_account_usable(shared_row, drive_credential=account_credential(shared_row, "drive", creds))
                if not usable:
                    raise account_error(code)
                patch["drive_account_id"] = shared
        if patch:
            patch_row(row, patch)
    migrated = []
    for item in inventory["bindings"]:
        kind = item["kind"]
        if kind not in kinds:
            continue
        if kind == "drive_dependents":
            if item["record_id"] == target:
                raise APIError("DRIVE_ACCOUNT_DELEGATED", "目标账号必须拥有独立 Drive 授权", 409)
            patch_row(accounts[item["record_id"]], {"drive_account_id": target})
        else:
            _set_binding(session, owner, item, records[kind], source.id, target)
        migrated.append({**item, "target_account_id": target})
    return migrated


def change(service, account_id, action, body, key=None):
    service.require(account_id)
    _validate_body(action, body)
    repo, owner = service.repo, service.owner_id
    digest = service._hash({"account_id": account_id, "action": action, **body})
    operation_id = hashlib.sha256(f"{owner}:{key}".encode()).hexdigest() if key else None
    kept = []
    with repo.store.admission_lock() as acquired:
        if not acquired:
            raise APIError("ADMISSION_BUSY", "账号设置正在更新，请稍后重试", 409, True)
        with transaction(repo, owner) as session:
            previous = session.get(GpuOperationRow, operation_id) if operation_id else None
            if previous is not None:
                if (previous.data or {}).get("body_hash") != digest:
                    raise APIError("IDEMPOTENCY_CONFLICT", "幂等键已用于其他参数", 409)
                return previous.data["result"]
            accounts = _accounts(session, owner)
            source = accounts.get(account_id)
            if not source:
                raise APIError("NOT_FOUND", "Google账号不存在", 404)
            source_data = source.data or {}
            result = {"account_id": account_id, "archived": bool(source_data.get("archived")), "migrated": []}
            if action == "unarchive":
                if source_data.get("archived"):
                    patch_row(source, {"archived": False, "enabled": False, "allow_allocation": False})
                result["archived"] = False
            elif action == "replace" or not source_data.get("archived"):
                if source_data.get("archived"):
                    raise account_error("ACCOUNT_ARCHIVED")
                credentials = session.scalars(select(GpuCredentialRow).where(GpuCredentialRow.owner_id == owner)).all()
                inventory, records = _inventory(session, owner, account_id, accounts)
                target = body.get("target_account_id")
                if action == "replace":
                    result["migrated"] = _replace_in_tx(
                        session, repo, owner, source, target, inventory, records, accounts, credentials, body,
                    )
                    session.flush()
                    inventory, records = _inventory(session, owner, account_id, accounts)
                if action == "archive" or body.get("archive_source"):
                    _check_archive(inventory, clear_bindings=body.get("clear_bindings", False))
                    if body.get("clear_bindings"):
                        for item in inventory["bindings"]:
                            if item["kind"] in _COMPUTE_BINDINGS:
                                _set_binding(session, owner, item, records[item["kind"]], account_id, None)
                                result["migrated"].append({**item, "target_account_id": None})
                    kept = _archive_in_tx(session, owner, source, credentials, target=target, replacement=action == "replace")
                    result["archived"] = True
            if operation_id:
                session.add(GpuOperationRow(id=operation_id, owner_id=owner, account_id=account_id, state="completed",
                                            data={"kind": "account_operation", "operation": action,
                                                  "idempotency_key": key, "body_hash": digest, "result": result}))
    from .google import GoogleService, invalidate_token_cache

    invalidate_token_cache(repo, owner)
    invalidate_drive_caches(owner, store=repo, account_id=account_id)
    if body.get("revoke_remote") and kept:
        google = GoogleService(repo, owner, account_id=account_id)
        for ident, version, data in kept:
            if google.revoke_credential(data):
                confirm_remote_revoke(repo, owner, ident, version, "archived_remote_confirmed")
    return result
