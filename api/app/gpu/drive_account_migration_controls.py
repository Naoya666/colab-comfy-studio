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
from collections.abc import Mapping
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable

from sqlalchemy import select

from app.db import (
    DriveAccountMigrationAttemptRow,
    DriveAccountMigrationCommandRow,
    DriveAccountMigrationGuardRow,
    DriveAccountMigrationItemRow,
    DriveAccountMigrationJobRow,
    DriveAccountMigrationPreviewRow,
    utc_isoformat,
    utcnow,
)
from app.errors import APIError

from . import drive_crypto
from .drive import DriveStorage
from .drive_account_migration_jobs_db import compute_account_migration_item_counts
from .drive_account_migration_rules import DEFAULT_PREVIEW_TTL_SECONDS
from .drive_account_migration_staging import (
    DEFAULT_VPS_STAGING_SAFETY_MARGIN_BYTES,
    _check_local_disk_budget,
    _cleanup_item_staging,
    _hash_regular_file_streaming,
    _measure_job_staging_usage,
    _reconcile_job_local_staging,
    _RuntimeMetrics,
)
from .drive_account_migration_upload import (
    _cancel_resumable_session_best_effort,
    _reconcile_remote_target_by_id,
    verify_job_scope_and_verified_targets,
)
from .drive_vault import DriveVaultError, DriveVaultStore, VaultScope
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


# ---------------------------------------------------------------------------
# Transport Channel Preview & Resume Control (§4.2, §6.3, §7.2, T07, T10)
# ---------------------------------------------------------------------------


def preview_migration_transport(
    repo: Repository,
    owner_id: str,
    job_id: str,
    *,
    transport: str,
    colab_account_id: str | None = None,
    small_file_local_threshold_mb: int | None = None,
    raw_payload: Mapping[str, Any] | None = None,
    ttl_seconds: int = DEFAULT_PREVIEW_TTL_SECONDS,
    stage: str | None = None,
    disk_usage_fn: Callable[[Path], Any] | None = None,
    disk_safety_margin_bytes: int = DEFAULT_VPS_STAGING_SAFETY_MARGIN_BYTES,
    colab_disk_budget_bytes: int | None = None,
    allow_custom_colab_provider: bool = False,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Generate a read-only channel-switch preview over the job's remaining items (§6.3, §7.2, T10).

    Invariants:
    - Never adds objects or alters ``encryption_mode``, ``include_scope``, or source/target accounts.
    - Switching to ``local`` recalculates VPS staging peak & traffic over remaining items and checks VPS free disk.
    - Switching to ``colab_cpu`` re-evaluates CPU account qualification, CLI confidential channel, CuGuard,
      and issues explicit ``trust_boundary`` disclosures requiring recent reauth + explicit consent on ``resume``.
    """
    from .drive_account_migration import (
        _STAGE_ORDER,
        VALID_TRANSPORTS,
        _sha256_json,
        current_migration_stage,
        get_migration_capabilities,
        sweep_expired_migration_previews,
    )
    from .drive_account_migration_colab import (
        DEFAULT_COLAB_VM_SCRATCH_BUDGET_BYTES,
        build_colab_trust_boundary_disclosure,
        compute_item_peak_staging_bytes,
        evaluate_colab_cpu_accounts,
        resolve_item_effective_transport,
    )
    from .drive_account_migration_worker import DISK_RESERVE_BYTES as COLAB_VM_DISK_RESERVE_BYTES

    resolved_stage = current_migration_stage(stage)
    if _STAGE_ORDER.get(resolved_stage, 0) < 4:
        raise APIError("MIGRATION_PHASE_DISABLED", f"当前迁移阶段（{resolved_stage}）尚未开放通道变更预演", 403)

    caps = get_migration_capabilities(stage)
    target_transport = str(transport or "").strip().lower()
    if target_transport not in VALID_TRANSPORTS:
        raise APIError("VALIDATION_ERROR", f"无效的 transport：{transport}", 422)

    body_check = dict(raw_payload or {})
    forbidden_mutations = {
        "include_scope",
        "added_file_ids",
        "source_account_id",
        "target_account_id",
        "dataset_ids",
        "outputs_filter",
        "models_with_source_policy",
    }
    attempted_forbidden = sorted(k for k in forbidden_mutations if k in body_check)
    if attempted_forbidden:
        raise APIError(
            "SCOPE_EXPANSION_FORBIDDEN",
            f"通道变更预演严禁增加或改动迁移范围（{', '.join(attempted_forbidden)}）",
            409,
        )

    store = repo.store
    current = now or utcnow()
    sweep_expired_migration_previews(store, owner_id, now=current)

    with store.db_lock(), store.Session() as session:
        job = session.scalar(
            select(DriveAccountMigrationJobRow).where(
                DriveAccountMigrationJobRow.id == job_id,
                DriveAccountMigrationJobRow.owner_id == owner_id,
            )
        )
        if job is None:
            raise APIError("NOT_FOUND", "迁移作业不存在", 404)
        if job.cutover_committed_at is not None or job.state not in {"paused", "queued"}:
            raise APIError(
                "INVALID_JOB_STATE",
                f"当前作业状态（{job.state}）不允许执行通道变更预演，请先在复制阶段暂停作业",
                409,
            )
        cur_opts = dict(job.options_json or {})
        if "encryption_mode" in body_check and str(body_check["encryption_mode"]).strip().lower() != str(
            cur_opts.get("encryption_mode") or "preserve"
        ):
            raise APIError(
                "ENCRYPTION_MODE_IMMUTABLE",
                "通道变更预演严禁修改加密模式（encryption_mode），请取消旧作业后重新预演",
                409,
            )

        src_acct = str(job.source_account_id)
        dst_acct = str(job.target_account_id)
        enc_mode = str(cur_opts.get("encryption_mode") or "preserve")
        job_ver = int(job.version or 0)
        items = list(
            session.scalars(
                select(DriveAccountMigrationItemRow)
                .where(DriveAccountMigrationItemRow.job_id == job.id)
                .order_by(DriveAccountMigrationItemRow.created_at.asc(), DriveAccountMigrationItemRow.id.asc())
            ).all()
        )

    if small_file_local_threshold_mb is None:
        resolved_threshold_mb = int(cur_opts.get("small_file_local_threshold_mb", 4))
    else:
        if (
            isinstance(small_file_local_threshold_mb, bool)
            or not isinstance(small_file_local_threshold_mb, int)
            or small_file_local_threshold_mb < 0
        ):
            raise APIError("VALIDATION_ERROR", "small_file_local_threshold_mb 必须为非负整数", 422)
        resolved_threshold_mb = small_file_local_threshold_mb

    cleaned_colab_acct: str | None = None
    if colab_account_id is not None and colab_account_id != "":
        if not isinstance(colab_account_id, str) or not colab_account_id.strip():
            raise APIError("VALIDATION_ERROR", "colab_account_id 必须为字符串或 null", 422)
        cleaned_colab_acct = colab_account_id.strip()

    blockers: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    if target_transport == "colab_cpu" and not caps.get("colab_cpu_enabled"):
        blockers.append(
            {
                "code": "MIGRATION_PHASE_DISABLED",
                "message": "当前环境已关闭 Colab CPU 云端中转通道，无法切换至 colab_cpu",
            }
        )

    item_transport_map: dict[str, str] = {}
    remaining_items: list[DriveAccountMigrationItemRow] = []
    completed_items_count = 0
    max_vps_item_peak = 0
    max_colab_item_peak = 0
    has_local_remaining = False
    has_colab_remaining = False
    has_seal_on_colab = False
    has_reencrypt_on_colab = False

    est_vps_dl = 0
    est_vps_ul = 0
    est_colab_dl = 0
    est_colab_ul = 0
    est_readback = 0

    for it in items:
        if it.state == "done":
            completed_items_count += 1
            continue
        if it.state == "cancelled":
            continue
        if it.target_origin in {"reused", "metadata_only"}:
            item_transport_map[it.id] = "none"
            continue

        remaining_items.append(it)
        src_sz = max(0, int(it.source_size or 0))
        tgt_sz = max(0, int(it.target_size if it.target_size is not None else src_sz))
        imeta = dict(it.meta_json or {})
        c_op = str(imeta.get("crypto_op") or ("cipher_passthrough" if it.source_encrypted else "plain_copy"))

        eff_t = resolve_item_effective_transport(
            transport=target_transport,
            small_file_local_threshold_mb=resolved_threshold_mb,
            source_size=src_sz,
            target_origin=str(it.target_origin or "created"),
        )
        item_transport_map[it.id] = eff_t
        item_peak = compute_item_peak_staging_bytes(
            crypto_op=c_op,
            source_size=src_sz,
            target_size=tgt_sz,
            plain_size=it.plain_size,
        )

        if eff_t == "local":
            has_local_remaining = True
            max_vps_item_peak = max(max_vps_item_peak, item_peak)
            est_vps_dl += src_sz
            est_vps_ul += tgt_sz
        else:
            has_colab_remaining = True
            max_colab_item_peak = max(max_colab_item_peak, item_peak)
            est_colab_dl += src_sz
            est_colab_ul += tgt_sz
            est_readback += tgt_sz
            if c_op in {"seal_plaintext", "reencrypt_ciphertext"}:
                est_readback += src_sz
            if c_op == "seal_plaintext":
                has_seal_on_colab = True
            elif c_op == "reencrypt_ciphertext":
                has_reencrypt_on_colab = True

    retained_local_bytes, _ = _measure_job_staging_usage(job_id)
    vps_staging_peak_bytes = (
        max_vps_item_peak + retained_local_bytes + max(0, int(disk_safety_margin_bytes))
        if has_local_remaining
        else retained_local_bytes
    )
    disk_ok, vps_disk_free = _check_local_disk_budget(
        required_bytes=(max_vps_item_peak + retained_local_bytes) if has_local_remaining else 0,
        safety_margin_bytes=disk_safety_margin_bytes if has_local_remaining else 0,
        disk_usage_fn=disk_usage_fn,
    )
    if has_local_remaining and not disk_ok:
        blockers.append(
            {
                "code": "INSUFFICIENT_STAGING_DISK",
                "message": f"切换通道后本机暂存盘空间不足（预计峰值 {vps_staging_peak_bytes} B，当前可用 {vps_disk_free} B）",
                "staging_peak_bytes": vps_staging_peak_bytes,
                "disk_free_bytes": vps_disk_free,
            }
        )

    colab_staging_peak_bytes = (
        max_colab_item_peak + COLAB_VM_DISK_RESERVE_BYTES if has_colab_remaining else 0
    )
    vm_budget = int(colab_disk_budget_bytes or DEFAULT_COLAB_VM_SCRATCH_BUDGET_BYTES)
    if has_colab_remaining and colab_staging_peak_bytes > vm_budget:
        blockers.append(
            {
                "code": "INSUFFICIENT_COLAB_DISK",
                "message": f"剩余大文件预计云端临时盘峰值（{colab_staging_peak_bytes} B）超出 Colab CPU 安全容量上限（{vm_budget} B）",
                "colab_staging_peak_bytes": colab_staging_peak_bytes,
                "colab_disk_budget_bytes": vm_budget,
            }
        )

    effective_colab_acct: str | None = None
    effective_colab_alias: str | None = None
    trust_boundary: dict[str, Any] | None = None

    if target_transport == "colab_cpu":
        cpu_eval = evaluate_colab_cpu_accounts(
            repo,
            owner_id,
            source_account_id=src_acct,
            target_account_id=dst_acct,
            requested_colab_account_id=cleaned_colab_acct,
            colab_cpu_capability_enabled=bool(caps.get("colab_cpu_enabled")),
            allow_custom_provider=allow_custom_colab_provider,
            clock=lambda: current.timestamp(),
        )
        warnings.extend(cpu_eval["selection_warnings"])
        if cpu_eval["selection_blocker"] is not None:
            blockers.append(cpu_eval["selection_blocker"])
        else:
            effective_colab_acct = cpu_eval["selected_account_id"]
            effective_colab_alias = cpu_eval["selected_account_alias"]
        trust_boundary = build_colab_trust_boundary_disclosure(
            repo,
            owner_id,
            source_account_id=src_acct,
            effective_colab_account_id=effective_colab_acct,
            effective_colab_account_alias=effective_colab_alias,
            encryption_mode=enc_mode,
            colab_item_count=sum(1 for t in item_transport_map.values() if t == "colab_cpu"),
            has_seal_plaintext_on_colab=has_seal_on_colab,
            has_reencrypt_on_colab=has_reencrypt_on_colab,
            now_epoch=current.timestamp(),
        )

    new_options = {
        **cur_opts,
        "transport": target_transport,
        "colab_account_id": cleaned_colab_acct if target_transport == "colab_cpu" else None,
        "effective_colab_account_id": effective_colab_acct if target_transport == "colab_cpu" else None,
        "small_file_local_threshold_mb": resolved_threshold_mb,
    }
    if target_transport != "colab_cpu":
        new_options.pop("colab_trust_accepted", None)
        new_options.pop("colab_trust_accepted_at", None)

    estimates = {
        "remaining_files": len(remaining_items),
        "completed_files_skipped": completed_items_count,
        "local_remaining_files": sum(1 for it in remaining_items if item_transport_map.get(it.id) == "local"),
        "colab_cpu_remaining_files": sum(1 for it in remaining_items if item_transport_map.get(it.id) == "colab_cpu"),
        "staging_peak_bytes": vps_staging_peak_bytes,
        "vps_staging_peak_bytes": vps_staging_peak_bytes,
        "vps_disk_free_bytes": vps_disk_free,
        "colab_staging_peak_bytes": colab_staging_peak_bytes,
        "estimated_download_bytes": est_vps_dl + est_colab_dl,
        "estimated_upload_bytes": est_vps_ul + est_colab_ul,
        "estimated_vps_download_bytes": est_vps_dl,
        "estimated_vps_upload_bytes": est_vps_ul,
        "estimated_colab_download_bytes": est_colab_dl,
        "estimated_colab_upload_bytes": est_colab_ul,
        "estimated_readback_bytes": est_readback,
        "estimated_retry_allowance_bytes": int((est_vps_dl + est_colab_dl + est_vps_ul + est_colab_ul) * 0.05),
    }

    if blockers:
        return {
            "preview_id": None,
            "can_proceed": False,
            "expires_at": None,
            "snapshot_digest": None,
            "job_id": job_id,
            "expected_job_version": job_ver,
            "blockers": blockers,
            "warnings": warnings,
            "options": new_options,
            "trust_boundary": trust_boundary,
            "estimates": estimates,
        }

    scope_doc = {
        "job_id": job_id,
        "expected_job_version": job_ver,
        "previous_transport": cur_opts.get("transport", "local"),
        "target_transport": target_transport,
        "effective_colab_account_id": effective_colab_acct,
        "item_transport_map": item_transport_map,
        "colab_trust_boundary": trust_boundary,
        "vps_staging_peak_bytes": vps_staging_peak_bytes,
        "colab_staging_peak_bytes": colab_staging_peak_bytes,
    }
    snapshot_digest = _sha256_json({"owner_id": owner_id, "kind": "transport", "scope": scope_doc, "options": new_options})
    preview_id = f"migtprev-{uuid.uuid4().hex[:24]}"
    expires_at = current + timedelta(seconds=max(60, int(ttl_seconds)))
    report_doc = {
        "warnings": warnings,
        "estimates": estimates,
        "trust_boundary": trust_boundary,
    }

    with store.db_lock(), store.Session.begin() as session:
        store.begin_immediate(session)
        session.add(
            DriveAccountMigrationPreviewRow(
                id=preview_id,
                owner_id=owner_id,
                kind="transport",
                job_id=job_id,
                expires_at=expires_at,
                consumed_at=None,
                snapshot_digest=snapshot_digest,
                scope_json=scope_doc,
                options_json=new_options,
                report_json=report_doc,
                state="ready",
                created_at=current,
                updated_at=current,
            )
        )

    return {
        "preview_id": preview_id,
        "can_proceed": True,
        "expires_at": utc_isoformat(expires_at),
        "snapshot_digest": snapshot_digest,
        "job_id": job_id,
        "expected_job_version": job_ver,
        "blockers": [],
        "warnings": warnings,
        "options": new_options,
        "trust_boundary": trust_boundary,
        "estimates": estimates,
    }


def resume_migration_job(
    repo: Repository,
    owner_id: str,
    job_id: str,
    *,
    idempotency_key: str,
    expected_version: int | None = None,
    transport_preview_id: str | None = None,
    confirm_colab_trust_boundary: bool = False,
    source_storage: DriveStorage | None = None,
    target_storage: DriveStorage | None = None,
    vault: DriveVaultStore | None = None,
    disk_usage_fn: Callable[[Path], Any] | None = None,
    disk_safety_margin_bytes: int = DEFAULT_VPS_STAGING_SAFETY_MARGIN_BYTES,
    colab_provider_factory: Callable[[dict[str, Any]], Any] | None = None,
    allow_custom_colab_provider: bool = False,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Re-verify idle admission, physical identity, policy/key stability, and scope/target drift before resuming (§4.2, §6.3, T07, T10).

    When ``transport_preview_id`` is provided, atomically consumes the ``transport`` preview to switch
    channels on remaining unfinished items without re-uploading already ``verified`` items.
    """
    from . import drive_encryption_config
    from .drive_account_migration import (
        _as_utc,
        _sha256_json,
        get_migration_capabilities,
        public_migration_job,
        require_migration_capability,
        update_migration_guard_phase_in_tx,
    )
    from .drive_account_migration_colab import (
        evaluate_colab_cpu_accounts,
        reconcile_job_relay_instances,
    )

    require_migration_capability("copy_enabled")
    idem = _require_idempotency_key(idempotency_key, "恢复迁移作业")
    tprev_id = str(transport_preview_id or "").strip() or None
    store = repo.store
    current = now or utcnow()
    req_hash = _sha256_json(
        {
            "action": "resume",
            "job_id": job_id,
            "expected_version": expected_version,
            "transport_preview_id": tprev_id,
            "confirm_colab_trust_boundary": bool(confirm_colab_trust_boundary),
        }
    )

    tprev_scope: dict[str, Any] = {}
    tprev_opts: dict[str, Any] = {}

    with store.db_lock(), store.Session() as session:
        existing_cmd = session.scalar(
            select(DriveAccountMigrationCommandRow).where(
                DriveAccountMigrationCommandRow.owner_id == owner_id,
                DriveAccountMigrationCommandRow.idempotency_key == idem,
            )
        )
        if existing_cmd is not None:
            if existing_cmd.request_hash != req_hash:
                raise APIError("IDEMPOTENCY_CONFLICT", "相同 Idempotency-Key 已用于不同请求参数", 409)
            if isinstance(existing_cmd.result_json, dict):
                return {**existing_cmd.result_json, "replayed": True}

        job_snap = session.scalar(
            select(DriveAccountMigrationJobRow).where(
                DriveAccountMigrationJobRow.id == job_id,
                DriveAccountMigrationJobRow.owner_id == owner_id,
            )
        )
        if job_snap is None:
            raise APIError("NOT_FOUND", "迁移作业不存在", 404)
        _assert_expected_version(job_snap, expected_version)
        if job_snap.state not in {"paused", "queued"}:
            raise APIError("INVALID_JOB_STATE", f"当前作业状态（{job_snap.state}）不支持恢复", 409)

        if tprev_id is not None:
            tprow = session.scalar(
                select(DriveAccountMigrationPreviewRow).where(
                    DriveAccountMigrationPreviewRow.id == tprev_id,
                    DriveAccountMigrationPreviewRow.owner_id == owner_id,
                )
            )
            if tprow is None:
                raise APIError("PREVIEW_NOT_FOUND", "通道变更预演快照不存在或不属于当前用户", 404)
            if tprow.kind != "transport" or tprow.job_id != job_id:
                raise APIError("PREVIEW_KIND_MISMATCH", "只能消费绑定当前作业的通道变更预演（transport）", 409)
            if tprow.consumed_at is not None or tprow.state == "consumed":
                raise APIError("PREVIEW_ALREADY_CONSUMED", "该通道变更预演快照已被消费，请重新预演", 409)
            exp_t = _as_utc(tprow.expires_at)
            if exp_t is None or exp_t <= current or tprow.state == "expired":
                raise APIError("PREVIEW_EXPIRED", "通道变更预演快照已过期，请重新执行通道预演", 409)
            tprev_scope = dict(tprow.scope_json or {})
            tprev_opts = dict(tprow.options_json or {})
            exp_jver = tprev_scope.get("expected_job_version")
            if exp_jver is not None and int(job_snap.version or 0) != int(exp_jver):
                raise APIError("VERSION_CONFLICT", "作业状态在通道预演后已发生变化，请重新执行通道变更预演", 409)

        src_acct = str(job_snap.source_account_id)
        dst_acct = str(job_snap.target_account_id)
        subdir = str(job_snap.subdir)
        dst_identity = dict(job_snap.target_identity_json or {})
        pub_guard_doc = dict(job_snap.publish_guard_json or {})
        opts = dict(tprev_opts if tprev_id is not None else (job_snap.options_json or {}))
        kp = dict(job_snap.key_prep_json or {})
        prow = session.get(DriveAccountMigrationPreviewRow, job_snap.preview_id)
        scope_doc = (prow.scope_json if prow and isinstance(prow.scope_json, dict) else {}) or {}

    unconfirmed_relays = reconcile_job_relay_instances(
        repo,
        owner_id,
        job_id,
        provider_factory=colab_provider_factory,
        clock=lambda: current.timestamp(),
    )
    if unconfirmed_relays:
        with store.db_lock(), store.Session.begin() as s_rec:
            store.begin_immediate(s_rec)
            j_rec = s_rec.get(DriveAccountMigrationJobRow, job_id, with_for_update=True)
            if j_rec is not None:
                j_rec.progress_json = {**(j_rec.progress_json or {}), "pending_instance_reconcile": unconfirmed_relays}
                j_rec.updated_at = current
        raise APIError(
            "COLAB_INSTANCE_DESTROY_UNCONFIRMED",
            "旧 Colab CPU 中转实例销毁结果尚未确认，禁止并发恢复或切换通道，请待对账完成后再试",
            409,
        )

    if tprev_id is not None:
        new_transport = str(tprev_opts.get("transport") or "local")
        if new_transport == "colab_cpu":
            if confirm_colab_trust_boundary is not True:
                raise APIError(
                    "COLAB_TRUST_BOUNDARY_CONFIRMATION_REQUIRED",
                    "切换至 Colab CPU 云端中转必须明确确认信任边界与凭据下发告知（confirm_colab_trust_boundary=true）",
                    422,
                )
            caps = get_migration_capabilities()
            if not caps.get("colab_cpu_enabled"):
                raise APIError("MIGRATION_PHASE_DISABLED", "Colab CPU 云端中转通道当前已关闭", 403)
            eff_colab_id = str(tprev_opts.get("effective_colab_account_id") or "").strip()
            cpu_recheck = evaluate_colab_cpu_accounts(
                repo,
                owner_id,
                source_account_id=src_acct,
                target_account_id=dst_acct,
                requested_colab_account_id=eff_colab_id,
                colab_cpu_capability_enabled=True,
                allow_custom_provider=(allow_custom_colab_provider or colab_provider_factory is not None),
                clock=lambda: current.timestamp(),
            )
            if cpu_recheck["selection_blocker"] is not None:
                blk = cpu_recheck["selection_blocker"]
                raise APIError(str(blk["code"]), str(blk["message"]), 409)

        vps_peak_need = int(tprev_scope.get("vps_staging_peak_bytes") or 0)
        if vps_peak_need > 0:
            raw_need = max(0, vps_peak_need - max(0, int(disk_safety_margin_bytes)))
            disk_ok, disk_free = _check_local_disk_budget(
                required_bytes=raw_need,
                safety_margin_bytes=disk_safety_margin_bytes,
                disk_usage_fn=disk_usage_fn,
            )
            if not disk_ok:
                raise APIError(
                    "INSUFFICIENT_STAGING_DISK",
                    f"本机暂存盘空间不足，无法切换通道恢复（需 {vps_peak_need} B，可用 {disk_free} B）",
                    409,
                )

    src_scope = VaultScope(owner_id, src_acct, subdir)
    dst_scope = VaultScope(owner_id, dst_acct, subdir)
    for label, sc in (("源账号", src_scope), ("目标账号", dst_scope)):
        idle, code, reason = drive_encryption_config.check_scope_idle(
            repo, sc, ignore_account_migration_job_id=job_id
        )
        if not idle:
            raise APIError(code or "DEPENDENCY_BLOCKED", f"{label}存在并发活动冲突：{reason}", 409)

    src_cfg = drive_encryption_config.load_encryption_config(store, src_scope)
    dst_cfg = drive_encryption_config.load_encryption_config(store, dst_scope)
    if "source_encryption" in scope_doc and src_cfg["policy_version"] != int(
        (scope_doc.get("source_encryption") or {}).get("policy_version") or 0
    ):
        raise APIError("POLICY_VERSION_CONFLICT", "源账号加密配置在暂停期间已变化，请终止作业后重新预演", 409)
    if "target_encryption" in scope_doc and dst_cfg["policy_version"] != int(
        (scope_doc.get("target_encryption") or {}).get("policy_version") or 0
    ):
        raise APIError("POLICY_VERSION_CONFLICT", "目标账号加密配置在暂停期间已变化，请终止作业后重新预演", 409)

    expected_dst_kid = kp.get("expected_target_active_key_id") or scope_doc.get("target_active_key_id")
    if expected_dst_kid or opts.get("encryption_mode") in {"encrypt_plaintext_only", "reencrypt_all"}:
        vstore = vault or DriveVaultStore()
        try:
            dst_vst = vstore.get_status(dst_scope)
        except (DriveVaultError, drive_crypto.InvalidKeyError) as exc:
            raise APIError("VAULT_CORRUPT", str(exc)[:160], 409) from exc
        if dst_vst.active_key_id != expected_dst_kid:
            raise APIError("KEY_VERSION_CHANGED", "目标账号活动密钥在暂停期间已轮换或失效，请重新预演", 409)

    owns_src = source_storage is None
    owns_dst = target_storage is None
    src_drive = source_storage or DriveStorage.for_physical_account(repo, owner_id, src_acct)
    dst_drive = target_storage or DriveStorage.for_physical_account(repo, owner_id, dst_acct)
    sessions_to_cancel: list[str] = []
    local_items_to_clean: list[str] = []
    reconciled_uploaded_by_item: dict[str, dict[str, Any]] = {}

    try:
        if str(getattr(src_drive, "account_id", "")) != src_acct:
            raise APIError("PHYSICAL_ACCOUNT_CHANGED", "源物理存储客户端账号不匹配", 409)
        if str(getattr(dst_drive, "account_id", "")) != dst_acct:
            raise APIError("PHYSICAL_ACCOUNT_CHANGED", "目标物理存储客户端账号不匹配", 409)
        verify_job_scope_and_verified_targets(
            store, owner_id, job_id, src_drive=src_drive, dst_drive=dst_drive
        )
        if tprev_id is not None:
            staging_folder_id = str(pub_guard_doc.get("staging_job_folder_id") or "")
            dst_pid = str(dst_identity.get("permission_id") or "")
            item_map_pre = dict(tprev_scope.get("item_transport_map") or {})
            with store.db_lock(), store.Session() as s_chk:
                cand_items = list(
                    s_chk.scalars(
                        select(DriveAccountMigrationItemRow).where(DriveAccountMigrationItemRow.job_id == job_id)
                    ).all()
                )
                for cit in cand_items:
                    if cit.state in {"done", "cancelled"} or cit.id not in item_map_pre:
                        continue
                    new_eff = str(item_map_pre[cit.id])
                    if new_eff == str(cit.effective_transport or "local"):
                        continue
                    latt = s_chk.scalar(
                        select(DriveAccountMigrationAttemptRow)
                        .where(DriveAccountMigrationAttemptRow.item_id == cit.id)
                        .order_by(DriveAccountMigrationAttemptRow.attempt.desc())
                        .limit(1)
                    )
                    if (
                        latt is not None
                        and latt.state in {"active", "uploaded"}
                        and latt.new_file_id
                        and latt.target_digest
                        and latt.target_size is not None
                    ):
                        s_name = str(
                            (latt.meta_json or {}).get("staged_remote_name")
                            or (cit.meta_json or {}).get("staged_remote_name")
                            or ""
                        )
                        rec = _reconcile_remote_target_by_id(
                            dst_drive,
                            file_id=latt.new_file_id,
                            expected_parent_id=staging_folder_id,
                            expected_name=s_name or None,
                            expected_size=int(latt.target_size),
                            expected_sha256=latt.target_digest,
                            expected_permission_id=dst_pid,
                            metrics=_RuntimeMetrics(),
                        )
                        if rec is not None:
                            reconciled_uploaded_by_item[cit.id] = rec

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
            if job.state not in {"paused", "queued"}:
                raise APIError("INVALID_JOB_STATE", f"当前作业状态（{job.state}）不支持恢复", 409)

            items = list(
                session.scalars(
                    select(DriveAccountMigrationItemRow).where(DriveAccountMigrationItemRow.job_id == job.id)
                ).all()
            )
            if any(it.state == "conflict" and it.bucket in {"native_workspace", "native_plugins", "native_input"} for it in items):
                raise APIError("SOURCE_DRIFTED", "存在核心工作区漂移冲突项，无法恢复旧作业，请取消后重新预演", 409)

            if tprev_id is not None:
                tprow_tx = session.scalar(
                    select(DriveAccountMigrationPreviewRow)
                    .where(
                        DriveAccountMigrationPreviewRow.id == tprev_id,
                        DriveAccountMigrationPreviewRow.owner_id == owner_id,
                    )
                    .with_for_update()
                )
                if tprow_tx is None or tprow_tx.kind != "transport" or tprow_tx.job_id != job_id:
                    raise APIError("PREVIEW_NOT_FOUND", "通道变更预演不存在", 404)
                if tprow_tx.consumed_at is not None or tprow_tx.state == "consumed":
                    raise APIError("PREVIEW_ALREADY_CONSUMED", "通道变更预演已被消费", 409)
                exp_tx = _as_utc(tprow_tx.expires_at)
                if exp_tx is None or exp_tx <= current or tprow_tx.state == "expired":
                    tprow_tx.state = "expired"
                    tprow_tx.updated_at = current
                    raise APIError("PREVIEW_EXPIRED", "通道变更预演已过期，请重新预演", 409)

                tprow_tx.consumed_at = current
                tprow_tx.state = "consumed"
                tprow_tx.updated_at = current

                updated_opts = dict(tprow_tx.options_json or {})
                if updated_opts.get("transport") == "colab_cpu":
                    updated_opts["colab_trust_accepted"] = True
                    updated_opts["colab_trust_accepted_at"] = utc_isoformat(current)
                job.options_json = updated_opts

                item_map_tx = dict((tprow_tx.scope_json or {}).get("item_transport_map") or {})
                for it in items:
                    if it.state in {"done", "cancelled"} or it.id not in item_map_tx:
                        continue
                    new_eff = str(item_map_tx[it.id])
                    old_eff = str(it.effective_transport or "local")
                    it.effective_transport = new_eff
                    if new_eff != old_eff:
                        latt_tx = session.scalar(
                            select(DriveAccountMigrationAttemptRow)
                            .where(DriveAccountMigrationAttemptRow.item_id == it.id)
                            .order_by(DriveAccountMigrationAttemptRow.attempt.desc())
                            .limit(1)
                            .with_for_update()
                        )
                        if latt_tx is not None and latt_tx.state in {"active", "uploaded"}:
                            rec_doc = reconciled_uploaded_by_item.get(it.id)
                            if rec_doc is not None and latt_tx.target_size is not None:
                                latt_tx.upload_session_ref = None
                                latt_tx.confirmed_offset = int(latt_tx.target_size)
                                latt_tx.state = "uploaded"
                                latt_tx.updated_at = current
                                it.checkpoint = "uploaded"
                                it.target_version = str(rec_doc.get("version") or "") or it.target_version
                            elif latt_tx.target_digest is not None:
                                keep_local = False
                                if new_eff == "local" and latt_tx.staged_path:
                                    sp = Path(latt_tx.staged_path)
                                    if sp.exists() and not sp.is_symlink() and sp.is_file():
                                        sz_l, sha_l, _ = _hash_regular_file_streaming(sp)
                                        if sz_l == int(latt_tx.target_size or -1) and sha_l == latt_tx.target_digest:
                                            keep_local = True
                                if not keep_local:
                                    if latt_tx.upload_session_ref:
                                        sessions_to_cancel.append(latt_tx.upload_session_ref)
                                    latt_tx.state = "abandoned_inflight" if latt_tx.upload_session_ref else "superseded"
                                    latt_tx.upload_session_ref = None
                                    latt_tx.staged_path = None
                                    latt_tx.meta_json = {
                                        **(latt_tx.meta_json or {}),
                                        "frozen_reason": f"transport_switched_{old_eff}_to_{new_eff}",
                                        "legacy_file_id": latt_tx.new_file_id,
                                    }
                                    latt_tx.updated_at = current
                                    it.checkpoint = "pending"
                                    it.new_file_id = None
                                    it.target_digest = None
                                    if old_eff == "local":
                                        local_items_to_clean.append(it.id)
                    it.updated_at = current

            for it in items:
                if it.state == "in_progress":
                    it.state = "pending"
                    it.updated_at = current
            counts = compute_account_migration_item_counts(items)
            prog = {
                **(job.progress_json or {}),
                **counts,
                "stage": "queued",
                "colab_consecutive_alloc_failures": 0,
                "pending_instance_reconcile": [],
            }
            prog.pop("pause_reason", None)
            prog.pop("pause_message", None)

            job.state = "queued"
            job.paused_from_state = None
            job.lease_epoch = int(job.lease_epoch or 0) + 1
            job.lease_token = None
            job.lease_until = None
            job.progress_json = prog
            job.version = int(job.version or 0) + 1
            job.updated_at = current
            update_migration_guard_phase_in_tx(
                session, owner_id=owner_id, job_id=job.id, guard_phase="active", now=current
            )

            res = public_migration_job(job)
            session.add(
                DriveAccountMigrationCommandRow(
                    id=uuid.uuid4().hex,
                    owner_id=owner_id,
                    idempotency_key=idem,
                    action="resume_job",
                    request_hash=req_hash,
                    job_id=job.id,
                    state="completed",
                    result_json=res,
                    created_at=current,
                    updated_at=current,
                )
            )
            session.flush()
            res_out = {**res, "replayed": False}

        for enc_ref in sessions_to_cancel:
            _cancel_resumable_session_best_effort(dst_drive, enc_ref)
        for iid in local_items_to_clean:
            _cleanup_item_staging(job_id, iid)
        return res_out
    finally:
        if owns_src and getattr(src_drive, "_owns_client", False):
            src_drive.client.close()
        if owns_dst and getattr(dst_drive, "_owns_client", False):
            dst_drive.client.close()


# ---------------------------------------------------------------------------
# Retry-Failed Control (§7.2)
# ---------------------------------------------------------------------------


def retry_failed_migration_items(
    repo: Repository,
    owner_id: str,
    job_id: str,
    *,
    idempotency_key: str,
    expected_version: int | None = None,
    colab_provider_factory: Callable[[dict[str, Any]], Any] | None = None,
) -> dict[str, Any]:
    """Reset failed items to ``pending`` and re-queue the job (§7.2)."""
    from .drive_account_migration import (
        _sha256_json,
        acquire_migration_guard_in_tx,
        public_migration_job,
        require_migration_capability,
    )
    from .drive_account_migration_colab import reconcile_job_relay_instances

    require_migration_capability("copy_enabled")
    idem = _require_idempotency_key(idempotency_key, "重试失败项")
    store = repo.store
    req_hash = _sha256_json({"action": "retry_failed", "job_id": job_id, "expected_version": expected_version})

    unconfirmed_relays = reconcile_job_relay_instances(
        repo,
        owner_id,
        job_id,
        provider_factory=colab_provider_factory,
    )
    if unconfirmed_relays:
        raise APIError(
            "COLAB_INSTANCE_DESTROY_UNCONFIRMED",
            "旧 Colab CPU 中转实例销毁尚未确认，请待对账完成后再重试失败项",
            409,
        )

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
        if job.cutover_committed_at is not None or job.state not in {"paused", "failed"}:
            raise APIError("INVALID_JOB_STATE", f"当前作业状态（{job.state}）不允许重试失败项", 409)

        items = list(
            session.scalars(
                select(DriveAccountMigrationItemRow).where(DriveAccountMigrationItemRow.job_id == job.id)
            ).all()
        )
        now = utcnow()
        retried = 0
        for it in items:
            if it.state == "failed":
                it.state = "pending"
                it.error_code = None
                meta = dict(it.meta_json or {})
                meta.pop("error_message", None)
                it.meta_json = meta
                it.updated_at = now
                retried += 1
        if retried == 0:
            raise APIError("NO_FAILED_ITEMS", "当前作业没有可重试的失败项", 409)

        guard = session.get(DriveAccountMigrationGuardRow, owner_id)
        if guard is None:
            acquire_migration_guard_in_tx(
                session,
                owner_id=owner_id,
                job_id=job.id,
                source_account_id=job.source_account_id,
                target_account_id=job.target_account_id,
                subdir=job.subdir,
                guard_phase="active",
                now=now,
            )
        elif guard.job_id == job.id:
            guard.guard_phase = "active"
            guard.version = int(guard.version or 0) + 1
            guard.updated_at = now
        else:
            raise APIError("MIGRATION_ALREADY_ACTIVE", "当前存在其他活跃迁移作业，无法重入", 409)

        counts = compute_account_migration_item_counts(items)
        prog = {
            **(job.progress_json or {}),
            **counts,
            "stage": "queued",
            "colab_consecutive_alloc_failures": 0,
            "pending_instance_reconcile": [],
        }
        prog.pop("pause_reason", None)
        prog.pop("pause_message", None)
        job.state = "queued"
        job.paused_from_state = None
        job.lease_epoch = int(job.lease_epoch or 0) + 1
        job.lease_token = None
        job.lease_until = None
        job.progress_json = prog
        job.version = int(job.version or 0) + 1
        job.updated_at = now

        res = public_migration_job(job)
        session.add(
            DriveAccountMigrationCommandRow(
                id=uuid.uuid4().hex,
                owner_id=owner_id,
                idempotency_key=idem,
                action="retry_failed",
                request_hash=req_hash,
                job_id=job.id,
                state="completed",
                result_json=res,
                created_at=now,
                updated_at=now,
            )
        )
        session.flush()
        return {**res, "replayed": False}


# ---------------------------------------------------------------------------
# Cancel Control (§3.1, §6.3, §7.2)
# ---------------------------------------------------------------------------


def cancel_migration_job(
    repo: Repository,
    owner_id: str,
    job_id: str,
    *,
    idempotency_key: str,
    expected_version: int | None = None,
    target_storage: DriveStorage | None = None,
) -> dict[str, Any]:
    """Cancel an uncommitted migration job, preserving B isolated copies and imported readonly keys (§3.1, §6.3, §7.2)."""
    from .drive_account_migration import (
        _as_utc,
        _sha256_json,
        public_migration_job,
        release_migration_guard_in_tx,
        require_migration_capability,
        update_migration_guard_phase_in_tx,
    )

    require_migration_capability("copy_enabled")
    idem = _require_idempotency_key(idempotency_key, "取消迁移作业")
    store = repo.store
    req_hash = _sha256_json({"action": "cancel", "job_id": job_id, "expected_version": expected_version})

    encrypted_session_refs: list[str] = []
    dst_acct: str | None = None
    dst_perm_id = ""
    had_live_lease = False
    needs_publish_withdrawal = False

    with store.db_lock(), store.Session() as pre_sess:
        replayed = _check_existing_command_in_tx(
            pre_sess, owner_id=owner_id, idempotency_key=idem, request_hash=req_hash
        )
        if replayed is not None:
            return replayed
        pre_job = pre_sess.scalar(
            select(DriveAccountMigrationJobRow).where(
                DriveAccountMigrationJobRow.id == job_id,
                DriveAccountMigrationJobRow.owner_id == owner_id,
            )
        )
        if pre_job is None:
            raise APIError("NOT_FOUND", "迁移作业不存在", 404)
        _assert_expected_version(pre_job, expected_version)
        if pre_job.cutover_committed_at is not None:
            raise APIError("CUTOVER_ALREADY_COMMITTED", "迁移作业已完成切流提交，禁止取消", 409)
        if pre_job.state in {"completed", "completed_with_errors", "copy_verified", "publishing", "cutting_over"}:
            raise APIError("INVALID_JOB_STATE", f"当前作业状态（{pre_job.state}）不允许直接取消", 409)
        dst_acct = str(pre_job.target_account_id)
        dst_perm_id = str((pre_job.target_identity_json or {}).get("permission_id") or "")
        pre_items = list(
            pre_sess.scalars(
                select(DriveAccountMigrationItemRow).where(DriveAccountMigrationItemRow.job_id == pre_job.id)
            ).all()
        )
        needs_publish_withdrawal = any(
            it.target_origin == "created" and (it.checkpoint == "published" or bool(it.publish_evidence_json))
            for it in pre_items
        )

    # If any item was moved into formal directories before cutover failed/interrupted, withdraw BEFORE releasing guard (§4.2, §6.3, T07)!
    withdrawn_summary: dict[str, Any] | None = None
    if needs_publish_withdrawal:
        from .drive_account_migration_cutover import withdraw_uncommitted_published_items

        owns_w_dst = target_storage is None
        w_drive: DriveStorage | None = target_storage
        try:
            if w_drive is None:
                w_drive = DriveStorage.for_physical_account(repo, owner_id, str(dst_acct))
            withdrawn_summary = withdraw_uncommitted_published_items(
                store,
                owner_id=owner_id,
                job_id=job_id,
                dst_drive=w_drive,
                dst_permission_id=dst_perm_id,
            )
        finally:
            if owns_w_dst and w_drive is not None and getattr(w_drive, "_owns_client", False):
                w_drive.client.close()

        if not withdrawn_summary["all_withdrawn"]:
            with store.db_lock(), store.Session.begin() as iso_sess:
                store.begin_immediate(iso_sess)
                j_iso = iso_sess.get(DriveAccountMigrationJobRow, job_id, with_for_update=True)
                if j_iso is not None and j_iso.cutover_committed_at is None:
                    now_iso = utcnow()
                    j_iso.state = "repair_required"
                    j_iso.lease_epoch = int(j_iso.lease_epoch or 0) + 1
                    j_iso.lease_token = None
                    j_iso.lease_until = None
                    j_iso.progress_json = {
                        **(j_iso.progress_json or {}),
                        "stage": "repair_required",
                        "isolated_items": withdrawn_summary["isolated_items"],
                    }
                    j_iso.version = int(j_iso.version or 0) + 1
                    j_iso.updated_at = now_iso
                    update_migration_guard_phase_in_tx(
                        iso_sess,
                        owner_id=owner_id,
                        job_id=job_id,
                        guard_phase="repair_required",
                        publish_scope={"committed": False, "isolated_items": withdrawn_summary["isolated_items"]},
                        now=now_iso,
                    )
            raise APIError(
                "RECONCILE_REQUIRED",
                f"存在 {len(withdrawn_summary['isolated_items'])} 个已发布目标对象被外部修改或无法证明归属，已保持目标发布保护隔离",
                409,
            )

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
        if job.cutover_committed_at is not None:
            raise APIError("CUTOVER_ALREADY_COMMITTED", "迁移作业已完成切流提交，禁止取消", 409)
        if job.state in {"completed", "completed_with_errors", "copy_verified", "publishing", "cutting_over"}:
            raise APIError("INVALID_JOB_STATE", f"当前作业状态（{job.state}）不允许直接取消", 409)

        now = utcnow()
        dst_acct = str(job.target_account_id)
        exp_until = _as_utc(job.lease_until)
        had_live_lease = bool(job.lease_token and exp_until is not None and exp_until > now)

        items = list(
            session.scalars(
                select(DriveAccountMigrationItemRow).where(DriveAccountMigrationItemRow.job_id == job.id)
            ).all()
        )
        attempts = list(
            session.scalars(
                select(DriveAccountMigrationAttemptRow).where(DriveAccountMigrationAttemptRow.job_id == job.id)
            ).all()
        )
        for att in attempts:
            if att.upload_session_ref:
                encrypted_session_refs.append(att.upload_session_ref)
            if att.state in {"active"}:
                att.state = "cancelled"
                att.upload_session_ref = None
                if not had_live_lease:
                    att.staged_path = None
                att.updated_at = now

        for it in items:
            if it.state in {"pending", "in_progress"}:
                it.state = "cancelled"
                it.updated_at = now

        # Transition cancelling -> cancelled within fenced transaction; preserve B isolated staged copies by default!
        job.state = "cancelled"
        job.lease_epoch = int(job.lease_epoch or 0) + 1
        job.lease_token = None
        job.lease_until = None
        kp = dict(job.key_prep_json or {})
        counts = compute_account_migration_item_counts(items)
        job.progress_json = {
            **(job.progress_json or {}),
            **counts,
            "stage": "cancelled",
        }
        job.finalization_json = {
            **(job.finalization_json or {}),
            "cancelled_at": utc_isoformat(now),
            "target_staged_retained_by_default": True,
            "source_untouched": True,
            "added_readonly_key_ids": list(kp.get("added_readonly_key_ids") or []),
        }
        job.version = int(job.version or 0) + 1
        job.updated_at = now

        # Safe to release guard since pre-publish Phase 1A has zero published objects in B business dirs
        release_migration_guard_in_tx(session, owner_id=owner_id, job_id=job.id)

        res = public_migration_job(job)
        session.add(
            DriveAccountMigrationCommandRow(
                id=uuid.uuid4().hex,
                owner_id=owner_id,
                idempotency_key=idem,
                action="cancel_job",
                request_hash=req_hash,
                job_id=job.id,
                state="completed",
                result_json=res,
                created_at=now,
                updated_at=now,
            )
        )
        session.flush()

    if encrypted_session_refs and dst_acct:
        owns_dst = target_storage is None
        dst_drive: DriveStorage | None = target_storage
        try:
            if dst_drive is None:
                dst_drive = DriveStorage.for_physical_account(repo, owner_id, dst_acct)
            for ref in encrypted_session_refs:
                _cancel_resumable_session_best_effort(dst_drive, ref)
        except Exception:
            pass
        finally:
            if owns_dst and dst_drive is not None and getattr(dst_drive, "_owns_client", False):
                dst_drive.client.close()

    if not had_live_lease:
        _reconcile_job_local_staging(job_id, expect_empty=True)

    from .drive_account_migration_colab import (
        mark_migration_relay_instances_stopping,
        reconcile_job_relay_instances,
    )

    with contextlib.suppress(Exception):
        mark_migration_relay_instances_stopping(repo, owner_id, job_id=job_id)
        reconcile_job_relay_instances(repo, owner_id, job_id)

    return {**res, "replayed": False}
