"""Phase 4 job-scoped source Drive trash cleanup, crash/timeout reconciliation,
permanent-delete receipt verification, and per-ID disposition reporting.

Specification: ``docs/specs/GOOGLE_DRIVE_CROSS_ACCOUNT_MIGRATION.md`` (§2.4, §6.2, §6.4, §7.2, §8, T12).

Safety & scope invariants:
- Cleanup scope can ONLY shrink:
    trash_candidates  = initial_cleanup_ceiling ∩ committed_verified_mappings ∩ currently_safe_sources
    delete_candidates = job_confirmed_trashed_ids ∩ currently_explicitly_trashed_on_A ∩ user_confirmed_ids
- Executor ALWAYS resolves physical Drive accounts recorded on the server-side job
  (``DriveStorage.for_physical_account``); client-supplied account IDs never override source/target bindings.
- NEVER permanently deletes inside the migration executor; ``source_trash`` ONLY sets ``trashed=True``
  with a single-use job receipt marker in ``appProperties['cgs_mig_trash']``.
- Before trashing or permanently deleting any source file on A, re-verifies BOTH:
  1) Source A ownership, parent chain, version/revision/digest, ``canTrash`` / ``explicitlyTrashed`` / ``canDelete``,
     and zero remaining business references on A;
  2) Target B physical copy existence, non-trashed state, ownership, unshared permissions, parent folder,
     size/digest/revision integrity, Vault decryption key availability, and intact DB business mapping.
  If Target B was modified, moved, trashed, or deleted after acceptance, Source A is RETAINED!
- HTTP ``404`` under ``drive.file`` is NEVER treated as trash or deletion success (§1.1, §6.4.3).
- Transport timeouts, 5xx errors, or crashes transition items to ``uncertain_reconcile``; uncertain items
  and externally/unproven trashed items are strictly excluded from permanent deletion.
- Files restored by the user and manually re-trashed on Drive fail receipt/version verification and
  cannot reuse old migration trash authorization (§6.4.3, T12).
"""

from __future__ import annotations

import contextlib
import os
import uuid
from collections.abc import Callable
from datetime import datetime, timedelta
from typing import Any
from urllib.parse import quote

import httpx
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from app.db import (
    DriveAccountMigrationCommandRow,
    DriveAccountMigrationGuardRow,
    DriveAccountMigrationItemRow,
    DriveAccountMigrationJobRow,
    DriveAccountMigrationPreviewRow,
    DriveCleanupJobRow,
    DriveOutputLocationRow,
    DriveWorkspaceEntryRow,
    NativeOffloadedOutputRow,
    NativeOutputRedirectRow,
    SettingRow,
    Store,
    utc_isoformat,
    utcnow,
)
from app.errors import APIError

from . import drive_encryption_config, drive_usage, native
from .drive import FOLDER_MIME, DriveError, DriveStorage
from .drive_vault import (
    KEY_STATE_ACTIVE,
    KEY_STATE_DECRYPT_ONLY,
    DriveVaultError,
    DriveVaultStore,
    VaultScope,
)
from .google import GoogleError
from .native_drive_scope import native_drive_subdir
from .repository import GpuAccountRow, ModelLibraryRow, Repository
from .train_repository import (
    ACTIVE_FIZGIG_SESSION_STATES,
    FizgigSessionRow,
    TrainDatasetItemRow,
    TrainRunRow,
    is_uncleaned_train_run_row,
)

MIGRATION_SOURCE_CLEANUP_TOGGLE_ENV = "DRIVE_MIGRATION_SOURCE_CLEANUP_ENABLED"
MIGRATION_TRASH_RECEIPT_PROP = "cgs_mig_trash"

TRASH_AUTO_DELETE_NOTICE = (
    "Google Drive 回收站中的文件仍占用源账号存储配额，通常会在移入回收站 30 天后由 Google 自动永久删除；"
    "移入回收站既不会立即释放配额，也不能作为长期备份。"
)
RESTORE_NON_REBIND_NOTICE = (
    "从 Google Drive 回收站恢复源文件不会自动回切算力委托、默认存储或业务引用；"
    "如需将数据迁回原账号，请以当前目标盘为源重新发起迁移预演。"
)


def is_source_cleanup_feature_toggle_enabled() -> bool:
    """Independent release toggle for §6.4 / §8 source trash & permanent delete (defaults True when stage >= phase4)."""
    raw = os.getenv(MIGRATION_SOURCE_CLEANUP_TOGGLE_ENV)
    if raw is None or not raw.strip():
        return True
    return raw.strip().lower() not in {"0", "false", "no", "off", "disabled"}


_CLEANUP_FILE_META_FIELDS = (
    "id,name,mimeType,parents,size,quotaBytesUsed,md5Checksum,sha256Checksum,"
    "version,headRevisionId,trashed,explicitlyTrashed,trashedTime,ownedByMe,"
    "driveId,shared,permissions,capabilities,appProperties"
)


def _fetch_file_meta_safe(drive: DriveStorage, file_id: str) -> tuple[str, int, dict[str, Any] | None, str | None]:
    """Fetch live Drive metadata distinguishing ok / not_found / transport_or_5xx / forbidden."""
    try:
        resp = drive._request(
            "GET",
            f"{drive.base_url}/files/{quote(file_id, safe='')}",
            params={"fields": _CLEANUP_FILE_META_FIELDS, "supportsAllDrives": "true"},
            retryable=False,
        )
    except (httpx.HTTPError, DriveError, GoogleError, OSError) as exc:
        return "uncertain", 0, None, f"Drive 元数据查询中断：{str(exc)[:140]}"

    if resp.status_code == 200:
        return "ok", 200, resp.json(), None
    if resp.status_code == 404:
        return "not_found", 404, None, "Drive 返回 404（drive.file 下不直接视为已删除）"
    if resp.status_code == 429 or resp.status_code >= 500:
        return "uncertain", resp.status_code, None, f"Drive 服务端暂时异常（HTTP {resp.status_code}）"
    return "denied", resp.status_code, None, f"Drive 拒绝访问该文件（HTTP {resp.status_code}）"


def assert_cleanup_workloads_idle(
    repo: Repository,
    owner_id: str,
    *,
    source_account_id: str,
    target_account_id: str,
    subdir: str,
    allow_job_id: str | None = None,
) -> None:
    """Verify no active native/Fizgig/training/encryption/governance workloads conflict with cleanup (§6.4.1)."""
    store = repo.store
    with store.db_lock(), store.Session() as session:
        guard = session.get(DriveAccountMigrationGuardRow, owner_id)
        if guard is not None and (allow_job_id is None or guard.job_id != allow_job_id):
            raise APIError(
                "MIGRATION_ALREADY_ACTIVE",
                f"当前存在进行中的跨账号迁移保护占位（{guard.job_id}，阶段：{guard.guard_phase}），已中止清理操作",
                409,
            )

        active_cleanup = session.scalar(
            select(DriveCleanupJobRow.id)
            .where(
                DriveCleanupJobRow.owner_id == owner_id,
                DriveCleanupJobRow.account_id.in_((source_account_id, target_account_id)),
                DriveCleanupJobRow.state.in_(("queued", "running", "reconciling")),
            )
            .limit(1)
        )
        if active_cleanup is not None:
            raise APIError(
                "DEPENDENCY_BLOCKED",
                f"源盘或目标盘存在正在运行的存储治理清理任务（{active_cleanup}），请等待完成后再试",
                409,
            )

        fizgig_rows = session.scalars(
            select(FizgigSessionRow).where(
                FizgigSessionRow.owner_id == owner_id,
                FizgigSessionRow.state.in_(tuple(ACTIVE_FIZGIG_SESSION_STATES)),
            )
        ).all()
        for fz in fizgig_rows:
            facct = str((fz.data or {}).get("drive_account_id") or "")
            if not facct or facct in {source_account_id, target_account_id}:
                raise APIError(
                    "DEPENDENCY_BLOCKED",
                    f"检测到活跃的 Fizgig 训练会话（{fz.id}），执行源端清理前请先结束会话",
                    409,
                )

        run_rows = session.scalars(
            select(TrainRunRow).where(TrainRunRow.owner_id == owner_id)
        ).all()
        for tr in run_rows:
            tdata = dict(tr.data or {})
            tacct = str(tdata.get("drive_account_id") or "")
            if tacct in {source_account_id, target_account_id} and is_uncleaned_train_run_row(tr):
                if str(tr.state or "") in {"queued", "preparing", "running", "stopping", "resuming"}:
                    raise APIError(
                        "DEPENDENCY_BLOCKED",
                        f"检测到正在运行的训练任务（{tr.id}），已阻止源端清理",
                        409,
                    )

    for label, acct_id in (("源账号", source_account_id), ("目标账号", target_account_id)):
        scope = VaultScope(owner_id, acct_id, subdir)
        idle, err_code, reason = drive_encryption_config.check_scope_idle(repo, scope)
        if not idle:
            raise APIError(
                err_code or "DEPENDENCY_BLOCKED",
                f"{label}存在活动会话或并发写任务，禁止执行清理：{reason}",
                409,
            )


def _has_remaining_source_reference_in_session(
    session,
    owner_id: str,
    *,
    source_account_id: str,
    subdir: str,
    item: DriveAccountMigrationItemRow,
) -> tuple[bool, str | None]:
    """Return (True, reason) if any retained/active business entity on Source A still depends on ``item.old_file_id``."""
    old_fid = str(item.old_file_id or "").strip()
    if not old_fid:
        return True, "missing_old_file_id"

    # 1. Model library rows still referencing old_file_id
    for mrow in session.scalars(select(ModelLibraryRow).where(ModelLibraryRow.owner_id == owner_id)).all():
        mdata = dict(mrow.data or {})
        if str(mdata.get("drive_file_id") or "") == old_fid or str(mdata.get("offload_drive_file_id") or "") == old_fid:
            return True, "referenced_by_model_library"

    # 2. Dataset items still referencing old_file_id
    for drow in session.scalars(
        select(TrainDatasetItemRow).where(
            TrainDatasetItemRow.owner_id == owner_id,
            TrainDatasetItemRow.state != "deleted",
        )
    ).all():
        ddata = dict(drow.data or {})
        if str(ddata.get("drive_file_id") or "") == old_fid:
            return True, "referenced_by_dataset_item"

    # 3. Output location without redirect (retained output on A), or direct unredirected favorite/attribution/offload
    loc_old = session.scalar(
        select(DriveOutputLocationRow).where(
            DriveOutputLocationRow.owner_id == owner_id,
            DriveOutputLocationRow.file_id == old_fid,
        )
    )
    redir = session.scalar(
        select(NativeOutputRedirectRow).where(
            NativeOutputRedirectRow.owner_id == owner_id,
            NativeOutputRedirectRow.old_file_id == old_fid,
        )
    )
    if loc_old is not None and str(loc_old.account_id) == source_account_id and redir is None:
        return True, "retained_output_on_source"

    from . import native_outputs

    fav_row = session.scalar(
        select(SettingRow).where(
            SettingRow.id == native_outputs._favorites_key(owner_id),
            SettingRow.owner_id == owner_id,
        )
    )
    if fav_row is not None and isinstance(fav_row.data, dict):
        fav_items = fav_row.data.get("items")
        if isinstance(fav_items, dict) and old_fid in fav_items and redir is None:
            return True, "referenced_by_unmigrated_favorite"
        if isinstance(fav_items, list) and old_fid in fav_items and redir is None:
            return True, "referenced_by_unmigrated_favorite"

    for off_row in session.scalars(
        select(NativeOffloadedOutputRow).where(NativeOffloadedOutputRow.owner_id == owner_id)
    ).all():
        if str(off_row.file_id or "") == old_fid and str(off_row.account_id or "") == source_account_id:
            return True, "referenced_by_source_offloaded_output"

    # 4. If any active compute account still writes directly to source_account_id (e.g. delegation rebind unchecked),
    #    protect workspace/plugins/input files on A (§5.3)!
    if item.bucket in {"native_workspace", "native_plugins", "native_input"}:
        acct_rows = session.scalars(
            select(GpuAccountRow).where(GpuAccountRow.owner_id == owner_id)
        ).all()
        for arow in acct_rows:
            adata = dict(arow.data or {})
            if adata.get("archived") or adata.get("enabled") is False:
                continue
            aid = str(adata.get("account_id") or arow.id or "")
            delegated = str(adata.get("drive_account_id") or "").strip()
            eff_dest = delegated if delegated else aid
            if eff_dest == source_account_id and bool(adata.get("colab_connected") or adata.get("allow_allocation")):
                # Check if this account was explicitly left writing to A
                return True, "compute_account_still_writes_to_source"

    return False, None


def _verify_target_business_mapping_in_session(
    session,
    owner_id: str,
    *,
    target_account_id: str,
    subdir: str,
    item: DriveAccountMigrationItemRow,
) -> tuple[bool, str | None]:
    """Verify the migrated business mapping in DB still points cleanly to ``(target_account_id, item.new_file_id)``."""
    new_fid = str(item.new_file_id or "").strip()
    if not new_fid:
        return False, "missing_target_file_id"

    bucket = str(item.bucket or "")
    if bucket == "native_workspace":
        ws = session.scalar(
            select(DriveWorkspaceEntryRow).where(
                DriveWorkspaceEntryRow.owner_id == owner_id,
                DriveWorkspaceEntryRow.account_id == target_account_id,
                DriveWorkspaceEntryRow.subdir == subdir,
                DriveWorkspaceEntryRow.file_id == new_fid,
                DriveWorkspaceEntryRow.state == "active",
                DriveWorkspaceEntryRow.deleted_at.is_(None),
            )
        )
        if ws is None:
            return False, "target_workspace_mapping_missing"
    elif bucket == "native_outputs":
        loc = session.scalar(
            select(DriveOutputLocationRow).where(
                DriveOutputLocationRow.owner_id == owner_id,
                DriveOutputLocationRow.file_id == new_fid,
                DriveOutputLocationRow.account_id == target_account_id,
            )
        )
        redir = session.scalar(
            select(NativeOutputRedirectRow).where(
                NativeOutputRedirectRow.owner_id == owner_id,
                NativeOutputRedirectRow.old_file_id == item.old_file_id,
            )
        )
        if loc is None or redir is None or str(redir.new_file_id or "") != new_fid:
            return False, "target_output_mapping_missing"
    elif bucket in {"models_unlinked", "models_with_source"}:
        matched_model = False
        for mrow in session.scalars(select(ModelLibraryRow).where(ModelLibraryRow.owner_id == owner_id)).all():
            mdata = dict(mrow.data or {})
            if (
                str(mdata.get("drive_account_id") or "") == target_account_id
                and str(mdata.get("drive_file_id") or "") == new_fid
                and str(mdata.get("state") or "") == "ready"
            ):
                matched_model = True
                break
        if not matched_model:
            return False, "target_model_mapping_missing"
    elif bucket == "datasets":
        matched_ds = False
        for drow in session.scalars(
            select(TrainDatasetItemRow).where(
                TrainDatasetItemRow.owner_id == owner_id,
                TrainDatasetItemRow.state != "deleted",
            )
        ).all():
            ddata = dict(drow.data or {})
            if (
                str(ddata.get("drive_account_id") or "") == target_account_id
                and str(ddata.get("drive_file_id") or "") == new_fid
            ):
                matched_ds = True
                break
        if not matched_ds:
            return False, "target_dataset_mapping_missing"

    return True, None


def verify_target_copy_safe_for_source_cleanup(
    store: Store,
    owner_id: str,
    *,
    job: DriveAccountMigrationJobRow,
    item: DriveAccountMigrationItemRow,
    target_drive: DriveStorage,
    vault_store: DriveVaultStore | None = None,
) -> tuple[bool, str | None]:
    """Verify Target B's physical copy, permissions, Vault key, and DB mapping remain completely intact (§6.4.2, §6.4.4, T12)."""
    from .drive_account_migration import _has_external_sharing, _parse_int_or_none
    from .drive_encryption_migration import _drive_content_revision_drifted

    dst_acct = str(job.target_account_id)
    subdir = str(job.subdir or native_drive_subdir())
    dst_identity = dict(job.target_identity_json or {})
    dst_pid = str(dst_identity.get("permission_id") or "")
    new_fid = str(item.new_file_id or "").strip()
    if not new_fid or new_fid == item.old_file_id:
        return False, "invalid_target_file_id"

    with store.db_lock(), store.Session() as session:
        mapping_ok, mapping_reason = _verify_target_business_mapping_in_session(
            session,
            owner_id,
            target_account_id=dst_acct,
            subdir=subdir,
            item=item,
        )
        if not mapping_ok:
            return False, mapping_reason

    # Verify Vault decryption key on B if target copy is encrypted
    if item.target_key_id:
        vstore = vault_store or DriveVaultStore()
        try:
            dst_vst = vstore.get_status(VaultScope(owner_id, dst_acct, subdir))
            usable_kids = {
                k.key_id
                for k in dst_vst.keys
                if k.state in {KEY_STATE_ACTIVE, KEY_STATE_DECRYPT_ONLY}
            }
            if item.target_key_id not in usable_kids:
                return False, "target_encryption_key_missing"
        except (DriveVaultError, Exception):
            return False, "target_vault_unreadable"

    status_kind, _, meta_b, _ = _fetch_file_meta_safe(target_drive, new_fid)
    if status_kind != "ok" or meta_b is None:
        return False, "target_missing_or_unreachable"
    if meta_b.get("trashed") is True:
        return False, "target_trashed_after_accept"
    if meta_b.get("ownedByMe") is False or meta_b.get("driveId") or _has_external_sharing(meta_b, dst_pid):
        return False, "target_ownership_or_sharing_changed"

    if item.target_parent_id and item.target_parent_id not in (meta_b.get("parents") or []):
        return False, "target_parent_changed_after_accept"

    expected_size = item.target_size if item.target_size is not None else item.source_size
    if expected_size is not None and _parse_int_or_none(meta_b.get("size")) != int(expected_size):
        return False, "target_modified_after_accept"

    imeta = dict(item.meta_json or {})
    pub_ev = dict(item.publish_evidence_json or {})
    expected_ver = str(pub_ev.get("published_version") or item.target_version or "") or None
    expected_rev = str(imeta.get("target_revision") or "") or None
    if _drive_content_revision_drifted(expected_ver, expected_rev, meta_b):
        return False, "target_modified_after_accept"

    act_sha = str(meta_b.get("sha256Checksum") or "").strip().lower()
    if item.target_digest and act_sha and act_sha != str(item.target_digest).lower():
        return False, "target_modified_after_accept"

    expected_md5 = str(imeta.get("target_remote_md5") or imeta.get("target_md5") or "").strip().lower()
    act_md5 = str(meta_b.get("md5Checksum") or "").strip().lower()
    if expected_md5 and act_md5 and act_md5 != expected_md5:
        return False, "target_modified_after_accept"

    return True, None


def _committed_old_file_ids_for_job(job: DriveAccountMigrationJobRow, items: list[DriveAccountMigrationItemRow]) -> set[str]:
    csum = dict(job.cutover_summary_json or {})
    ref_sum = dict(csum.get("ref_summary") or {})
    explicit = csum.get("committed_old_file_ids")
    if isinstance(explicit, list) and explicit:
        return {str(x) for x in explicit if x}
    # Fallback: all done items with published / verified_reuse checkpoint
    return {
        str(it.old_file_id)
        for it in items
        if it.state == "done" and it.checkpoint in {"published", "verified_reuse", "source_trashed", "trash_intent", "uncertain_reconcile", "reconciled_external_trash"}
    } - set(str(x) for x in (ref_sum.get("excluded_old_file_ids") or []))


def build_source_cleanup_report(
    store: Store,
    owner_id: str,
    job_id: str,
) -> dict[str, Any]:
    """Build the §6.4.5 per-ID source disposition report across all 6 canonical categories:
    ``trashed``, ``still_using_quota``, ``permanently_deleted``, ``retained``, ``restricted``, ``unknown``.
    """
    with store.db_lock(), store.Session() as session:
        job = session.scalar(
            select(DriveAccountMigrationJobRow).where(
                DriveAccountMigrationJobRow.id == job_id,
                DriveAccountMigrationJobRow.owner_id == owner_id,
            )
        )
        if job is None:
            raise APIError("NOT_FOUND", "迁移作业不存在", 404)
        items = list(
            session.scalars(
                select(DriveAccountMigrationItemRow)
                .where(DriveAccountMigrationItemRow.job_id == job_id)
                .order_by(DriveAccountMigrationItemRow.created_at.asc(), DriveAccountMigrationItemRow.id.asc())
            ).all()
        )
        init_prev = session.get(DriveAccountMigrationPreviewRow, job.preview_id)
        init_scope = dict(init_prev.scope_json or {}) if init_prev is not None else {}
        fin = dict(job.finalization_json or {})
        src_acct = str(job.source_account_id)
        dst_acct = str(job.target_account_id)
        job_state = str(job.state)

    trashed: list[dict[str, Any]] = []
    still_using_quota: list[dict[str, Any]] = []
    permanently_deleted: list[dict[str, Any]] = []
    retained: list[dict[str, Any]] = []
    restricted: list[dict[str, Any]] = []
    unknown: list[dict[str, Any]] = []

    seen_old_ids: set[str] = set()
    for it in items:
        seen_old_ids.add(it.old_file_id)
        tev = dict(it.trash_evidence_json or {})
        tstate = str(tev.get("state") or "")
        sz = int(tev.get("size") if tev.get("size") is not None else (it.source_size or 0))
        qsz = int(tev.get("quota_bytes") if tev.get("quota_bytes") is not None else sz)
        base_entry = {
            "item_id": it.id,
            "old_file_id": it.old_file_id,
            "new_file_id": it.new_file_id,
            "bucket": it.bucket,
            "label": it.source_relpath or it.source_name or it.old_file_id,
            "size": sz,
            "quota_bytes": qsz,
            "target_origin": it.target_origin,
        }

        if tstate == "permanently_deleted":
            permanently_deleted.append(
                {
                    **base_entry,
                    "permanently_deleted_at": tev.get("permanently_deleted_at"),
                    "cleanup_job_id": tev.get("cleanup_job_id"),
                }
            )
        elif tstate == "source_trashed" or it.checkpoint == "source_trashed":
            can_perm = bool(
                tev.get("trashed_by_job") is True
                and tev.get("eligible_for_permanent_delete", True) is not False
            )
            entry_tr = {
                **base_entry,
                "trashed_at": tev.get("trashed_at"),
                "trashed_version": tev.get("trashed_version"),
                "can_permanently_delete": can_perm,
                "still_using_quota": True,
            }
            trashed.append(entry_tr)
            still_using_quota.append({**base_entry, "quota_state": "in_source_trash"})
        elif tstate in {"uncertain_reconcile", "trash_intent", "unknown_404"} or it.checkpoint in {"uncertain_reconcile", "trash_intent"}:
            unknown.append(
                {
                    **base_entry,
                    "state": tstate or it.checkpoint,
                    "reason": tev.get("reason") or tev.get("error") or "uncertain_reconcile",
                    "eligible_for_permanent_delete": False,
                }
            )
        elif tstate in {"restricted", "reconciled_external_trash"}:
            restricted.append(
                {
                    **base_entry,
                    "reason": tev.get("reason") or tstate,
                    "eligible_for_permanent_delete": False,
                }
            )
            still_using_quota.append({**base_entry, "quota_state": "restricted_on_source"})
        else:
            imeta = dict(it.meta_json or {})
            if imeta.get("can_trash") is False:
                restricted.append(
                    {
                        **base_entry,
                        "reason": "cannot_trash_capability",
                        "eligible_for_permanent_delete": False,
                    }
                )
                still_using_quota.append({**base_entry, "quota_state": "restricted_on_source"})
                continue

            if tev.get("reason"):
                reason = str(tev["reason"])
            elif it.state == "cancelled":
                reason = "excluded_before_cutover"
            elif it.state != "done":
                reason = f"not_migrated_{it.state}"
            elif it.target_origin == "metadata_only":
                reason = "converted_to_remote_only_or_metadata_only"
            elif imeta.get("forbid_source_cleanup"):
                reason = "shared_weight_or_cleanup_forbidden"
            elif not it.cleanup_eligible:
                reason = "not_cleanup_eligible"
            else:
                reason = "retained_on_source"

            retained.append({**base_entry, "reason": reason})
            if it.target_origin != "metadata_only" or sz > 0:
                still_using_quota.append({**base_entry, "quota_state": "active_on_source", "reason": reason})

    # Include superseded plaintexts & unreadable retained source items recorded in scope/finalization
    for sp in list(fin.get("superseded_plaintexts") or init_scope.get("superseded_plaintexts") or []):
        if isinstance(sp, dict):
            fid = str(sp.get("file_id") or sp.get("id") or "")
            if fid and fid not in seen_old_ids:
                seen_old_ids.add(fid)
                sz = int(sp.get("size") or 0)
                entry_sp = {
                    "item_id": None,
                    "old_file_id": fid,
                    "new_file_id": None,
                    "bucket": sp.get("category") or "native_workspace",
                    "label": sp.get("relpath") or sp.get("name") or fid,
                    "size": sz,
                    "quota_bytes": sz,
                    "target_origin": None,
                    "reason": "superseded_plaintext_requires_separate_governance",
                }
                retained.append(entry_sp)
                still_using_quota.append({**entry_sp, "quota_state": "superseded_plaintext_on_source"})

    for ur in list(fin.get("retained_unreadable") or init_scope.get("retained_unreadable") or []):
        if isinstance(ur, dict):
            fid = str(ur.get("file_id") or ur.get("id") or "")
            if fid and fid not in seen_old_ids:
                seen_old_ids.add(fid)
                sz = int(ur.get("size") or 0)
                entry_ur = {
                    "item_id": None,
                    "old_file_id": fid,
                    "new_file_id": None,
                    "bucket": ur.get("category") or "unreadable",
                    "label": ur.get("relpath") or ur.get("name") or fid,
                    "size": sz,
                    "quota_bytes": sz,
                    "target_origin": None,
                    "reason": str(ur.get("reason") or "unreadable_or_missing_key"),
                }
                retained.append(entry_ur)
                still_using_quota.append({**entry_ur, "quota_state": "unreadable_retained_on_source"})

    return {
        "job_id": job_id,
        "job_state": job_state,
        "source_account_id": src_acct,
        "target_account_id": dst_acct,
        "generated_at": utc_isoformat(utcnow()),
        "counts": {
            "trashed": len(trashed),
            "still_using_quota": len(still_using_quota),
            "permanently_deleted": len(permanently_deleted),
            "retained": len(retained),
            "restricted": len(restricted),
            "unknown": len(unknown),
        },
        "bytes": {
            "trashed_bytes": sum(int(x["size"]) for x in trashed),
            "still_using_quota_bytes": sum(int(x["quota_bytes"]) for x in still_using_quota),
            "permanently_deleted_bytes": sum(int(x["size"]) for x in permanently_deleted),
            "retained_bytes": sum(int(x["size"]) for x in retained),
            "restricted_bytes": sum(int(x["size"]) for x in restricted),
            "unknown_bytes": sum(int(x["size"]) for x in unknown),
        },
        "trashed": trashed,
        "still_using_quota": still_using_quota,
        "permanently_deleted": permanently_deleted,
        "retained": retained,
        "restricted": restricted,
        "unknown": unknown,
        "trash_auto_delete_notice": TRASH_AUTO_DELETE_NOTICE,
        "restore_warning_notice": RESTORE_NON_REBIND_NOTICE,
    }


def preview_source_trash_cleanup(
    repo: Repository,
    owner_id: str,
    job_id: str,
    *,
    source_storage: DriveStorage | None = None,
    target_storage: DriveStorage | None = None,
    vault: DriveVaultStore | None = None,
    ttl_seconds: int | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Generate a strictly-bound ``source_trash_cleanup`` preview after verified acceptance (§6.4, §7.2)."""
    from .drive_account_migration import (
        DEFAULT_PREVIEW_TTL_SECONDS,
        _parse_int_or_none,
        _sha256_json,
        require_migration_capability,
        sweep_expired_migration_previews,
        verify_physical_identity_unchanged,
    )
    from .drive_encryption_migration import _drive_content_revision_drifted

    require_migration_capability("source_trash_enabled")
    store = repo.store
    current = now or utcnow()
    eff_ttl = DEFAULT_PREVIEW_TTL_SECONDS if ttl_seconds is None else int(ttl_seconds)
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
        if job.cutover_committed_at is None:
            raise APIError("INVALID_JOB_STATE", "迁移作业尚未完成切流提交，禁止生成源端回收预演", 409)
        if (job.validation_json or {}).get("passed") is not True or not (job.finalization_json or {}).get("accepted_at"):
            raise APIError("VALIDATION_NOT_PASSED", "目标盘尚未完成验收确认，禁止生成源端回收预演", 409)

        opts = dict(job.options_json or {})
        fin = dict(job.finalization_json or {})
        eff_disp = str(fin.get("source_disposition_effective") or opts.get("source_disposition") or "keep")
        if eff_disp != "trash_after_verify":
            raise APIError(
                "SOURCE_DISPOSITION_KEEP",
                "当前迁移作业源端策略为保留（keep）或已放弃回收，不生成源端回收预演",
                409,
            )
        if job.state not in {"awaiting_cleanup", "completed_with_errors"}:
            raise APIError(
                "INVALID_JOB_STATE",
                f"当前作业状态（{job.state}）不允许发起源端回收预演",
                409,
            )

        src_acct = str(job.source_account_id)
        dst_acct = str(job.target_account_id)
        subdir = str(job.subdir or native_drive_subdir())
        src_identity = dict(job.source_identity_json or {})
        dst_identity = dict(job.target_identity_json or {})
        job_state = str(job.state)
        job_version = int(job.version or 0)
        items = list(
            session.scalars(
                select(DriveAccountMigrationItemRow)
                .where(DriveAccountMigrationItemRow.job_id == job_id)
                .order_by(DriveAccountMigrationItemRow.created_at.asc(), DriveAccountMigrationItemRow.id.asc())
            ).all()
        )
        committed_old_ids = _committed_old_file_ids_for_job(job, items)

    # Check active workloads & concurrency guards on both scopes (§6.4.1)
    assert_cleanup_workloads_idle(
        repo,
        owner_id,
        source_account_id=src_acct,
        target_account_id=dst_acct,
        subdir=subdir,
        allow_job_id=job_id,
    )

    owns_src = source_storage is None
    owns_dst = target_storage is None
    src_drive = source_storage or DriveStorage.for_physical_account(repo, owner_id, src_acct)
    dst_drive = target_storage or DriveStorage.for_physical_account(repo, owner_id, dst_acct)
    vstore = vault or DriveVaultStore()

    try:
        if str(getattr(src_drive, "account_id", "")) != src_acct:
            raise APIError("PHYSICAL_ACCOUNT_CHANGED", "源物理存储客户端账号绑定不匹配", 409)
        if str(getattr(dst_drive, "account_id", "")) != dst_acct:
            raise APIError("PHYSICAL_ACCOUNT_CHANGED", "目标物理存储客户端账号绑定不匹配", 409)
        verify_physical_identity_unchanged(src_drive, src_identity)
        verify_physical_identity_unchanged(dst_drive, dst_identity)

        eligible_items: list[dict[str, Any]] = []
        retained_items: list[dict[str, Any]] = []
        restricted_items: list[dict[str, Any]] = []
        unknown_items: list[dict[str, Any]] = []
        already_trashed_items: list[dict[str, Any]] = []

        for it in items:
            old_fid = str(it.old_file_id)
            tev = dict(it.trash_evidence_json or {})
            tstate = str(tev.get("state") or "")
            imeta = dict(it.meta_json or {})

            # Already trashed or permanently deleted by this job
            if tstate in {"source_trashed", "permanently_deleted"} or it.checkpoint == "source_trashed":
                already_trashed_items.append(
                    {
                        "item_id": it.id,
                        "old_file_id": old_fid,
                        "new_file_id": it.new_file_id,
                        "state": tstate or "source_trashed",
                    }
                )
                continue

            # Uncertain items MUST NOT be cleaned or re-queued without reconciliation (§6.4.3, T12)!
            if tstate in {"uncertain_reconcile", "trash_intent", "unknown_404"} or it.checkpoint in {"uncertain_reconcile", "trash_intent"}:
                unknown_items.append(
                    {
                        "item_id": it.id,
                        "old_file_id": old_fid,
                        "new_file_id": it.new_file_id,
                        "reason": tev.get("reason") or "uncertain_reconcile_requires_reconcile",
                    }
                )
                continue

            # If previously trashed by job and later restored by user, forbid reusing old authorization (§6.4.3, T12)
            if tev.get("trashed_by_job") is True or tstate == "reconciled_external_trash":
                restricted_items.append(
                    {
                        "item_id": it.id,
                        "old_file_id": old_fid,
                        "new_file_id": it.new_file_id,
                        "reason": "previous_trash_consumed_or_external_trash",
                    }
                )
                continue

            # Ceiling check: must be committed, done, physical copy/reuse, and cleanup_eligible
            if (
                old_fid not in committed_old_ids
                or it.state != "done"
                or not it.cleanup_eligible
                or it.target_origin == "metadata_only"
                or not it.new_file_id
                or it.new_file_id == old_fid
                or bool(imeta.get("forbid_source_cleanup"))
            ):
                retained_items.append(
                    {
                        "item_id": it.id,
                        "old_file_id": old_fid,
                        "new_file_id": it.new_file_id,
                        "bucket": it.bucket,
                        "reason": (
                            "converted_to_remote_only_or_metadata_only"
                            if it.target_origin == "metadata_only"
                            else (
                                "shared_weight_or_cleanup_forbidden"
                                if imeta.get("forbid_source_cleanup")
                                else "excluded_or_not_eligible"
                            )
                        ),
                    }
                )
                continue

            # Check remaining business references on A
            with store.db_lock(), store.Session() as session:
                has_ref, ref_reason = _has_remaining_source_reference_in_session(
                    session,
                    owner_id,
                    source_account_id=src_acct,
                    subdir=subdir,
                    item=it,
                )
            if has_ref:
                retained_items.append(
                    {
                        "item_id": it.id,
                        "old_file_id": old_fid,
                        "new_file_id": it.new_file_id,
                        "bucket": it.bucket,
                        "reason": ref_reason or "still_referenced_on_source",
                    }
                )
                continue

            # Verify Target B copy is STILL safe before allowing Source A to be trashed (§6.4.2, T12)!
            b_safe, b_reason = verify_target_copy_safe_for_source_cleanup(
                store,
                owner_id,
                job=job,
                item=it,
                target_drive=dst_drive,
                vault_store=vstore,
            )
            if not b_safe:
                retained_items.append(
                    {
                        "item_id": it.id,
                        "old_file_id": old_fid,
                        "new_file_id": it.new_file_id,
                        "bucket": it.bucket,
                        "reason": b_reason or "target_copy_unsafe",
                    }
                )
                continue

            # Verify Source A original file metadata
            st_kind, _, meta_a, err_msg = _fetch_file_meta_safe(src_drive, old_fid)
            if st_kind == "not_found":
                unknown_items.append(
                    {
                        "item_id": it.id,
                        "old_file_id": old_fid,
                        "new_file_id": it.new_file_id,
                        "reason": "source_404_not_assumed_deleted",
                    }
                )
                continue
            if st_kind != "ok" or meta_a is None:
                unknown_items.append(
                    {
                        "item_id": it.id,
                        "old_file_id": old_fid,
                        "new_file_id": it.new_file_id,
                        "reason": err_msg or "source_unreachable",
                    }
                )
                continue

            mime_a = str(meta_a.get("mimeType") or "")
            if mime_a == FOLDER_MIME or mime_a.startswith("application/vnd.google-apps."):
                restricted_items.append(
                    {
                        "item_id": it.id,
                        "old_file_id": old_fid,
                        "new_file_id": it.new_file_id,
                        "reason": "folder_or_google_doc_forbidden",
                    }
                )
                continue
            if meta_a.get("trashed") is True:
                restricted_items.append(
                    {
                        "item_id": it.id,
                        "old_file_id": old_fid,
                        "new_file_id": it.new_file_id,
                        "reason": "already_trashed_externally",
                    }
                )
                continue
            if meta_a.get("ownedByMe") is False or meta_a.get("driveId"):
                restricted_items.append(
                    {
                        "item_id": it.id,
                        "old_file_id": old_fid,
                        "new_file_id": it.new_file_id,
                        "reason": "not_owned_or_shared_drive",
                    }
                )
                continue
            if (meta_a.get("capabilities") or {}).get("canTrash", True) is False:
                restricted_items.append(
                    {
                        "item_id": it.id,
                        "old_file_id": old_fid,
                        "new_file_id": it.new_file_id,
                        "reason": "cannot_trash",
                    }
                )
                continue
            if it.source_parent_id and it.source_parent_id not in (meta_a.get("parents") or []):
                retained_items.append(
                    {
                        "item_id": it.id,
                        "old_file_id": old_fid,
                        "new_file_id": it.new_file_id,
                        "bucket": it.bucket,
                        "reason": "source_parent_changed",
                    }
                )
                continue
            if it.source_size is not None and _parse_int_or_none(meta_a.get("size")) != int(it.source_size):
                retained_items.append(
                    {
                        "item_id": it.id,
                        "old_file_id": old_fid,
                        "new_file_id": it.new_file_id,
                        "bucket": it.bucket,
                        "reason": "source_modified",
                    }
                )
                continue
            if _drive_content_revision_drifted(it.source_version, it.source_revision, meta_a):
                retained_items.append(
                    {
                        "item_id": it.id,
                        "old_file_id": old_fid,
                        "new_file_id": it.new_file_id,
                        "bucket": it.bucket,
                        "reason": "source_modified",
                    }
                )
                continue
            act_sha_a = str(meta_a.get("sha256Checksum") or "").strip().lower()
            if it.source_digest and act_sha_a and act_sha_a != str(it.source_digest).lower():
                retained_items.append(
                    {
                        "item_id": it.id,
                        "old_file_id": old_fid,
                        "new_file_id": it.new_file_id,
                        "bucket": it.bucket,
                        "reason": "source_modified",
                    }
                )
                continue
            expected_src_md5 = str(imeta.get("md5") or "").strip().lower()
            act_md5_a = str(meta_a.get("md5Checksum") or "").strip().lower()
            if expected_src_md5 and act_md5_a and act_md5_a != expected_src_md5:
                retained_items.append(
                    {
                        "item_id": it.id,
                        "old_file_id": old_fid,
                        "new_file_id": it.new_file_id,
                        "bucket": it.bucket,
                        "reason": "source_modified",
                    }
                )
                continue

            sz_a = _parse_int_or_none(meta_a.get("size")) or int(it.source_size or 0)
            qsz_a = _parse_int_or_none(meta_a.get("quotaBytesUsed")) or sz_a
            eligible_items.append(
                {
                    "item_id": it.id,
                    "old_file_id": old_fid,
                    "new_file_id": it.new_file_id,
                    "bucket": it.bucket,
                    "label": it.source_relpath or it.source_name or old_fid,
                    "source_parent_id": it.source_parent_id,
                    "size": sz_a,
                    "quota_bytes": qsz_a,
                    "version": str(meta_a.get("version") or "") or it.source_version,
                    "revision": str(meta_a.get("headRevisionId") or "") or it.source_revision,
                    "sha256": act_sha_a or it.source_digest,
                    "md5": act_md5_a or expected_src_md5 or None,
                }
            )

        src_pid = str(src_identity.get("permission_id") or "")
        src_root_id = str((src_identity.get("verified_folders") or {}).get("owner_folder_id") or "")
        scope_payload = {
            "action": "source_trash",
            "owner_id": owner_id,
            "job_id": job_id,
            "job_state": job_state,
            "job_version": job_version,
            "source_account_id": src_acct,
            "source_permission_id": src_pid,
            "source_owner_folder_id": src_root_id,
            "target_account_id": dst_acct,
            "eligible_items": eligible_items,
        }
        snapshot_digest = _sha256_json(scope_payload)
        preview_id = f"migsprev-{uuid.uuid4().hex[:24]}"
        expires_at = current + timedelta(seconds=max(60, eff_ttl))
        eligible_bytes = sum(int(e["size"]) for e in eligible_items)

        report_payload = {
            "eligible_count": len(eligible_items),
            "eligible_bytes": eligible_bytes,
            "retained_count": len(retained_items),
            "restricted_count": len(restricted_items),
            "unknown_count": len(unknown_items),
            "already_trashed_count": len(already_trashed_items),
            "retained_items": retained_items,
            "restricted_items": restricted_items,
            "unknown_items": unknown_items,
            "already_trashed_items": already_trashed_items,
        }

        with store.db_lock(), store.Session.begin() as session:
            store.begin_immediate(session)
            session.add(
                DriveAccountMigrationPreviewRow(
                    id=preview_id,
                    owner_id=owner_id,
                    kind="source_trash_cleanup",
                    job_id=job_id,
                    expires_at=expires_at,
                    consumed_at=None,
                    snapshot_digest=snapshot_digest,
                    scope_json=scope_payload,
                    options_json={"action": "source_trash"},
                    report_json=report_payload,
                    state="ready",
                    created_at=current,
                    updated_at=current,
                )
            )

        return {
            "preview_id": preview_id,
            "job_id": job_id,
            "action": "source_trash",
            "source_account_id": src_acct,
            "target_account_id": dst_acct,
            "expires_at": utc_isoformat(expires_at),
            "snapshot_digest": snapshot_digest,
            "eligible_count": len(eligible_items),
            "eligible_bytes": eligible_bytes,
            "eligible_items": eligible_items,
            "retained_items": retained_items,
            "restricted_items": restricted_items,
            "unknown_items": unknown_items,
            "already_trashed_items": already_trashed_items,
            "trash_auto_delete_notice": TRASH_AUTO_DELETE_NOTICE,
            "restore_warning_notice": RESTORE_NON_REBIND_NOTICE,
        }
    finally:
        if owns_src and getattr(src_drive, "_owns_client", False):
            src_drive.client.close()
        if owns_dst and getattr(dst_drive, "_owns_client", False):
            dst_drive.client.close()


def execute_source_trash_cleanup(
    repo: Repository,
    owner_id: str,
    job_id: str,
    *,
    preview_id: str,
    confirmed: bool,
    idempotency_key: str,
    selected_file_ids: list[str] | None = None,
    expected_version: int | None = None,
    source_storage: DriveStorage | None = None,
    target_storage: DriveStorage | None = None,
    vault: DriveVaultStore | None = None,
    fault_hook: Callable[[str, dict[str, Any]], None] | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Consume a ``source_trash_cleanup`` preview and move confirmed Source A items to A's Trash (§6.4, §7.2, T12)."""
    from .drive_account_migration import (
        DEFAULT_LEASE_TTL_SECONDS,
        _as_utc,
        _parse_int_or_none,
        _sha256_json,
        acquire_migration_guard_in_tx,
        public_migration_job,
        release_migration_guard_in_tx,
        require_migration_capability,
        verify_physical_identity_unchanged,
    )
    from .drive_account_migration_controls import (
        _assert_expected_version,
        _check_existing_command_in_tx,
        _require_idempotency_key,
    )
    from .drive_account_migration_upload import _AccountMigrationLeaseContext
    from .drive_encryption_migration import _drive_content_revision_drifted

    require_migration_capability("source_trash_enabled")
    if confirmed is not True:
        raise APIError("CONFIRMATION_REQUIRED", "执行源盘回收必须显式确认 confirmed=true", 422)
    pid = str(preview_id or "").strip()
    if not pid:
        raise APIError("VALIDATION_ERROR", "preview_id 不能为空", 422)
    idem = _require_idempotency_key(idempotency_key, "执行源盘回收")

    store = repo.store
    current = now or utcnow()
    req_payload = {
        "action": "source_trash",
        "job_id": job_id,
        "preview_id": pid,
        "selected_file_ids": sorted(set(selected_file_ids)) if isinstance(selected_file_ids, list) else None,
        "expected_version": expected_version,
    }
    req_hash = _sha256_json(req_payload)

    # 1. Check idempotency ledger BEFORE checking preview expiry (§7.2)
    with store.db_lock(), store.Session() as pre_sess:
        existing_cmd = _check_existing_command_in_tx(
            pre_sess, owner_id=owner_id, idempotency_key=idem, request_hash=req_hash
        )
        if existing_cmd is not None:
            return existing_cmd
        j_pre = pre_sess.scalar(
            select(DriveAccountMigrationJobRow).where(
                DriveAccountMigrationJobRow.id == job_id,
                DriveAccountMigrationJobRow.owner_id == owner_id,
            )
        )
        if j_pre is None:
            raise APIError("NOT_FOUND", "迁移作业不存在", 404)
        src_acct_pre = str(j_pre.source_account_id)
        dst_acct_pre = str(j_pre.target_account_id)
        subdir_pre = str(j_pre.subdir or native_drive_subdir())

    # 2. Verify active workloads idle before taking write guard (§6.4.1)
    assert_cleanup_workloads_idle(
        repo,
        owner_id,
        source_account_id=src_acct_pre,
        target_account_id=dst_acct_pre,
        subdir=subdir_pre,
        allow_job_id=job_id,
    )

    ws_lock_id = native.acquire_workspace_write_lock(
        repo,
        owner_id,
        reason=f"drive_account_migration:{job_id}",
    )

    try:
        lease_token = f"migtrash-{uuid.uuid4().hex}"
        with store.db_lock(), store.Session.begin() as session:
            store.begin_immediate(session)
            replayed = _check_existing_command_in_tx(
                session, owner_id=owner_id, idempotency_key=idem, request_hash=req_hash
            )
            if replayed is not None:
                return replayed

            prow = session.scalar(
                select(DriveAccountMigrationPreviewRow)
                .where(
                    DriveAccountMigrationPreviewRow.id == pid,
                    DriveAccountMigrationPreviewRow.owner_id == owner_id,
                )
                .with_for_update()
            )
            if prow is None:
                raise APIError("PREVIEW_NOT_FOUND", "源端回收预演快照不存在或不属于当前用户", 404)
            if prow.kind != "source_trash_cleanup" or prow.job_id != job_id:
                raise APIError("PREVIEW_KIND_MISMATCH", "清理预演与当前迁移作业或源端回收动作不匹配", 409)
            if prow.consumed_at is not None or prow.state == "consumed":
                raise APIError("PREVIEW_ALREADY_CONSUMED", "该源端回收预演已被消费，请重新发起预演", 409)
            exp_dt = _as_utc(prow.expires_at)
            if exp_dt is None or exp_dt <= current or prow.state == "expired":
                prow.state = "expired"
                prow.updated_at = current
                raise APIError("PREVIEW_EXPIRED", "源端回收预演已过期，请重新执行预演", 409)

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
            if job.cutover_committed_at is None or job.state not in {"awaiting_cleanup", "completed_with_errors"}:
                raise APIError(
                    "INVALID_JOB_STATE",
                    f"当前作业状态（{job.state}）不允许执行源端回收",
                    409,
                )

            scope_doc = dict(prow.scope_json or {})
            eligible_list = list(scope_doc.get("eligible_items") or [])
            eligible_by_fid = {str(e["old_file_id"]): e for e in eligible_list if e.get("old_file_id")}

            if selected_file_ids is not None:
                cleaned_sel = [str(fid).strip() for fid in selected_file_ids if str(fid).strip()]
                outside = [fid for fid in cleaned_sel if fid not in eligible_by_fid]
                if outside:
                    raise APIError(
                        "TRASH_SCOPE_RESTRICTED",
                        f"所选文件超出源端回收预演候选范围，严禁扩大清理范围：{', '.join(outside[:5])}",
                        409,
                    )
                chosen_entries = [eligible_by_fid[fid] for fid in dict.fromkeys(cleaned_sel)]
                unselected_fids = [fid for fid in eligible_by_fid if fid not in set(cleaned_sel)]
            else:
                chosen_entries = eligible_list
                unselected_fids = []

            # Consume preview & acquire persistent migration guard + lease
            prow.consumed_at = current
            prow.state = "consumed"
            prow.updated_at = current

            guard = session.get(DriveAccountMigrationGuardRow, owner_id)
            if guard is None:
                acquire_migration_guard_in_tx(
                    session,
                    owner_id=owner_id,
                    job_id=job_id,
                    source_account_id=str(job.source_account_id),
                    target_account_id=str(job.target_account_id),
                    subdir=str(job.subdir),
                    guard_phase="active",
                    now=current,
                )
            elif guard.job_id == job_id:
                guard.guard_phase = "active"
                guard.version = int(guard.version or 0) + 1
                guard.updated_at = current
            else:
                raise APIError("MIGRATION_ALREADY_ACTIVE", "存在其他迁移作业占位，已中止源端回收", 409)

            new_epoch = int(job.lease_epoch or 0) + 1
            job.state = "trashing_source"
            job.lease_epoch = new_epoch
            job.lease_token = lease_token
            job.lease_until = current + timedelta(seconds=DEFAULT_LEASE_TTL_SECONDS)
            job.progress_json = {**(job.progress_json or {}), "stage": "trashing_source"}
            job.version = int(job.version or 0) + 1
            job.updated_at = current

            # Mark explicitly unselected preview items as user_retained
            if unselected_fids:
                unsel_rows = session.scalars(
                    select(DriveAccountMigrationItemRow).where(
                        DriveAccountMigrationItemRow.job_id == job_id,
                        DriveAccountMigrationItemRow.old_file_id.in_(unselected_fids),
                    )
                ).all()
                for urow in unsel_rows:
                    if not urow.trash_evidence_json:
                        urow.trash_evidence_json = {"state": "retained", "reason": "user_unselected_in_cleanup"}
                        urow.updated_at = current

            src_acct = str(job.source_account_id)
            dst_acct = str(job.target_account_id)
            subdir = str(job.subdir or native_drive_subdir())
            src_identity = dict(job.source_identity_json or {})
            dst_identity = dict(job.target_identity_json or {})

        lease_ctx = _AccountMigrationLeaseContext(
            repo,
            owner_id,
            job_id,
            lease_epoch=new_epoch,
            lease_token=lease_token,
            workspace_lock_id=ws_lock_id,
            lease_ttl_seconds=DEFAULT_LEASE_TTL_SECONDS,
            allowed_states=("trashing_source",),
        )

        owns_src = source_storage is None
        owns_dst = target_storage is None
        src_drive = source_storage or DriveStorage.for_physical_account(repo, owner_id, src_acct)
        dst_drive = target_storage or DriveStorage.for_physical_account(repo, owner_id, dst_acct)
        vstore = vault or DriveVaultStore()

        trashed_ids: list[str] = []
        retained_skipped: list[dict[str, Any]] = []
        restricted_skipped: list[dict[str, Any]] = []
        uncertain_ids: list[dict[str, Any]] = []

        try:
            if str(getattr(src_drive, "account_id", "")) != src_acct:
                raise APIError("PHYSICAL_ACCOUNT_CHANGED", "源物理存储客户端账号绑定不匹配", 409)
            if str(getattr(dst_drive, "account_id", "")) != dst_acct:
                raise APIError("PHYSICAL_ACCOUNT_CHANGED", "目标物理存储客户端账号绑定不匹配", 409)
            verify_physical_identity_unchanged(src_drive, src_identity)
            verify_physical_identity_unchanged(dst_drive, dst_identity)
            src_pid = str(src_identity.get("permission_id") or "")

            for entry in chosen_entries:
                lease_ctx.assert_alive_and_renew()
                old_fid = str(entry["old_file_id"])
                item_id = str(entry["item_id"])

                with store.db_lock(), store.Session() as session:
                    it_row = session.get(DriveAccountMigrationItemRow, item_id)
                    job_snap = session.get(DriveAccountMigrationJobRow, job_id)
                    if it_row is None or job_snap is None:
                        continue
                    has_ref, ref_reason = _has_remaining_source_reference_in_session(
                        session,
                        owner_id,
                        source_account_id=src_acct,
                        subdir=subdir,
                        item=it_row,
                    )

                if has_ref:
                    reason = ref_reason or "still_referenced_on_source"
                    retained_skipped.append({"old_file_id": old_fid, "reason": reason})
                    _persist_item_trash_state(
                        store, lease_ctx, item_id, checkpoint="published", evidence={"state": "retained", "reason": reason}
                    )
                    continue

                # Re-verify Target B copy safety right before trashing A (§6.4.2, T12)!
                b_safe, b_reason = verify_target_copy_safe_for_source_cleanup(
                    store,
                    owner_id,
                    job=job_snap,
                    item=it_row,
                    target_drive=dst_drive,
                    vault_store=vstore,
                )
                if not b_safe:
                    reason = b_reason or "target_copy_unsafe"
                    retained_skipped.append({"old_file_id": old_fid, "reason": reason})
                    _persist_item_trash_state(
                        store, lease_ctx, item_id, checkpoint="published", evidence={"state": "retained", "reason": reason}
                    )
                    continue

                # Re-verify Source A live file metadata right before trashing
                st_kind, _, meta_a, err_msg = _fetch_file_meta_safe(src_drive, old_fid)
                if st_kind == "not_found":
                    # NEVER treat 404 as trash/delete success (§6.4.3)!
                    uncertain_ids.append({"old_file_id": old_fid, "reason": "source_404_not_assumed_deleted"})
                    _persist_item_trash_state(
                        store,
                        lease_ctx,
                        item_id,
                        checkpoint="uncertain_reconcile",
                        evidence={
                            "state": "unknown_404",
                            "reason": "source_404_not_assumed_deleted",
                            "eligible_for_permanent_delete": False,
                            "updated_at": utc_isoformat(utcnow()),
                        },
                    )
                    continue
                if st_kind != "ok" or meta_a is None:
                    uncertain_ids.append({"old_file_id": old_fid, "reason": err_msg or "precheck_uncertain"})
                    _persist_item_trash_state(
                        store,
                        lease_ctx,
                        item_id,
                        checkpoint="uncertain_reconcile",
                        evidence={
                            "state": "uncertain_reconcile",
                            "reason": err_msg or "precheck_uncertain",
                            "eligible_for_permanent_delete": False,
                            "updated_at": utc_isoformat(utcnow()),
                        },
                    )
                    continue

                if meta_a.get("trashed") is True:
                    restricted_skipped.append({"old_file_id": old_fid, "reason": "already_trashed_externally"})
                    _persist_item_trash_state(
                        store,
                        lease_ctx,
                        item_id,
                        checkpoint="published",
                        evidence={
                            "state": "restricted",
                            "reason": "already_trashed_externally",
                            "eligible_for_permanent_delete": False,
                        },
                    )
                    continue
                if meta_a.get("ownedByMe") is False or meta_a.get("driveId") or (meta_a.get("capabilities") or {}).get("canTrash", True) is False:
                    restricted_skipped.append({"old_file_id": old_fid, "reason": "cannot_trash_or_not_owned"})
                    _persist_item_trash_state(
                        store,
                        lease_ctx,
                        item_id,
                        checkpoint="published",
                        evidence={
                            "state": "restricted",
                            "reason": "cannot_trash_or_not_owned",
                            "eligible_for_permanent_delete": False,
                        },
                    )
                    continue
                if entry.get("source_parent_id") and entry["source_parent_id"] not in (meta_a.get("parents") or []):
                    retained_skipped.append({"old_file_id": old_fid, "reason": "source_parent_changed"})
                    _persist_item_trash_state(
                        store,
                        lease_ctx,
                        item_id,
                        checkpoint="published",
                        evidence={"state": "retained", "reason": "source_parent_changed"},
                    )
                    continue
                if _parse_int_or_none(meta_a.get("size")) != int(entry.get("size") or 0) or _drive_content_revision_drifted(
                    entry.get("version"), entry.get("revision"), meta_a
                ):
                    retained_skipped.append({"old_file_id": old_fid, "reason": "source_modified_after_preview"})
                    _persist_item_trash_state(
                        store,
                        lease_ctx,
                        item_id,
                        checkpoint="published",
                        evidence={"state": "retained", "reason": "source_modified_after_preview"},
                    )
                    continue
                act_sha_a = str(meta_a.get("sha256Checksum") or "").strip().lower()
                if entry.get("sha256") and act_sha_a and act_sha_a != str(entry["sha256"]).lower():
                    retained_skipped.append({"old_file_id": old_fid, "reason": "source_modified_after_preview"})
                    _persist_item_trash_state(
                        store,
                        lease_ctx,
                        item_id,
                        checkpoint="published",
                        evidence={"state": "retained", "reason": "source_modified_after_preview"},
                    )
                    continue

                # Persist trash_intent + single-use receipt token BEFORE calling Drive PATCH (§6.2, §6.4.2)
                receipt_token = f"{job_id[:20]}:{uuid.uuid4().hex[:12]}"
                pre_ver = str(meta_a.get("version") or entry.get("version") or "")
                intent_doc = {
                    "state": "trash_intent",
                    "job_id": job_id,
                    "preview_id": pid,
                    "source_account_id": src_acct,
                    "source_permission_id": src_pid,
                    "source_parent_id": entry.get("source_parent_id"),
                    "pre_trash_version": pre_ver,
                    "pre_trash_revision": str(meta_a.get("headRevisionId") or entry.get("revision") or ""),
                    "receipt_token": receipt_token,
                    "size": int(entry.get("size") or 0),
                    "quota_bytes": int(entry.get("quota_bytes") or entry.get("size") or 0),
                    "sha256": entry.get("sha256"),
                    "intent_at": utc_isoformat(utcnow()),
                    "eligible_for_permanent_delete": False,
                }
                _persist_item_trash_state(
                    store,
                    lease_ctx,
                    item_id,
                    checkpoint="trash_intent",
                    evidence=intent_doc,
                )

                if fault_hook is not None:
                    fault_hook("before_source_trash_patch", {"item_id": item_id, "old_file_id": old_fid})

                try:
                    resp = src_drive._request(
                        "PATCH",
                        f"{src_drive.base_url}/files/{quote(old_fid, safe='')}",
                        params={"fields": "id,trashed,explicitlyTrashed,trashedTime,version,headRevisionId,size,quotaBytesUsed,capabilities,appProperties"},
                        json_body={
                            "trashed": True,
                            "appProperties": {MIGRATION_TRASH_RECEIPT_PROP: receipt_token},
                        },
                        retryable=False,
                    )
                    if fault_hook is not None:
                        fault_hook("after_source_trash_patch", {"item_id": item_id, "old_file_id": old_fid})
                except Exception as exc:
                    uncertain_ids.append({"old_file_id": old_fid, "reason": f"transport_timeout_or_lost_response:{str(exc)[:100]}"})
                    _persist_item_trash_state(
                        store,
                        lease_ctx,
                        item_id,
                        checkpoint="uncertain_reconcile",
                        evidence={
                            **intent_doc,
                            "state": "uncertain_reconcile",
                            "reason": "transport_timeout_or_lost_response",
                            "error": str(exc)[:160],
                            "eligible_for_permanent_delete": False,
                            "updated_at": utc_isoformat(utcnow()),
                        },
                    )
                    continue

                if resp.status_code == 404:
                    # NEVER treat 404 as trash/delete success (§6.4.3)!
                    uncertain_ids.append({"old_file_id": old_fid, "reason": "404_on_trash_not_assumed_deleted"})
                    _persist_item_trash_state(
                        store,
                        lease_ctx,
                        item_id,
                        checkpoint="uncertain_reconcile",
                        evidence={
                            **intent_doc,
                            "state": "unknown_404",
                            "reason": "404_on_trash_not_assumed_deleted",
                            "eligible_for_permanent_delete": False,
                            "updated_at": utc_isoformat(utcnow()),
                        },
                    )
                    continue

                if resp.status_code == 429 or resp.status_code >= 500:
                    uncertain_ids.append({"old_file_id": old_fid, "reason": f"http_{resp.status_code}_uncertain"})
                    _persist_item_trash_state(
                        store,
                        lease_ctx,
                        item_id,
                        checkpoint="uncertain_reconcile",
                        evidence={
                            **intent_doc,
                            "state": "uncertain_reconcile",
                            "reason": f"http_{resp.status_code}_uncertain",
                            "eligible_for_permanent_delete": False,
                            "updated_at": utc_isoformat(utcnow()),
                        },
                    )
                    continue

                if 200 <= resp.status_code < 300:
                    st_post, _, meta_post, post_err = _fetch_file_meta_safe(src_drive, old_fid)
                    if st_post != "ok" or meta_post is None or meta_post.get("trashed") is not True:
                        uncertain_ids.append({"old_file_id": old_fid, "reason": post_err or "postcheck_unconfirmed"})
                        _persist_item_trash_state(
                            store,
                            lease_ctx,
                            item_id,
                            checkpoint="uncertain_reconcile",
                            evidence={
                                **intent_doc,
                                "state": "uncertain_reconcile",
                                "reason": post_err or "postcheck_unconfirmed",
                                "eligible_for_permanent_delete": False,
                                "updated_at": utc_isoformat(utcnow()),
                            },
                        )
                        continue

                    explicitly_tr = bool(meta_post.get("explicitlyTrashed", True))
                    can_del = bool((meta_post.get("capabilities") or {}).get("canDelete", True))
                    trashed_doc = {
                        **intent_doc,
                        "state": "source_trashed",
                        "trashed_by_job": True,
                        "eligible_for_permanent_delete": bool(explicitly_tr and can_del),
                        "trashed_version": str(meta_post.get("version") or ""),
                        "trashed_revision": str(meta_post.get("headRevisionId") or intent_doc["pre_trash_revision"] or ""),
                        "trashed_time": str(meta_post.get("trashedTime") or ""),
                        "explicitly_trashed": explicitly_tr,
                        "can_delete": can_del,
                        "size": int(_parse_int_or_none(meta_post.get("size")) or intent_doc["size"]),
                        "quota_bytes": int(
                            _parse_int_or_none(meta_post.get("quotaBytesUsed"))
                            or _parse_int_or_none(meta_post.get("size"))
                            or intent_doc["quota_bytes"]
                        ),
                        "trashed_at": utc_isoformat(utcnow()),
                    }
                    _persist_item_trash_state(
                        store,
                        lease_ctx,
                        item_id,
                        checkpoint="source_trashed",
                        evidence=trashed_doc,
                    )
                    trashed_ids.append(old_fid)
                else:
                    restricted_skipped.append({"old_file_id": old_fid, "reason": f"http_{resp.status_code}"})
                    _persist_item_trash_state(
                        store,
                        lease_ctx,
                        item_id,
                        checkpoint="published",
                        evidence={
                            "state": "restricted",
                            "reason": f"http_{resp.status_code}",
                            "eligible_for_permanent_delete": False,
                        },
                    )
        finally:
            if owns_src and getattr(src_drive, "_owns_client", False):
                src_drive.client.close()
            if owns_dst and getattr(dst_drive, "_owns_client", False):
                dst_drive.client.close()

        # Invalidate Source A usage & gallery caches
        drive_usage.invalidate_drive_usage_cache(owner_id, src_acct, store=store)
        from . import native_outputs

        native_outputs.invalidate_native_outputs_cache(owner_id, store=store, account_id=src_acct, subdir=subdir)

        report = build_source_cleanup_report(store, owner_id, job_id)
        has_uncertain_or_errors = report["counts"]["unknown"] > 0
        final_job_state = "completed_with_errors" if has_uncertain_or_errors else "completed"
        report["job_state"] = final_job_state

        result_payload = {
            "job_id": job_id,
            "preview_id": pid,
            "action": "source_trash",
            "job_state": final_job_state,
            "source_account_id": src_acct,
            "target_account_id": dst_acct,
            "trashed_file_ids": trashed_ids,
            "trashed_count": len(trashed_ids),
            "retained_skipped": retained_skipped,
            "restricted_skipped": restricted_skipped,
            "uncertain_items": uncertain_ids,
            "report": report,
            "completed_at": utc_isoformat(utcnow()),
        }

        with store.db_lock(), store.Session.begin() as session:
            store.begin_immediate(session)
            job = session.get(DriveAccountMigrationJobRow, job_id, with_for_update=True)
            now_done = utcnow()
            if job is not None:
                job.state = final_job_state
                job.lease_token = None
                job.lease_until = None
                job.progress_json = {**(job.progress_json or {}), "stage": final_job_state}
                cleanup_summary_for_job = {
                    k: v for k, v in result_payload.items() if k not in {"job", "report"}
                }
                job.finalization_json = {
                    **(job.finalization_json or {}),
                    "source_preserved": len(trashed_ids) == 0,
                    "source_trash_cleanup": cleanup_summary_for_job,
                    "source_cleanup_report": report,
                }
                job.version = int(job.version or 0) + 1
                job.updated_at = now_done
                release_migration_guard_in_tx(session, owner_id=owner_id, job_id=job_id)
                result_payload["job"] = public_migration_job(job)

            try:
                session.add(
                    DriveAccountMigrationCommandRow(
                        id=uuid.uuid4().hex,
                        owner_id=owner_id,
                        idempotency_key=idem,
                        action="cleanup_source_trash",
                        request_hash=req_hash,
                        job_id=job_id,
                        state="completed",
                        result_json=result_payload,
                        created_at=now_done,
                        updated_at=now_done,
                    )
                )
                session.flush()
            except IntegrityError:
                pass

        return {**result_payload, "replayed": False}
    finally:
        with contextlib.suppress(Exception):
            native.release_workspace_write_lock(repo, owner_id, ws_lock_id)


def _persist_item_trash_state(
    store: Store,
    lease_ctx,
    item_id: str,
    *,
    checkpoint: str,
    evidence: dict[str, Any],
) -> None:
    with store.db_lock(), store.Session.begin() as session:
        store.begin_immediate(session)
        lease_ctx.assert_fenced_in_session(session, allowed_states=("trashing_source",))
        row = session.get(DriveAccountMigrationItemRow, item_id)
        if row is not None:
            row.checkpoint = checkpoint
            row.trash_evidence_json = evidence
            row.updated_at = utcnow()


def reconcile_source_trash_cleanup(
    repo: Repository,
    owner_id: str,
    job_id: str,
    *,
    source_storage: DriveStorage | None = None,
) -> dict[str, Any]:
    """Reconcile any ``trash_intent`` / ``uncertain_reconcile`` items of a migration job against physical Source A (§6.4.3, T12).

    Invariants:
    - NEVER issues any write (``PATCH`` / ``DELETE``); strictly read-only inspection of physical A!
    - HTTP ``404`` is NEVER treated as deletion or trash success -> settled as ``unknown_404`` and excluded from permanent delete.
    - Only items carrying our exact ``appProperties['cgs_mig_trash'] == receipt_token`` without subsequent version jumps
      are promoted to ``source_trashed``; externally trashed or ambiguous items are marked ``reconciled_external_trash``
      (``eligible_for_permanent_delete=False``)!
    """
    from .drive_account_migration import (
        _parse_int_or_none,
        public_migration_job,
        release_migration_guard_in_tx,
        verify_physical_identity_unchanged,
    )

    store = repo.store
    with store.db_lock(), store.Session() as session:
        job = session.scalar(
            select(DriveAccountMigrationJobRow).where(
                DriveAccountMigrationJobRow.id == job_id,
                DriveAccountMigrationJobRow.owner_id == owner_id,
            )
        )
        if job is None:
            raise APIError("NOT_FOUND", "迁移作业不存在", 404)
        src_acct = str(job.source_account_id)
        src_identity = dict(job.source_identity_json or {})
        items = list(
            session.scalars(
                select(DriveAccountMigrationItemRow).where(
                    DriveAccountMigrationItemRow.job_id == job_id,
                )
            ).all()
        )
        uncertain_rows = [
            it
            for it in items
            if it.checkpoint in {"trash_intent", "uncertain_reconcile"}
            or str((it.trash_evidence_json or {}).get("state") or "") in {"trash_intent", "uncertain_reconcile"}
        ]

    owns_src = source_storage is None
    src_drive = source_storage or DriveStorage.for_physical_account(repo, owner_id, src_acct)
    reconciled_trashed: list[str] = []
    reconciled_active: list[str] = []
    reconciled_external: list[str] = []
    still_unknown: list[str] = []

    try:
        if str(getattr(src_drive, "account_id", "")) != src_acct:
            raise APIError("PHYSICAL_ACCOUNT_CHANGED", "源物理存储客户端账号绑定不匹配", 409)
        if src_identity.get("permission_id"):
            verify_physical_identity_unchanged(src_drive, src_identity)

        for it in uncertain_rows:
            old_fid = str(it.old_file_id)
            tev = dict(it.trash_evidence_json or {})
            expected_token = str(tev.get("receipt_token") or "").strip()
            pre_ver = str(tev.get("pre_trash_version") or "").strip()

            st_kind, _, meta_a, err_msg = _fetch_file_meta_safe(src_drive, old_fid)
            now_it = utcnow()

            if st_kind == "not_found":
                # §6.4.3: NEVER treat 404 as deletion/trash success!
                new_ckpt = "uncertain_reconcile"
                new_ev = {
                    **tev,
                    "state": "unknown_404",
                    "reason": "404_not_assumed_deleted",
                    "eligible_for_permanent_delete": False,
                    "reconciled_at": utc_isoformat(now_it),
                }
                still_unknown.append(old_fid)
            elif st_kind != "ok" or meta_a is None:
                new_ckpt = "uncertain_reconcile"
                new_ev = {
                    **tev,
                    "state": "uncertain_reconcile",
                    "reason": err_msg or "drive_unreachable_on_reconcile",
                    "eligible_for_permanent_delete": False,
                    "reconciled_at": utc_isoformat(now_it),
                }
                still_unknown.append(old_fid)
            elif meta_a.get("trashed") is not True:
                # Confirmed NOT trashed on Drive
                new_ckpt = "published"
                new_ev = {
                    **tev,
                    "state": "retained",
                    "reason": "reconciled_still_active_on_source",
                    "trashed_by_job": False,
                    "eligible_for_permanent_delete": False,
                    "reconciled_at": utc_isoformat(now_it),
                }
                reconciled_active.append(old_fid)
            else:
                ap = meta_a.get("appProperties") if isinstance(meta_a.get("appProperties"), dict) else {}
                live_ver = str(meta_a.get("version") or "").strip()
                parent_ok = (not it.source_parent_id) or (it.source_parent_id in (meta_a.get("parents") or []))
                explicitly_tr = bool(meta_a.get("explicitlyTrashed", False))
                can_del = bool((meta_a.get("capabilities") or {}).get("canDelete", True))

                # Check receipt_token + monotonic single-step version (if numeric) so untrash+retrash is rejected!
                version_single_step_ok = True
                if pre_ver.isdigit() and live_ver.isdigit():
                    version_single_step_ok = int(live_ver) == int(pre_ver) + 1

                proven_by_this_job = bool(
                    expected_token
                    and ap.get(MIGRATION_TRASH_RECEIPT_PROP) == expected_token
                    and parent_ok
                    and explicitly_tr
                    and version_single_step_ok
                )
                if proven_by_this_job:
                    sz = int(_parse_int_or_none(meta_a.get("size")) or tev.get("size") or it.source_size or 0)
                    qsz = int(_parse_int_or_none(meta_a.get("quotaBytesUsed")) or sz)
                    new_ckpt = "source_trashed"
                    new_ev = {
                        **tev,
                        "state": "source_trashed",
                        "trashed_by_job": True,
                        "reconciled": True,
                        "eligible_for_permanent_delete": bool(explicitly_tr and can_del),
                        "trashed_version": live_ver,
                        "trashed_revision": str(meta_a.get("headRevisionId") or tev.get("pre_trash_revision") or ""),
                        "trashed_time": str(meta_a.get("trashedTime") or ""),
                        "explicitly_trashed": explicitly_tr,
                        "can_delete": can_del,
                        "size": sz,
                        "quota_bytes": qsz,
                        "trashed_at": tev.get("intent_at") or utc_isoformat(now_it),
                        "reconciled_at": utc_isoformat(now_it),
                    }
                    reconciled_trashed.append(old_fid)
                else:
                    # Cannot prove trashed by this job (or untrashed & re-trashed) -> exclude from permanent delete!
                    new_ckpt = "reconciled_external_trash"
                    new_ev = {
                        **tev,
                        "state": "reconciled_external_trash",
                        "reason": "unproven_or_retrashed_excluded_from_permanent_delete",
                        "trashed_by_job": False,
                        "eligible_for_permanent_delete": False,
                        "reconciled_at": utc_isoformat(now_it),
                    }
                    reconciled_external.append(old_fid)

            with store.db_lock(), store.Session.begin() as session:
                store.begin_immediate(session)
                row = session.get(DriveAccountMigrationItemRow, it.id)
                if row is not None:
                    row.checkpoint = new_ckpt
                    row.trash_evidence_json = new_ev
                    row.updated_at = now_it
    finally:
        if owns_src and getattr(src_drive, "_owns_client", False):
            src_drive.client.close()

    report = build_source_cleanup_report(store, owner_id, job_id)
    next_state = "completed_with_errors" if report["counts"]["unknown"] > 0 else "completed"

    with store.db_lock(), store.Session.begin() as session:
        store.begin_immediate(session)
        job = session.get(DriveAccountMigrationJobRow, job_id, with_for_update=True)
        now_done = utcnow()
        job_pub = None
        if job is not None:
            if job.state in {"trashing_source", "completed_with_errors"}:
                job.state = next_state
                job.lease_token = None
                job.lease_until = None
                job.progress_json = {**(job.progress_json or {}), "stage": next_state}
                release_migration_guard_in_tx(session, owner_id=owner_id, job_id=job_id)
            report["job_state"] = str(job.state)
            job.finalization_json = {
                **(job.finalization_json or {}),
                "source_cleanup_report": report,
            }
            job.version = int(job.version or 0) + 1
            job.updated_at = now_done
            job_pub = public_migration_job(job)

    return {
        "job_id": job_id,
        "reconciled_trashed": reconciled_trashed,
        "reconciled_active": reconciled_active,
        "reconciled_external": reconciled_external,
        "still_unknown": still_unknown,
        "report": report,
        "job": job_pub,
    }


def verify_migration_permanent_delete_candidate(
    repo: Repository,
    owner_id: str,
    *,
    migration_job_id: str,
    old_file_id: str,
    live_source_meta: dict[str, Any] | None = None,
    target_drive: DriveStorage | None = None,
    vault_store: DriveVaultStore | None = None,
) -> tuple[bool, str | None]:
    """Verify §6.4.4 permanent-delete receipt, version, parent chain, zero source refs, and live Target B safety!"""
    store = repo.store
    with store.db_lock(), store.Session() as session:
        job = session.scalar(
            select(DriveAccountMigrationJobRow).where(
                DriveAccountMigrationJobRow.id == migration_job_id,
                DriveAccountMigrationJobRow.owner_id == owner_id,
            )
        )
        if job is None or job.cutover_committed_at is None:
            return False, "迁移作业不存在或尚未完成切流"
        item = session.scalar(
            select(DriveAccountMigrationItemRow).where(
                DriveAccountMigrationItemRow.job_id == migration_job_id,
                DriveAccountMigrationItemRow.owner_id == owner_id,
                DriveAccountMigrationItemRow.old_file_id == old_file_id,
            )
        )
        if item is None or not item.cleanup_eligible or item.target_origin == "metadata_only":
            return False, "文件不在本迁移作业永久删除白名单内"

        src_acct = str(job.source_account_id)
        dst_acct = str(job.target_account_id)
        subdir = str(job.subdir or native_drive_subdir())
        dst_identity = dict(job.target_identity_json or {})
        fin = dict(job.finalization_json or {})
        tev = dict(item.trash_evidence_json or {})

        has_ref, ref_reason = _has_remaining_source_reference_in_session(
            session,
            owner_id,
            source_account_id=src_acct,
            subdir=subdir,
            item=item,
        )
        if has_ref:
            return False, f"源盘仍存在关联业务引用（{ref_reason}），禁止永久删除"

    is_real_accepted_job = bool(fin.get("accepted_at") or dst_identity.get("permission_id") or tev)
    if is_real_accepted_job:
        if (
            item.checkpoint != "source_trashed"
            or tev.get("state") != "source_trashed"
            or tev.get("trashed_by_job") is not True
            or tev.get("eligible_for_permanent_delete") is False
        ):
            return False, "该文件缺少本迁移作业确认的回收凭证（或处于待对账/已删除状态），禁止永久删除"

    # Verify live Source A metadata against receipt (detects restore + manual re-trash, §6.4.3, T12)!
    if live_source_meta is not None:
        if live_source_meta.get("trashed") is not True or live_source_meta.get("explicitlyTrashed") is not True:
            return False, "源文件并非显式处于回收站中，已拒绝永久删除"
        if live_source_meta.get("ownedByMe") is not True:
            return False, "源文件非当前源账号所有，已拒绝永久删除"
        if (live_source_meta.get("capabilities") or {}).get("canDelete") is not True:
            return False, "源账号对该文件缺少永久删除权限"
        if item.source_parent_id and item.source_parent_id not in (live_source_meta.get("parents") or []):
            return False, "源文件当前父目录已变更，与迁移快照不符"

        if tev.get("trashed_by_job") is True:
            exp_ver = str(tev.get("trashed_version") or "").strip()
            live_ver = str(live_source_meta.get("version") or "").strip()
            if exp_ver and live_ver and live_ver != exp_ver:
                return False, "文件在迁移回收后版本已变化（可能曾被恢复并重新回收），不得沿用旧授权永久删除"

            exp_ttime = str(tev.get("trashed_time") or "").strip()
            live_ttime = str(live_source_meta.get("trashedTime") or "").strip()
            if exp_ttime and live_ttime and live_ttime != exp_ttime:
                return False, "文件回收时间与本作业回收凭证不一致，不得沿用旧授权永久删除"

            exp_token = str(tev.get("receipt_token") or "").strip()
            ap = live_source_meta.get("appProperties") if isinstance(live_source_meta.get("appProperties"), dict) else {}
            if exp_token and ap.get(MIGRATION_TRASH_RECEIPT_PROP) != exp_token:
                return False, "文件缺少本迁移作业写入的回收凭证标记，已拒绝永久删除"

    # Verify Target B copy is STILL safe whenever Target B identity is bound or target_drive is supplied (§6.4.4, T12)!
    if dst_identity.get("permission_id") or target_drive is not None:
        from .drive_account_migration import verify_physical_identity_unchanged

        owns_dst = target_drive is None
        dst_drv = target_drive or DriveStorage.for_physical_account(repo, owner_id, dst_acct)
        try:
            if dst_identity.get("permission_id"):
                verify_physical_identity_unchanged(dst_drv, dst_identity)
            b_safe, b_reason = verify_target_copy_safe_for_source_cleanup(
                store,
                owner_id,
                job=job,
                item=item,
                target_drive=dst_drv,
                vault_store=vault_store,
            )
            if not b_safe:
                return False, f"目标盘 B 对应副本校验未通过（{b_reason}），已保护保留源盘回收站文件"
        finally:
            if owns_dst and getattr(dst_drv, "_owns_client", False):
                dst_drv.client.close()

    return True, None


def record_migration_permanent_delete_outcome(
    store: Store,
    owner_id: str,
    *,
    migration_job_id: str,
    cleanup_job_id: str,
    old_file_id: str,
    outcome: str,
    reason: str | None = None,
) -> None:
    """Update ``DriveAccountMigrationItemRow.trash_evidence_json`` & job report after scoped ``trash_delete``."""
    now = utcnow()
    with store.db_lock(), store.Session.begin() as session:
        store.begin_immediate(session)
        item = session.scalar(
            select(DriveAccountMigrationItemRow)
            .where(
                DriveAccountMigrationItemRow.job_id == migration_job_id,
                DriveAccountMigrationItemRow.owner_id == owner_id,
                DriveAccountMigrationItemRow.old_file_id == old_file_id,
            )
            .with_for_update()
        )
        if item is None:
            return
        tev = dict(item.trash_evidence_json or {})
        if outcome == "succeeded":
            item.trash_evidence_json = {
                **tev,
                "state": "permanently_deleted",
                "eligible_for_permanent_delete": False,
                "cleanup_job_id": cleanup_job_id,
                "permanently_deleted_at": utc_isoformat(now),
            }
        elif outcome == "uncertain":
            # §6.4.3: 404 or timeout on DELETE -> uncertain, never assumed deleted!
            item.checkpoint = "uncertain_reconcile"
            item.trash_evidence_json = {
                **tev,
                "state": "uncertain_reconcile",
                "eligible_for_permanent_delete": False,
                "cleanup_job_id": cleanup_job_id,
                "reason": reason or "permanent_delete_uncertain",
                "updated_at": utc_isoformat(now),
            }
        item.updated_at = now

    try:
        report = build_source_cleanup_report(store, owner_id, migration_job_id)
        with store.db_lock(), store.Session.begin() as session:
            store.begin_immediate(session)
            job = session.get(DriveAccountMigrationJobRow, migration_job_id, with_for_update=True)
            if job is not None:
                job.finalization_json = {
                    **(job.finalization_json or {}),
                    "source_cleanup_report": report,
                }
                job.updated_at = utcnow()
    except Exception:
        pass
