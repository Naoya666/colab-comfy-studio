"""Pre-cutover target staged residual cleanup service and strict non-merged cleanup dispatchers.

Explicitly separates two independent cleanup authorization domains:
1. Pre-cutover ``target_staged`` cleanup (this module):
   - Gated by ``copy_enabled``, ``cutover_committed_at is None``, ``state in {'copy_verified', 'cancelled', 'failed'}``,
     and preview ``kind == 'target_staged_cleanup'``.
   - Operates exclusively on verified unmodified job-created staged copies in Target B; never touches Source A.
2. Post-cutover ``source_trash`` recovery (delegated to ``drive_account_migration_cleanup.py``):
   - Gated independently by ``source_trash_enabled``, ``cutover_committed_at is not None``,
     ``validation_json.passed is True``, ``accepted_at``, ``source_disposition_effective == 'trash_after_verify'``,
     and preview ``kind == 'source_trash_cleanup'``.

All imports from ``drive_account_migration`` and ``drive_account_migration_cleanup`` are kept
function-local so this module can be imported independently without circular imports.

Specification: ``docs/specs/GOOGLE_DRIVE_CROSS_ACCOUNT_MIGRATION.md`` (§6.3, §6.4, §7.2, §8, T07, T12).
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta
from typing import Any, Callable
from urllib.parse import quote

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from app.db import (
    DriveAccountMigrationAttemptRow,
    DriveAccountMigrationCommandRow,
    DriveAccountMigrationItemRow,
    DriveAccountMigrationJobRow,
    DriveAccountMigrationPreviewRow,
    DriveOutputLocationRow,
    DriveWorkspaceEntryRow,
    utc_isoformat,
    utcnow,
)
from app.errors import APIError

from .drive import DriveStorage
from .drive_account_migration_controls import (
    _assert_expected_version,
    _check_existing_command_in_tx,
    _require_idempotency_key,
)
from .drive_account_migration_rules import parse_nonnegative_int
from .drive_account_migration_upload import _fetch_file_meta
from .drive_vault import DriveVaultStore
from .repository import ModelLibraryRow, Repository
from .train_repository import TrainDatasetItemRow

_DEFAULT_PREVIEW_TTL_SECONDS = 900

# ---------------------------------------------------------------------------
# Target Staged Cleanup Preview & Confirmed Execution (§6.3, §7.2, §8, T07)
# ---------------------------------------------------------------------------


def _has_any_business_reference_to_file_id(session, owner_id: str, file_id: str) -> bool:
    if session.scalar(
        select(DriveOutputLocationRow.id)
        .where(DriveOutputLocationRow.owner_id == owner_id, DriveOutputLocationRow.file_id == file_id)
        .limit(1)
    ):
        return True
    if session.scalar(
        select(DriveWorkspaceEntryRow.id)
        .where(DriveWorkspaceEntryRow.owner_id == owner_id, DriveWorkspaceEntryRow.file_id == file_id)
        .limit(1)
    ):
        return True
    for mrow in session.scalars(select(ModelLibraryRow).where(ModelLibraryRow.owner_id == owner_id)).all():
        if str((mrow.data or {}).get("drive_file_id") or "") == file_id:
            return True
    for drow in session.scalars(
        select(TrainDatasetItemRow).where(TrainDatasetItemRow.owner_id == owner_id)
    ).all():
        if str((drow.data or {}).get("drive_file_id") or "") == file_id:
            return True
    return False


def preview_target_staged_cleanup(
    repo: Repository,
    owner_id: str,
    job_id: str,
    *,
    target_storage: DriveStorage | None = None,
    ttl_seconds: int = _DEFAULT_PREVIEW_TTL_SECONDS,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Build an immutable pre-cutover ``target_staged_cleanup`` preview (§6.3, §7.2, T07).

    Authorization boundary (strictly independent of post-cutover ``source_trash``):
    - Requires ``copy_enabled`` and ``cutover_committed_at is None``.
    - Allowed ONLY on ``copy_verified``, ``cancelled``, or uncommitted ``failed`` jobs.
    - Never touches Source A; lists ONLY unmodified, unreferenced ``target_origin == 'created'`` copies on Target B.
    """

    from .drive_account_migration import (
        _has_external_sharing,
        _sha256_json,
        require_migration_capability,
        sweep_expired_migration_previews,
        verify_physical_identity_unchanged,
    )
    from .drive_encryption_migration import _drive_content_revision_drifted

    require_migration_capability("copy_enabled")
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
        if job.cutover_committed_at is not None or job.state not in {"copy_verified", "cancelled", "failed"}:
            raise APIError(
                "INVALID_JOB_STATE",
                f"目标暂存清理仅允许在已取消、隔离验证完成（copy_verified）或未提交失败的作业上执行（当前：{job.state}）",
                409,
            )
        dst_acct = str(job.target_account_id)
        dst_identity = dict(job.target_identity_json or {})
        pub_guard = dict(job.publish_guard_json or {})
        job_state = str(job.state)
        job_version = int(job.version or 0)
        items = list(
            session.scalars(
                select(DriveAccountMigrationItemRow)
                .where(DriveAccountMigrationItemRow.job_id == job_id)
                .order_by(DriveAccountMigrationItemRow.created_at.asc(), DriveAccountMigrationItemRow.id.asc())
            ).all()
        )
        attempts = list(
            session.scalars(
                select(DriveAccountMigrationAttemptRow).where(DriveAccountMigrationAttemptRow.job_id == job_id)
            ).all()
        )
        referenced_new_ids = {
            it.new_file_id
            for it in items
            if it.new_file_id and _has_any_business_reference_to_file_id(session, owner_id, it.new_file_id)
        }

    # Collect creation evidence per new_file_id from attempts ledger
    created_attempts_by_fid: dict[str, DriveAccountMigrationAttemptRow] = {}
    for att in attempts:
        if att.new_file_id and att.job_id == job_id:
            created_attempts_by_fid[att.new_file_id] = att

    staging_job_folder_id = str(pub_guard.get("staging_job_folder_id") or "").strip() or None
    dst_pid = str(dst_identity.get("permission_id") or "")

    owns_dst = target_storage is None
    dst_drive = target_storage or DriveStorage.for_physical_account(repo, owner_id, dst_acct)
    try:
        if str(getattr(dst_drive, "account_id", "")) != dst_acct:
            raise APIError("PHYSICAL_ACCOUNT_CHANGED", "目标物理存储客户端账号不匹配", 409)
        verify_physical_identity_unchanged(dst_drive, dst_identity)

        eligible_items: list[dict[str, Any]] = []
        retained_items: list[dict[str, Any]] = []
        seen_target_ids: set[str] = set()

        # Check all candidate new_file_ids from both items and abandoned/created attempts
        candidate_records: list[tuple[DriveAccountMigrationItemRow | None, str, str | None]] = []
        for it in items:
            if it.target_origin in {"reused", "metadata_only"} or not it.new_file_id:
                retained_items.append(
                    {
                        "item_id": it.id,
                        "old_file_id": it.old_file_id,
                        "new_file_id": it.new_file_id,
                        "target_origin": it.target_origin,
                        "reason": (
                            "reused_object_retained"
                            if it.target_origin == "reused"
                            else ("metadata_only" if it.target_origin == "metadata_only" else "not_created")
                        ),
                    }
                )
                continue
            seen_target_ids.add(it.new_file_id)
            candidate_records.append((it, it.new_file_id, it.target_origin))

        for fid_att, att_row in created_attempts_by_fid.items():
            if fid_att not in seen_target_ids:
                seen_target_ids.add(fid_att)
                parent_it = next((x for x in items if x.id == att_row.item_id), None)
                candidate_records.append((parent_it, fid_att, "created"))

        for it, target_fid, origin in candidate_records:
            if origin != "created":
                retained_items.append(
                    {
                        "item_id": it.id if it else None,
                        "new_file_id": target_fid,
                        "target_origin": origin,
                        "reason": "non_created_origin",
                    }
                )
                continue
            att_ev = created_attempts_by_fid.get(target_fid)
            if att_ev is None:
                retained_items.append(
                    {
                        "item_id": it.id if it else None,
                        "new_file_id": target_fid,
                        "target_origin": origin,
                        "reason": "missing_creation_evidence",
                    }
                )
                continue
            if target_fid in referenced_new_ids:
                retained_items.append(
                    {
                        "item_id": it.id if it else None,
                        "new_file_id": target_fid,
                        "target_origin": origin,
                        "reason": "referenced_by_business_entity",
                    }
                )
                continue

            st_code, meta = _fetch_file_meta(dst_drive, target_fid)
            if st_code == 404 or meta is None or meta.get("trashed") is True:
                retained_items.append(
                    {
                        "item_id": it.id if it else None,
                        "new_file_id": target_fid,
                        "target_origin": origin,
                        "reason": "already_absent_or_trashed",
                    }
                )
                continue

            imeta = dict((it.meta_json if it else None) or {})
            ameta = dict(att_ev.meta_json or {})
            expected_parent = ameta.get("staged_parent_id") or imeta.get("staged_parent_id") or staging_job_folder_id
            expected_name = ameta.get("staged_remote_name") or imeta.get("staged_remote_name")
            expected_size = att_ev.target_size if att_ev.target_size is not None else (it.target_size if it else None)
            expected_digest = att_ev.target_digest or (it.target_digest if it else None)
            expected_md5 = str(imeta.get("target_remote_md5") or imeta.get("target_md5") or "").strip().lower()
            expected_ver = it.target_version if (it and it.new_file_id == target_fid) else None
            expected_rev = imeta.get("target_revision") if (it and it.new_file_id == target_fid) else None

            if meta.get("ownedByMe") is False or meta.get("driveId") or _has_external_sharing(meta, dst_pid):
                retained_items.append(
                    {
                        "item_id": it.id if it else None,
                        "new_file_id": target_fid,
                        "target_origin": origin,
                        "reason": "ownership_or_sharing_changed",
                    }
                )
                continue
            if not expected_parent or expected_parent not in (meta.get("parents") or []):
                retained_items.append(
                    {
                        "item_id": it.id if it else None,
                        "new_file_id": target_fid,
                        "target_origin": origin,
                        "reason": "parent_chain_changed",
                    }
                )
                continue
            if expected_name and str(meta.get("name") or "") != str(expected_name):
                retained_items.append(
                    {
                        "item_id": it.id if it else None,
                        "new_file_id": target_fid,
                        "target_origin": origin,
                        "reason": "target_modified_after_creation",
                    }
                )
                continue
            if expected_size is not None and parse_nonnegative_int(meta.get("size")) != int(expected_size):
                retained_items.append(
                    {
                        "item_id": it.id if it else None,
                        "new_file_id": target_fid,
                        "target_origin": origin,
                        "reason": "target_modified_after_creation",
                    }
                )
                continue
            if _drive_content_revision_drifted(expected_ver, expected_rev, meta):
                retained_items.append(
                    {
                        "item_id": it.id if it else None,
                        "new_file_id": target_fid,
                        "target_origin": origin,
                        "reason": "target_modified_after_creation",
                    }
                )
                continue
            act_sha = str(meta.get("sha256Checksum") or "").strip().lower()
            if expected_digest and act_sha and act_sha != expected_digest.lower():
                retained_items.append(
                    {
                        "item_id": it.id if it else None,
                        "new_file_id": target_fid,
                        "target_origin": origin,
                        "reason": "target_modified_after_creation",
                    }
                )
                continue
            act_md5 = str(meta.get("md5Checksum") or "").strip().lower()
            if expected_md5 and act_md5 and act_md5 != expected_md5:
                retained_items.append(
                    {
                        "item_id": it.id if it else None,
                        "new_file_id": target_fid,
                        "target_origin": origin,
                        "reason": "target_modified_after_creation",
                    }
                )
                continue
            if (meta.get("capabilities") or {}).get("canTrash", True) is False:
                retained_items.append(
                    {
                        "item_id": it.id if it else None,
                        "new_file_id": target_fid,
                        "target_origin": origin,
                        "reason": "cannot_trash",
                    }
                )
                continue

            eligible_items.append(
                {
                    "item_id": it.id if it else None,
                    "old_file_id": it.old_file_id if it else None,
                    "new_file_id": target_fid,
                    "staged_parent_id": expected_parent,
                    "staged_name": meta.get("name"),
                    "size": parse_nonnegative_int(meta.get("size")) or 0,
                    "version": str(meta.get("version") or "") or None,
                    "revision": str(meta.get("headRevisionId") or "") or None,
                    "sha256": act_sha or expected_digest,
                    "md5": act_md5 or expected_md5 or None,
                }
            )

        # Job-created staging folders (bottom-up order: job staging dir -> staging root -> subdir -> owner -> AI-Studio)
        created_folders = dict(pub_guard.get("created_folders") or {})
        folder_candidates: list[dict[str, Any]] = []
        for fkey in ("staging_job_folder_id", "staging_root_id", "subdir_folder_id", "owner_folder_id", "ai_studio_id"):
            ffid = created_folders.get(fkey)
            if not ffid:
                continue
            st_f, meta_f = _fetch_file_meta(dst_drive, ffid)
            if st_f == 200 and meta_f is not None and not meta_f.get("trashed") and meta_f.get("ownedByMe") is not False:
                folder_candidates.append(
                    {
                        "role": fkey,
                        "folder_id": ffid,
                        "name": meta_f.get("name"),
                        "parents": list(meta_f.get("parents") or []),
                    }
                )

        scope_payload = {
            "action": "target_staged",
            "owner_id": owner_id,
            "job_id": job_id,
            "job_state": job_state,
            "job_version": job_version,
            "target_account_id": dst_acct,
            "target_permission_id": dst_pid,
            "staging_job_folder_id": staging_job_folder_id,
            "eligible_items": eligible_items,
            "folder_candidates": folder_candidates,
        }
        snapshot_digest = _sha256_json(scope_payload)
        preview_id = f"migcprev-{uuid.uuid4().hex[:24]}"
        expires_at = current + timedelta(seconds=max(60, int(ttl_seconds)))

        report_payload = {
            "retained_items": retained_items,
            "eligible_count": len(eligible_items),
            "eligible_bytes": sum(int(e["size"]) for e in eligible_items),
            "retained_count": len(retained_items),
        }

        with store.db_lock(), store.Session.begin() as session:
            store.begin_immediate(session)
            session.add(
                DriveAccountMigrationPreviewRow(
                    id=preview_id,
                    owner_id=owner_id,
                    kind="target_staged_cleanup",
                    job_id=job_id,
                    expires_at=expires_at,
                    consumed_at=None,
                    snapshot_digest=snapshot_digest,
                    scope_json=scope_payload,
                    options_json={"action": "target_staged"},
                    report_json=report_payload,
                    state="ready",
                    created_at=current,
                    updated_at=current,
                )
            )

        return {
            "preview_id": preview_id,
            "job_id": job_id,
            "action": "target_staged",
            "target_account_id": dst_acct,
            "expires_at": utc_isoformat(expires_at),
            "snapshot_digest": snapshot_digest,
            "eligible_count": len(eligible_items),
            "eligible_bytes": report_payload["eligible_bytes"],
            "eligible_items": eligible_items,
            "retained_items": retained_items,
            "folder_candidates": folder_candidates,
        }
    finally:
        if owns_dst and getattr(dst_drive, "_owns_client", False):
            dst_drive.client.close()


def execute_target_staged_cleanup(
    repo: Repository,
    owner_id: str,
    job_id: str,
    *,
    preview_id: str,
    confirmed: bool,
    idempotency_key: str,
    selected_file_ids: list[str] | None = None,
    cleanup_empty_created_dirs: bool = True,
    expected_version: int | None = None,
    target_storage: DriveStorage | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Consume a pre-cutover ``target_staged_cleanup`` preview on Target B (§6.3, §7.2, T07).

    Authorization boundary (strictly independent of post-cutover ``source_trash``):
    - Requires ``copy_enabled``, ``confirmed=True``, ``kind == 'target_staged_cleanup'``,
      ``cutover_committed_at is None``, and ``state in {'copy_verified', 'cancelled', 'failed'}``.
    - NEVER permanently deletes (``DELETE``); ONLY calls ``PATCH {'trashed': True}`` on Target B.
    - NEVER touches Source A; re-verifies parent, name, size, revision, and SHA-256 right before trashing.
    """

    from .drive_account_migration import (
        _as_utc,
        _has_external_sharing,
        _sha256_json,
        list_folder_children_complete,
        require_migration_capability,
        verify_physical_identity_unchanged,
    )
    from .drive_encryption_migration import _drive_content_revision_drifted

    require_migration_capability("copy_enabled")
    if confirmed is not True:
        raise APIError("CONFIRMATION_REQUIRED", "执行目标暂存清理必须显式确认 confirmed=true", 422)
    pid = str(preview_id or "").strip()
    if not pid:
        raise APIError("VALIDATION_ERROR", "preview_id 不能为空", 422)
    idem = _require_idempotency_key(idempotency_key, "执行目标暂存清理")

    store = repo.store
    current = now or utcnow()
    req_payload = {
        "action": "target_staged",
        "job_id": job_id,
        "preview_id": pid,
        "selected_file_ids": sorted(set(selected_file_ids)) if isinstance(selected_file_ids, list) else None,
        "cleanup_empty_created_dirs": bool(cleanup_empty_created_dirs),
        "expected_version": expected_version,
    }
    req_hash = _sha256_json(req_payload)

    # 1. Check idempotency ledger BEFORE checking preview expiry (§7.2)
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
            raise APIError("PREVIEW_NOT_FOUND", "清理预演快照不存在或不属于当前用户", 404)
        if prow.kind != "target_staged_cleanup" or prow.job_id != job_id:
            raise APIError("PREVIEW_KIND_MISMATCH", "清理预演与当前作业或动作不匹配", 409)
        if prow.consumed_at is not None or prow.state == "consumed":
            raise APIError("PREVIEW_ALREADY_CONSUMED", "该清理预演已被消费，请重新预演", 409)
        exp_dt = _as_utc(prow.expires_at)
        if exp_dt is None or exp_dt <= current or prow.state == "expired":
            prow.state = "expired"
            prow.updated_at = current
            raise APIError("PREVIEW_EXPIRED", "清理预演已过期，请重新执行预演", 409)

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
        if job.cutover_committed_at is not None or job.state not in {"copy_verified", "cancelled", "failed"}:
            raise APIError("INVALID_JOB_STATE", f"当前作业状态（{job.state}）不允许执行目标暂存清理", 409)

        scope_doc = dict(prow.scope_json or {})
        eligible_list = list(scope_doc.get("eligible_items") or [])
        eligible_by_fid = {str(e["new_file_id"]): e for e in eligible_list if e.get("new_file_id")}

        if selected_file_ids is not None:
            if not isinstance(selected_file_ids, list):
                raise APIError("VALIDATION_ERROR", "selected_file_ids 必须为数组", 422)
            cleaned_sel = [str(fid).strip() for fid in selected_file_ids if str(fid).strip()]
            outside = [fid for fid in cleaned_sel if fid not in eligible_by_fid]
            if outside:
                raise APIError(
                    "TRASH_SCOPE_RESTRICTED",
                    f"所选文件超出清理预演候选范围，禁止扩大清理范围：{', '.join(outside[:5])}",
                    409,
                )
            chosen_entries = [eligible_by_fid[fid] for fid in dict.fromkeys(cleaned_sel)]
        else:
            chosen_entries = eligible_list

        # Consume preview atomically before remote execution
        prow.consumed_at = current
        prow.state = "consumed"
        prow.updated_at = current

        dst_acct = str(job.target_account_id)
        dst_identity = dict(job.target_identity_json or {})
        folder_candidates = list(scope_doc.get("folder_candidates") or [])

    owns_dst = target_storage is None
    dst_drive = target_storage or DriveStorage.for_physical_account(repo, owner_id, dst_acct)
    trashed_file_ids: list[str] = []
    skipped_files: list[dict[str, Any]] = []
    trashed_folder_ids: list[str] = []
    retained_folder_ids: list[str] = []

    try:
        if str(getattr(dst_drive, "account_id", "")) != dst_acct:
            raise APIError("PHYSICAL_ACCOUNT_CHANGED", "目标物理存储客户端账号不匹配", 409)
        verify_physical_identity_unchanged(dst_drive, dst_identity)
        dst_pid = str(dst_identity.get("permission_id") or "")

        with store.db_lock(), store.Session() as session:
            live_referenced = {
                str(e["new_file_id"])
                for e in chosen_entries
                if _has_any_business_reference_to_file_id(session, owner_id, str(e["new_file_id"]))
            }

        for entry in chosen_entries:
            fid = str(entry["new_file_id"])
            if fid in live_referenced:
                skipped_files.append({"new_file_id": fid, "reason": "referenced_by_business_entity"})
                continue

            st_code, meta = _fetch_file_meta(dst_drive, fid)
            if st_code == 404 or meta is None:
                skipped_files.append({"new_file_id": fid, "reason": "not_found_404_not_assumed_trashed"})
                continue
            if meta.get("trashed") is True:
                skipped_files.append({"new_file_id": fid, "reason": "already_trashed"})
                continue
            if meta.get("ownedByMe") is False or _has_external_sharing(meta, dst_pid):
                skipped_files.append({"new_file_id": fid, "reason": "ownership_or_sharing_changed"})
                continue
            if entry.get("staged_parent_id") not in (meta.get("parents") or []):
                skipped_files.append({"new_file_id": fid, "reason": "parent_chain_changed"})
                continue
            if entry.get("staged_name") and meta.get("name") != entry["staged_name"]:
                skipped_files.append({"new_file_id": fid, "reason": "target_modified_after_preview"})
                continue
            if parse_nonnegative_int(meta.get("size")) != int(entry.get("size") or 0):
                skipped_files.append({"new_file_id": fid, "reason": "target_modified_after_preview"})
                continue
            if _drive_content_revision_drifted(entry.get("version"), entry.get("revision"), meta):
                skipped_files.append({"new_file_id": fid, "reason": "target_modified_after_preview"})
                continue
            act_sha = str(meta.get("sha256Checksum") or "").strip().lower()
            if entry.get("sha256") and act_sha and act_sha != str(entry["sha256"]).lower():
                skipped_files.append({"new_file_id": fid, "reason": "target_modified_after_preview"})
                continue

            # ONLY move to Trash (trashed=True), NEVER DELETE! (§2.4, §6.3)
            resp = dst_drive._request(
                "PATCH",
                f"{dst_drive.base_url}/files/{quote(fid, safe='')}",
                params={"fields": "id,trashed,version"},
                json_body={"trashed": True},
                retryable=False,
            )
            if resp.status_code == 404:
                skipped_files.append({"new_file_id": fid, "reason": "404_on_trash"})
                continue
            if 200 <= resp.status_code < 300:
                st_post, meta_post = _fetch_file_meta(dst_drive, fid)
                if st_post == 200 and meta_post is not None and meta_post.get("trashed") is True:
                    trashed_file_ids.append(fid)
                else:
                    skipped_files.append({"new_file_id": fid, "reason": "postcheck_unconfirmed"})
            else:
                skipped_files.append({"new_file_id": fid, "reason": f"http_{resp.status_code}"})

        # Dispose job-created folders ONLY if confirmed completely empty (§6.3)
        if cleanup_empty_created_dirs:
            for fcand in folder_candidates:
                ffid = str(fcand.get("folder_id") or "")
                if not ffid:
                    continue
                st_f, meta_f = _fetch_file_meta(dst_drive, ffid)
                if st_f != 200 or meta_f is None or meta_f.get("trashed") is True:
                    continue
                ap = meta_f.get("appProperties") if isinstance(meta_f.get("appProperties"), dict) else {}
                if ap.get("cgs_mig_created") != "1" and ap.get("studio_migration_staging") != "1":
                    retained_folder_ids.append(ffid)
                    continue
                children = list_folder_children_complete(dst_drive, ffid, include_trashed=False)
                if len(children) > 0:
                    retained_folder_ids.append(ffid)
                    continue
                f_resp = dst_drive._request(
                    "PATCH",
                    f"{dst_drive.base_url}/files/{quote(ffid, safe='')}",
                    params={"fields": "id,trashed"},
                    json_body={"trashed": True},
                    retryable=False,
                )
                if 200 <= f_resp.status_code < 300:
                    trashed_folder_ids.append(ffid)
                else:
                    retained_folder_ids.append(ffid)
    finally:
        if owns_dst and getattr(dst_drive, "_owns_client", False):
            dst_drive.client.close()

    cleanup_summary = {
        "job_id": job_id,
        "preview_id": pid,
        "action": "target_staged",
        "target_account_id": dst_acct,
        "trashed_file_ids": trashed_file_ids,
        "trashed_count": len(trashed_file_ids),
        "skipped_files": skipped_files,
        "trashed_folder_ids": trashed_folder_ids,
        "retained_folder_ids": retained_folder_ids,
        "source_untouched": True,
        "completed_at": utc_isoformat(utcnow()),
    }

    with store.db_lock(), store.Session.begin() as session:
        store.begin_immediate(session)
        job = session.get(DriveAccountMigrationJobRow, job_id, with_for_update=True)
        now_done = utcnow()
        if job is not None:
            if trashed_file_ids:
                items_rows = session.scalars(
                    select(DriveAccountMigrationItemRow).where(
                        DriveAccountMigrationItemRow.job_id == job_id,
                        DriveAccountMigrationItemRow.new_file_id.in_(trashed_file_ids),
                    )
                ).all()
                for ir in items_rows:
                    ir.meta_json = {**(ir.meta_json or {}), "target_staged_trashed_at": utc_isoformat(now_done)}
                    ir.updated_at = now_done
            job.finalization_json = {
                **(job.finalization_json or {}),
                "target_staged_cleanup": cleanup_summary,
            }
            job.version = int(job.version or 0) + 1
            job.updated_at = now_done

        try:
            session.add(
                DriveAccountMigrationCommandRow(
                    id=uuid.uuid4().hex,
                    owner_id=owner_id,
                    idempotency_key=idem,
                    action="cleanup_target_staged",
                    request_hash=req_hash,
                    job_id=job_id,
                    state="completed",
                    result_json=cleanup_summary,
                    created_at=now_done,
                    updated_at=now_done,
                )
            )
            session.flush()
        except IntegrityError:
            pass

    return {**cleanup_summary, "replayed": False}


# ---------------------------------------------------------------------------
# Strict Non-Merged Cleanup Action Dispatchers (§6.3 vs §6.4)
# ---------------------------------------------------------------------------


def preview_migration_cleanup(
    repo: Repository,
    owner_id: str,
    job_id: str,
    *,
    action: str = "target_staged",
    source_storage: DriveStorage | None = None,
    target_storage: DriveStorage | None = None,
    vault: DriveVaultStore | None = None,
    ttl_seconds: int = _DEFAULT_PREVIEW_TTL_SECONDS,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Dispatch cleanup preview without merging pre-cutover target cleanup and post-cutover source trash gates."""
    norm_action = str(action or "target_staged").strip().lower()
    if norm_action == "source_trash":
        from .drive_account_migration_cleanup import preview_source_trash_cleanup

        return preview_source_trash_cleanup(
            repo,
            owner_id,
            job_id,
            source_storage=source_storage,
            target_storage=target_storage,
            vault=vault,
            ttl_seconds=ttl_seconds,
            now=now,
        )
    if norm_action == "target_staged":
        return preview_target_staged_cleanup(
            repo,
            owner_id,
            job_id,
            target_storage=target_storage,
            ttl_seconds=ttl_seconds,
            now=now,
        )
    raise APIError("VALIDATION_ERROR", f"不支持的清理预演动作：{action}", 422)


def execute_migration_cleanup(
    repo: Repository,
    owner_id: str,
    job_id: str,
    *,
    preview_id: str,
    confirmed: bool,
    idempotency_key: str,
    action: str = "target_staged",
    selected_file_ids: list[str] | None = None,
    cleanup_empty_created_dirs: bool = True,
    expected_version: int | None = None,
    source_storage: DriveStorage | None = None,
    target_storage: DriveStorage | None = None,
    vault: DriveVaultStore | None = None,
    fault_hook: Callable[[str, dict[str, Any]], None] | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Dispatch confirmed cleanup execution without merging target_staged and source_trash authorization rules."""
    norm_action = str(action or "target_staged").strip().lower()
    if norm_action == "source_trash":
        from .drive_account_migration_cleanup import execute_source_trash_cleanup

        return execute_source_trash_cleanup(
            repo,
            owner_id,
            job_id,
            preview_id=preview_id,
            confirmed=confirmed,
            idempotency_key=idempotency_key,
            selected_file_ids=selected_file_ids,
            expected_version=expected_version,
            source_storage=source_storage,
            target_storage=target_storage,
            vault=vault,
            fault_hook=fault_hook,
            now=now,
        )
    if norm_action == "target_staged":
        return execute_target_staged_cleanup(
            repo,
            owner_id,
            job_id,
            preview_id=preview_id,
            confirmed=confirmed,
            idempotency_key=idempotency_key,
            selected_file_ids=selected_file_ids,
            cleanup_empty_created_dirs=cleanup_empty_created_dirs,
            expected_version=expected_version,
            target_storage=target_storage,
            now=now,
        )
    raise APIError("VALIDATION_ERROR", f"不支持的清理动作：{action}", 422)
