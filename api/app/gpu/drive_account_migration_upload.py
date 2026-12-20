"""Resumable Drive upload engine, direct Drive I/O helpers, lease/workspace lock fencing,
and source/target drift verification for cross-account Google Drive migration.

All imports from ``drive_account_migration`` and ``native`` are kept function-local so this
module can be imported independently without circular imports.

Specification: ``docs/specs/GOOGLE_DRIVE_CROSS_ACCOUNT_MIGRATION.md`` (§1.2, §4.2, §6.2–§6.3, T05, T07).
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import secrets
import time
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote, urlsplit

import httpx
from sqlalchemy import select

from app.db import (
    DriveAccountMigrationAttemptRow,
    DriveAccountMigrationItemRow,
    DriveAccountMigrationJobRow,
    DriveAccountMigrationPreviewRow,
    Store,
    utcnow,
)
from app.errors import APIError
from app.security import decrypt_secret, encrypt_secret

from .drive import FOLDER_MIME, DriveStorage, _DriveTransportError
from .drive_account_migration_staging import (
    STREAM_READ_BYTES,
    _ItemDriftConflict,
    _ItemTransferFailure,
    _parse_nonneg_int_or_none,
    _PauseAccountJobSignal,
    _reject_symlink_strict,
    _RuntimeMetrics,
)
from .repository import Repository

RESUMABLE_CHUNK_GRANULARITY = 256 * 1024
DEFAULT_UPLOAD_CHUNK_BYTES = 4 * RESUMABLE_CHUNK_GRANULARITY  # 1 MiB (multiple of 256 KiB)
DEFAULT_WORKSPACE_LOCK_TTL_SECONDS = 120.0
_DEFAULT_LEASE_TTL_SECONDS = 120

_DRIVE_ITEM_FIELDS = (
    "id,name,mimeType,size,quotaBytesUsed,md5Checksum,sha256Checksum,version,headRevisionId,"
    "parents,trashed,explicitlyTrashed,ownedByMe,shared,driveId,"
    "permissions(id,type,role,emailAddress),capabilities(canDownload,canTrash,canDelete,canEdit),"
    "appProperties,createdTime,modifiedTime"
)


# ---------------------------------------------------------------------------
# Lease + Workspace Lock Heartbeat Context (§4.2)
# ---------------------------------------------------------------------------


class _AccountMigrationLeaseContext:
    """Enforces lease_epoch + lease_token + single owner workspace lock before and after external I/O."""

    def __init__(
        self,
        repo: Repository,
        owner_id: str,
        job_id: str,
        *,
        lease_epoch: int,
        lease_token: str,
        workspace_lock_id: str,
        lease_ttl_seconds: int = _DEFAULT_LEASE_TTL_SECONDS,
        workspace_lock_ttl_seconds: float = DEFAULT_WORKSPACE_LOCK_TTL_SECONDS,
        allowed_states: tuple[str, ...] = ("preparing", "running"),
        clock: Callable[[], float] | None = None,
        stopping: Callable[[], bool] | None = None,
    ) -> None:
        self.repo = repo
        self.store = repo.store
        self.owner_id = owner_id
        self.job_id = job_id
        self.lease_epoch = int(lease_epoch)
        self.lease_token = str(lease_token)
        self.workspace_lock_id = workspace_lock_id
        self.lease_ttl_seconds = max(10, int(lease_ttl_seconds))
        self.workspace_lock_ttl_seconds = float(workspace_lock_ttl_seconds)
        self.allowed_states = tuple(allowed_states)
        self.clock = clock or time.time
        self.stopping = stopping

    def assert_alive_and_renew(self) -> None:
        from . import native
        from .drive_account_migration import renew_job_lease

        if self.stopping is not None and self.stopping():
            raise _PauseAccountJobSignal(
                "WORKER_STOPPING",
                "工作进程正在停止，迁移任务已安全放回队列等待续跑",
                target_state="queued",
            )
        try:
            renew_job_lease(
                self.store,
                self.owner_id,
                self.job_id,
                lease_epoch=self.lease_epoch,
                lease_token=self.lease_token,
                ttl_seconds=self.lease_ttl_seconds,
            )
        except APIError as exc:
            raise _PauseAccountJobSignal(exc.code, exc.message, target_state="paused") from exc

        with self.store.db_lock(), self.store.Session() as session:
            j = session.get(DriveAccountMigrationJobRow, self.job_id)
            if j is None or j.state not in self.allowed_states:
                st = j.state if j is not None else "cancelled"
                raise _PauseAccountJobSignal("JOB_STATE_CHANGED", f"作业状态已变更为 {st}", target_state=st)

        ws_status, _ = native.renew_workspace_write_lock_status(
            self.repo,
            self.owner_id,
            self.workspace_lock_id,
            ttl_seconds=self.workspace_lock_ttl_seconds,
            now=self.clock(),
        )
        if ws_status == "lost":
            raise _PauseAccountJobSignal(
                "WORKSPACE_LOCK_LOST",
                "工作区写锁已丢失或存在并发会话，跨账号迁移已安全暂停",
                target_state="paused",
            )
        if ws_status == "busy":
            raise _PauseAccountJobSignal(
                "WORKSPACE_LOCK_BUSY",
                "调度锁繁忙无法续租工作区写锁，跨账号迁移已安全暂停",
                target_state="paused",
            )

    def assert_fenced_in_session(
        self,
        session,
        *,
        allowed_states: tuple[str, ...] = ("preparing", "running"),
    ) -> DriveAccountMigrationJobRow:
        from .drive_account_migration import _as_utc

        now = utcnow()
        job = session.scalar(
            select(DriveAccountMigrationJobRow)
            .where(
                DriveAccountMigrationJobRow.id == self.job_id,
                DriveAccountMigrationJobRow.owner_id == self.owner_id,
            )
            .with_for_update()
        )
        if job is None:
            raise _PauseAccountJobSignal("NOT_FOUND", "迁移作业不存在", target_state="cancelled")
        exp_until = _as_utc(job.lease_until)
        if (
            job.state not in allowed_states
            or int(job.lease_epoch or 0) != self.lease_epoch
            or not job.lease_token
            or not secrets.compare_digest(job.lease_token, self.lease_token)
            or exp_until is None
            or exp_until <= now
        ):
            raise _PauseAccountJobSignal("LEASE_LOST", "执行租约已失效，旧执行器禁止推进检查点", target_state="paused")
        return job


# ---------------------------------------------------------------------------
# Drive API Direct Helpers (Metadata, Pre-Gen ID, Download, Resumable Upload)
# ---------------------------------------------------------------------------


def _fetch_file_meta(storage: DriveStorage, file_id: str) -> tuple[int, dict[str, Any] | None]:
    resp = storage._request(
        "GET",
        f"{storage.base_url}/files/{quote(file_id, safe='')}",
        params={"fields": _DRIVE_ITEM_FIELDS},
    )
    if resp.status_code in {401, 403}:
        raise _PauseAccountJobSignal(
            "DRIVE_ACCOUNT_REAUTH_REQUIRED",
            f"物理 Drive 账号凭据已撤销或失效（HTTP {resp.status_code}），已立即停止迁移",
            target_state="paused",
        )
    if resp.status_code == 404:
        return 404, None
    if 200 <= resp.status_code < 300:
        data = storage._json(resp)
        return resp.status_code, data if isinstance(data, dict) else None
    return resp.status_code, None


def _generate_single_file_id(storage: DriveStorage) -> str:
    resp = storage._request(
        "GET",
        storage.base_url + "/files/generateIds",
        params={"count": "1", "space": "drive"},
    )
    if resp.status_code in {401, 403}:
        raise _PauseAccountJobSignal(
            "DRIVE_ACCOUNT_REAUTH_REQUIRED",
            f"目标 Drive 凭据已失效（HTTP {resp.status_code}），已停止迁移",
            target_state="paused",
        )
    payload = storage._ensure_ok(resp, "预生成目标 Drive 文件 ID")
    ids = payload.get("ids") if isinstance(payload, dict) else None
    if isinstance(ids, list) and ids and isinstance(ids[0], str) and ids[0].strip():
        return ids[0].strip()
    raise _ItemTransferFailure("GENERATE_ID_FAILED", "Drive generateIds 未返回有效文件 ID")


def _stream_download_to_path(
    storage: DriveStorage,
    file_id: str,
    dst_path: Path,
    *,
    expected_size: int | None,
    metrics: _RuntimeMetrics,
) -> tuple[int, str, str]:
    _reject_symlink_strict(dst_path, "download_target")
    url = f"{storage.base_url}/files/{quote(file_id, safe='')}"
    token = storage._access_token()
    headers = {"Authorization": f"Bearer {token}", "Accept-Encoding": "identity"}
    recovered = False
    max_tries = max(1, int(storage.max_retries))
    for try_idx in range(max_tries):
        if try_idx > 0:
            metrics.retry_count += 1
        try:
            with storage.client.stream("GET", url, params={"alt": "media"}, headers=headers) as resp:
                if resp.status_code == 401 and not recovered:
                    recovered = True
                    token = storage._access_token(failed_token=token)
                    headers["Authorization"] = f"Bearer {token}"
                    continue
                if resp.status_code in {401, 403}:
                    raise _PauseAccountJobSignal(
                        "DRIVE_ACCOUNT_REAUTH_REQUIRED",
                        f"远端流式回读凭据已失效或权限不足（HTTP {resp.status_code}）",
                        target_state="paused",
                    )
                if resp.status_code in {401, 403}:
                    raise _PauseAccountJobSignal(
                        "DRIVE_ACCOUNT_REAUTH_REQUIRED",
                        f"源账号凭据已失效或权限不足（HTTP {resp.status_code}）",
                        target_state="paused",
                    )
                if resp.status_code in {429, 500, 502, 503, 504} and try_idx + 1 < max_tries:
                    storage.sleeper(min(2**try_idx, 4))
                    continue
                if resp.status_code < 200 or resp.status_code >= 300:
                    raise _ItemTransferFailure(
                        f"DOWNLOAD_HTTP_{resp.status_code}",
                        f"读取源文件失败（HTTP {resp.status_code}）",
                    )
                h_sha = hashlib.sha256()
                h_md5 = hashlib.md5()
                written = 0
                fd = os.open(
                    dst_path,
                    os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0),
                    0o600,
                )
                with os.fdopen(fd, "wb") as fh:
                    if os.name != "nt":
                        os.fchmod(fh.fileno(), 0o600)
                    for chunk in resp.iter_bytes(chunk_size=STREAM_READ_BYTES):
                        if not chunk:
                            continue
                        fh.write(chunk)
                        h_sha.update(chunk)
                        h_md5.update(chunk)
                        written += len(chunk)
                        metrics.download_bytes += len(chunk)
                    fh.flush()
                    os.fsync(fh.fileno())
                if expected_size is not None and written != expected_size:
                    with contextlib.suppress(OSError):
                        dst_path.unlink(missing_ok=True)
                    raise _ItemTransferFailure(
                        "DOWNLOAD_LENGTH_MISMATCH",
                        f"源下载长度不符：预期 {expected_size} B，实收 {written} B",
                    )
                return written, h_sha.hexdigest(), h_md5.hexdigest()
        except httpx.HTTPError as exc:
            if try_idx + 1 >= max_tries:
                raise _ItemTransferFailure("DOWNLOAD_TRANSPORT_ERROR", "源下载网络传输中断") from exc
            storage.sleeper(min(2**try_idx, 4))
    raise _ItemTransferFailure("DOWNLOAD_FAILED", "源下载重试耗尽")


def _stream_readback_hash(
    storage: DriveStorage,
    file_id: str,
    *,
    expected_size: int | None,
    metrics: _RuntimeMetrics,
) -> tuple[int, str, str]:
    url = f"{storage.base_url}/files/{quote(file_id, safe='')}"
    token = storage._access_token()
    headers = {"Authorization": f"Bearer {token}", "Accept-Encoding": "identity"}
    recovered = False
    max_tries = max(1, int(storage.max_retries))
    for try_idx in range(max_tries):
        if try_idx > 0:
            metrics.retry_count += 1
        try:
            with storage.client.stream("GET", url, params={"alt": "media"}, headers=headers) as resp:
                if resp.status_code == 401 and not recovered:
                    recovered = True
                    token = storage._access_token(failed_token=token)
                    headers["Authorization"] = f"Bearer {token}"
                    continue
                if resp.status_code in {401, 403}:
                    raise _PauseAccountJobSignal(
                        "DRIVE_ACCOUNT_REAUTH_REQUIRED",
                        f"远端流式回读凭据已失效或权限不足（HTTP {resp.status_code}）",
                        target_state="paused",
                    )
                if resp.status_code in {429, 500, 502, 503, 504} and try_idx + 1 < max_tries:
                    storage.sleeper(min(2**try_idx, 4))
                    continue
                if resp.status_code < 200 or resp.status_code >= 300:
                    raise _ItemTransferFailure(
                        f"READBACK_HTTP_{resp.status_code}",
                        f"远端流式回读校验失败（HTTP {resp.status_code}）",
                    )
                h_sha = hashlib.sha256()
                h_md5 = hashlib.md5()
                total = 0
                for chunk in resp.iter_bytes(chunk_size=STREAM_READ_BYTES):
                    if not chunk:
                        continue
                    h_sha.update(chunk)
                    h_md5.update(chunk)
                    total += len(chunk)
                    metrics.readback_bytes += len(chunk)
                if expected_size is not None and total != expected_size:
                    raise _ItemTransferFailure(
                        "READBACK_LENGTH_MISMATCH",
                        f"远端回读字节数不符：预期 {expected_size} B，实际 {total} B",
                    )
                return total, h_sha.hexdigest(), h_md5.hexdigest()
        except httpx.HTTPError as exc:
            if try_idx + 1 >= max_tries:
                raise _ItemTransferFailure("READBACK_TRANSPORT_ERROR", "远端回读网络传输失败") from exc
            storage.sleeper(min(2**try_idx, 4))
    raise _ItemTransferFailure("READBACK_FAILED", "远端回读重试耗尽")


def _validate_resumable_session_uri(storage: DriveStorage, uri: str) -> str:
    parsed = urlsplit(uri)
    base_parsed = urlsplit(storage.upload_url)
    allowed_hosts = {"www.googleapis.com", "content.googleapis.com"}
    if base_parsed.hostname:
        allowed_hosts.add(base_parsed.hostname)
    if parsed.scheme != "https" or parsed.hostname not in allowed_hosts:
        raise _ItemTransferFailure("INVALID_UPLOAD_SESSION", "上传会话域名不在受信任 Google Drive 范围内")
    return uri


def _parse_range_confirmed_offset(range_hdr: str | None) -> int:
    if not range_hdr:
        return 0
    val = range_hdr.strip().lower()
    if not val.startswith("bytes="):
        return 0
    parts = val.removeprefix("bytes=").split("-", 1)
    if len(parts) != 2:
        return 0
    try:
        start = int(parts[0])
        end = int(parts[1])
    except ValueError:
        return 0
    return (end + 1) if (start == 0 and end >= 0) else 0


def _cancel_resumable_session_best_effort(storage: DriveStorage, encrypted_ref: str | None) -> int | None:
    if not encrypted_ref:
        return None
    try:
        uri = _validate_resumable_session_uri(storage, decrypt_secret(encrypted_ref))
        resp = storage._request("DELETE", uri, retryable=False)
        return int(resp.status_code)
    except Exception:
        return None


def _create_verified_target_folder(
    dst_drive: DriveStorage,
    *,
    parent_id: str,
    name: str,
    prealloc_id: str,
    app_properties: dict[str, str],
    expected_permission_id: str,
) -> dict[str, Any]:
    from .drive_account_migration import _has_external_sharing

    resp = dst_drive._request(
        "POST",
        dst_drive.base_url + "/files",
        params={"fields": _DRIVE_ITEM_FIELDS},
        json_body={
            "id": prealloc_id,
            "name": name,
            "mimeType": FOLDER_MIME,
            "parents": [parent_id],
            "appProperties": dict(app_properties),
        },
        retryable=False,
    )
    if resp.status_code == 409:
        st_code, existing = _fetch_file_meta(dst_drive, prealloc_id)
        if st_code == 200 and existing is not None and not existing.get("trashed"):
            node = existing
        else:
            raise _PauseAccountJobSignal("TARGET_DRIFTED", f"创建目标目录 {name} 发生 ID 冲突")
    else:
        node = dst_drive._ensure_ok(resp, f"创建目标目录 {name}")

    if (
        node.get("mimeType") != FOLDER_MIME
        or parent_id not in (node.get("parents") or [])
        or node.get("ownedByMe") is False
        or node.get("driveId")
        or _has_external_sharing(node, expected_permission_id)
    ):
        raise _PauseAccountJobSignal(
            "SHARED_TARGET_BLOCKED",
            f"新建目标目录「{name}」归属或继承共享权限校验失败，已阻断",
        )
    return node


# ---------------------------------------------------------------------------
# Source & Verified-Target Drift Inspection (§4.2, §6.2, §6.3, T07)
# ---------------------------------------------------------------------------


def _verify_source_item_unchanged(
    src_drive: DriveStorage,
    item: DriveAccountMigrationItemRow,
    *,
    expected_permission_id: str,
) -> dict[str, Any]:
    from .drive_encryption_migration import _drive_content_revision_drifted

    st_code, meta = _fetch_file_meta(src_drive, item.old_file_id)
    if st_code == 404 or meta is None:
        raise _ItemDriftConflict("SOURCE_DRIFTED", "源文件已不存在或不可访问")
    if meta.get("trashed") is True:
        raise _ItemDriftConflict("SOURCE_DRIFTED", "源文件已被移入回收站")
    if meta.get("ownedByMe") is False or meta.get("driveId"):
        raise _ItemDriftConflict("OWNERSHIP_UNVERIFIABLE", "源文件所有权或云端硬盘属性异常")
    if item.source_parent_id and item.source_parent_id not in (meta.get("parents") or []):
        raise _ItemDriftConflict("SOURCE_DRIFTED", "源文件父目录已发生变化")
    if item.source_name and str(meta.get("name") or "") != str(item.source_name):
        raise _ItemDriftConflict("SOURCE_DRIFTED", "源文件名已发生变化")
    if item.source_size is not None and _parse_nonneg_int_or_none(meta.get("size")) not in {
        None,
        int(item.source_size),
    }:
        raise _ItemDriftConflict("SOURCE_DRIFTED", "源文件大小已发生变化")
    if _drive_content_revision_drifted(item.source_version, item.source_revision, meta):
        raise _ItemDriftConflict("SOURCE_DRIFTED", "源文件版本/修订在迁移期间被修改")

    imeta = dict(item.meta_json or {})
    exp_md5 = str(imeta.get("md5") or "").strip().lower()
    act_md5 = str(meta.get("md5Checksum") or "").strip().lower()
    if exp_md5 and act_md5 and exp_md5 != act_md5:
        raise _ItemDriftConflict("SOURCE_DRIFTED", "源文件 MD5 摘要已发生变化")
    exp_sha = str(imeta.get("sha256") or "").strip().lower()
    act_sha = str(meta.get("sha256Checksum") or "").strip().lower()
    if exp_sha and act_sha and exp_sha != act_sha:
        raise _ItemDriftConflict("SOURCE_DRIFTED", "源文件 SHA-256 摘要已发生变化")
    return meta


def verify_job_scope_and_verified_targets(
    store: Store,
    owner_id: str,
    job_id: str,
    *,
    src_drive: DriveStorage,
    dst_drive: DriveStorage,
) -> dict[str, Any]:
    """Re-verify physical principals, source scope drift, and already-verified target copies (§4.2, §6.3, T07)."""
    from . import drive_encryption_config
    from .drive_account_migration import (
        _has_external_sharing,
        _walk_subtree_files_readonly,
        detect_scope_drift_after_pause,
        list_folder_children_complete,
        verify_physical_identity_unchanged,
    )
    from .drive_encryption_migration import _drive_content_revision_drifted

    with store.db_lock(), store.Session() as session:
        job = session.scalar(
            select(DriveAccountMigrationJobRow).where(
                DriveAccountMigrationJobRow.id == job_id,
                DriveAccountMigrationJobRow.owner_id == owner_id,
            )
        )
        if job is None:
            raise APIError("NOT_FOUND", "迁移作业不存在", 404)
        prow = session.get(DriveAccountMigrationPreviewRow, job.preview_id)
        scope_doc = (prow.scope_json if prow and isinstance(prow.scope_json, dict) else {}) or {}
        src_identity = dict(job.source_identity_json or {})
        dst_identity = dict(job.target_identity_json or {})
        opts = dict(job.options_json or {})
        pub_guard = dict(job.publish_guard_json or {})
        items = list(
            session.scalars(
                select(DriveAccountMigrationItemRow).where(DriveAccountMigrationItemRow.job_id == job_id)
            ).all()
        )

    verify_physical_identity_unchanged(src_drive, src_identity)
    verify_physical_identity_unchanged(dst_drive, dst_identity)

    # Check source folder tree for newly added core files ("preview only shrinks, never expands", §1.3)
    src_subdir_id = (src_identity.get("folders") or {}).get("subdir_folder_id")
    if src_subdir_id:
        scope_cfg = opts.get("include_scope") or {}
        src_enc = scope_doc.get("source_encryption") or {}
        folder_plan: list[tuple[str, str, str, bool]] = [
            ("user", "native_workspace", "user", True),
            ("warmup", "native_workspace", "warmup", True),
            ("workflows-archived", "native_workspace", "archived", True),
        ]
        if scope_cfg.get("native_plugins", True):
            folder_plan.append(("plugins", "native_plugins", "plugin", True))
        if scope_cfg.get("native_outputs", True):
            folder_plan.append(("output", "native_outputs", "output", False))
        if scope_cfg.get("native_input", False) and (
            src_enc.get("input_sync_policy") != drive_encryption_config.INPUT_SYNC_POLICY_EPHEMERAL
        ):
            folder_plan.append(("input", "native_input", "input", True))

        top_children = list_folder_children_complete(src_drive, src_subdir_id, include_trashed=False)
        top_by_name: dict[str, list[dict[str, Any]]] = {}
        for ch in top_children:
            top_by_name.setdefault(str(ch.get("name") or ""), []).append(ch)

        current_remote_ids: set[str] = set()
        core_remote_ids: set[str] = set()
        for folder_name, bucket_name, cat_name, is_core in folder_plan:
            hits = [g for g in top_by_name.get(folder_name, []) if g.get("mimeType") == FOLDER_MIME]
            if len(hits) > 1:
                raise APIError("DUPLICATE_FOLDER_CONFLICT", f"源目录出现重名目录「{folder_name}」", 409)
            if len(hits) == 1:
                f_list, f_blockers, _ = _walk_subtree_files_readonly(
                    src_drive,
                    str(hits[0]["id"]),
                    bucket=bucket_name,
                    category=cat_name,
                    prefix=folder_name,
                    self_permission_id=src_identity.get("permission_id"),
                )
                if f_blockers:
                    raise APIError("SOURCE_DRIFTED", f_blockers[0]["message"], 409)
                for f_it in f_list:
                    fid = str(f_it["old_file_id"])
                    current_remote_ids.add(fid)
                    if is_core:
                        core_remote_ids.add(fid)

        known_ids = {str(it.old_file_id) for it in items}
        for sup in scope_doc.get("superseded_plaintexts") or []:
            if isinstance(sup, dict) and sup.get("old_file_id"):
                known_ids.add(str(sup["old_file_id"]))
        for unr in scope_doc.get("retained_unreadable") or []:
            if isinstance(unr, dict) and unr.get("old_file_id"):
                known_ids.add(str(unr["old_file_id"]))
        for ret_oid in scope_doc.get("retained_outputs_ids") or []:
            if ret_oid:
                known_ids.add(str(ret_oid))
        for orph_id in scope_doc.get("plugin_unreferenced_archive_ids") or []:
            if orph_id:
                known_ids.add(str(orph_id))

        drift = detect_scope_drift_after_pause(
            known_ids, current_remote_ids, core_remote_ids=core_remote_ids
        )
        if drift["blocked"]:
            raise APIError(
                "SOURCE_DRIFTED",
                f"暂停期间源端新增了核心文件（共 {len(drift['added_core_file_ids'])} 项），旧预演已失效，请终止作业后重新预演",
                409,
                detail=drift,
            )

    # Verify already-completed items have not drifted on A or B (§6.3, T07)
    staging_job_folder_id = pub_guard.get("staging_job_folder_id")
    dst_pid = str(dst_identity.get("permission_id") or "")
    src_pid = str(src_identity.get("permission_id") or "")

    for it in items:
        if it.checkpoint not in {"verified", "verified_reuse"} or it.state != "done":
            continue
        try:
            _verify_source_item_unchanged(src_drive, it, expected_permission_id=src_pid)
        except _ItemDriftConflict as exc:
            with store.db_lock(), store.Session.begin() as session:
                store.begin_immediate(session)
                row = session.get(DriveAccountMigrationItemRow, it.id)
                if row is not None:
                    row.state = "conflict"
                    row.error_code = exc.code
                    row.meta_json = {**(row.meta_json or {}), "error_message": exc.message}
                    row.updated_at = utcnow()
            if it.bucket in {"native_workspace", "native_plugins", "native_input"}:
                raise APIError("SOURCE_DRIFTED", f"核心迁移项源端已漂移：{exc.message}", 409) from exc
            continue

        if not it.new_file_id:
            continue
        st_b, meta_b = _fetch_file_meta(dst_drive, it.new_file_id)
        if st_b != 200 or meta_b is None or meta_b.get("trashed") is True:
            raise APIError("TARGET_DRIFTED", f"目标端已验证副本缺失或已被删除（{it.new_file_id}）", 409)
        if meta_b.get("ownedByMe") is False or _has_external_sharing(meta_b, dst_pid):
            raise APIError("TARGET_DRIFTED", "目标端已验证副本权限或归属异常", 409)

        imeta = dict(it.meta_json or {})
        expected_parent = imeta.get("staged_parent_id") or staging_job_folder_id or it.target_parent_id
        if it.target_origin == "created" and expected_parent and expected_parent not in (meta_b.get("parents") or []):
            raise APIError("TARGET_DRIFTED", f"目标端副本已被移出暂存目录（{it.new_file_id}）", 409)
        expected_name = imeta.get("staged_remote_name")
        if it.target_origin == "created" and expected_name and meta_b.get("name") != expected_name:
            raise APIError("TARGET_DRIFTED", f"目标端副本名称已被外部修改（{it.new_file_id}）", 409)
        if it.target_size is not None and _parse_nonneg_int_or_none(meta_b.get("size")) != int(it.target_size):
            raise APIError("TARGET_DRIFTED", f"目标端副本大小已被外部修改（{it.new_file_id}）", 409)
        if _drive_content_revision_drifted(it.target_version, imeta.get("target_revision"), meta_b):
            raise APIError("TARGET_DRIFTED", f"目标端副本内容修订已被外部修改（{it.new_file_id}）", 409)

    return {"verified": True}


# ---------------------------------------------------------------------------
# Per-File Resumable Upload & Checkpoint State Machine (§6.2, §6.3, T05, T11)
# ---------------------------------------------------------------------------


def _reconcile_remote_target_by_id(
    dst_drive: DriveStorage,
    *,
    file_id: str,
    expected_parent_id: str,
    expected_name: str | None,
    expected_size: int | None,
    expected_sha256: str | None,
    expected_permission_id: str,
    metrics: _RuntimeMetrics,
) -> dict[str, Any] | None:
    """Inspect ``file_id`` on Target B; return metadata ONLY if ownership, parent, size, and SHA-256 match (§6.2 rule 1)."""
    from .drive_account_migration import _has_external_sharing

    st_code, meta = _fetch_file_meta(dst_drive, file_id)
    if st_code == 404 or meta is None or meta.get("trashed") is True:
        return None
    if meta.get("ownedByMe") is False or meta.get("driveId") or _has_external_sharing(meta, expected_permission_id):
        raise _ItemTransferFailure("TARGET_ID_CONFLICT", "预生成目标文件 ID 归属或权限校验不符")
    if expected_parent_id and expected_parent_id not in (meta.get("parents") or []):
        raise _ItemTransferFailure("TARGET_ID_CONFLICT", "预生成目标文件父目录与暂存目录不匹配")
    if expected_name and str(meta.get("name") or "") != expected_name:
        raise _ItemTransferFailure("TARGET_ID_CONFLICT", "预生成目标文件名称与预期不符")
    if expected_size is None or not expected_sha256:
        return None
    if _parse_nonneg_int_or_none(meta.get("size")) != int(expected_size):
        return None

    rem_sha = str(meta.get("sha256Checksum") or "").strip().lower()
    if len(rem_sha) == 64:
        if rem_sha != expected_sha256.lower():
            return None
        return meta

    rb_sz, rb_sha, _ = _stream_readback_hash(
        dst_drive, file_id, expected_size=int(expected_size), metrics=metrics
    )
    if rb_sz == int(expected_size) and rb_sha.lower() == expected_sha256.lower():
        return meta
    return None


def _resumable_upload_attempt(
    store: Store,
    dst_drive: DriveStorage,
    *,
    attempt_id: str,
    new_file_id: str,
    staged_path: Path,
    target_size: int,
    target_digest: str,
    staged_parent_id: str,
    staged_remote_name: str,
    target_mime: str,
    app_properties: dict[str, str] | None,
    expected_permission_id: str,
    lease_ctx: _AccountMigrationLeaseContext,
    metrics: _RuntimeMetrics,
    chunk_bytes: int = DEFAULT_UPLOAD_CHUNK_BYTES,
    upload_hook: Callable[[str, int], None] | None = None,
) -> dict[str, Any]:
    """Upload ``staged_path`` via Drive Resumable Upload bound strictly to ``(attempt_id, new_file_id, target_size, target_digest)``."""
    step_bytes = max(
        RESUMABLE_CHUNK_GRANULARITY,
        (int(chunk_bytes) // RESUMABLE_CHUNK_GRANULARITY) * RESUMABLE_CHUNK_GRANULARITY,
    )

    with store.db_lock(), store.Session() as session:
        att = session.get(DriveAccountMigrationAttemptRow, attempt_id)
        if att is None:
            raise _ItemTransferFailure("ATTEMPT_MISSING", "上传尝试记录不存在")
        enc_ref = att.upload_session_ref

    session_uri: str | None = None
    offset = 0

    if enc_ref:
        try:
            session_uri = _validate_resumable_session_uri(dst_drive, decrypt_secret(enc_ref))
        except Exception:
            session_uri = None

    # 1. Probe existing resumable session if present (§6.3)
    if session_uri:
        lease_ctx.assert_alive_and_renew()
        try:
            probe = dst_drive._request(
                "PUT",
                session_uri,
                headers={"Content-Range": f"bytes */{target_size}", "Content-Length": "0"},
                content=b"",
                retryable=True,
            )
        except (_DriveTransportError, httpx.HTTPError) as exc:
            metrics.retry_count += 1
            rec = _reconcile_remote_target_by_id(
                dst_drive,
                file_id=new_file_id,
                expected_parent_id=staged_parent_id,
                expected_name=staged_remote_name,
                expected_size=target_size,
                expected_sha256=target_digest,
                expected_permission_id=expected_permission_id,
                metrics=metrics,
            )
            if rec is not None:
                return rec
            raise _ItemTransferFailure("UPLOAD_PROBE_TRANSPORT_ERROR", "探测上传会话网络中断") from exc

        if probe.status_code in {200, 201}:
            return dst_drive._json(probe)
        if probe.status_code == 308:
            offset = _parse_range_confirmed_offset(probe.headers.get("Range"))
            with store.db_lock(), store.Session.begin() as session:
                store.begin_immediate(session)
                lease_ctx.assert_fenced_in_session(session)
                att = session.get(DriveAccountMigrationAttemptRow, attempt_id)
                if att is not None:
                    att.confirmed_offset = offset
                    att.updated_at = utcnow()
        elif probe.status_code in {404, 410}:
            metrics.retry_count += 1
            # Session expired -> MUST reconcile by target ID before creating a fresh session (§6.3, T05)!
            rec = _reconcile_remote_target_by_id(
                dst_drive,
                file_id=new_file_id,
                expected_parent_id=staged_parent_id,
                expected_name=staged_remote_name,
                expected_size=target_size,
                expected_sha256=target_digest,
                expected_permission_id=expected_permission_id,
                metrics=metrics,
            )
            if rec is not None:
                return rec
            session_uri = None
            offset = 0
            with store.db_lock(), store.Session.begin() as session:
                store.begin_immediate(session)
                lease_ctx.assert_fenced_in_session(session)
                att = session.get(DriveAccountMigrationAttemptRow, attempt_id)
                if att is not None:
                    att.upload_session_ref = None
                    att.confirmed_offset = 0
                    att.updated_at = utcnow()
        elif probe.status_code in {401, 403}:
            raise _PauseAccountJobSignal(
                "DRIVE_ACCOUNT_REAUTH_REQUIRED",
                f"目标账号探测上传会话授权失效（HTTP {probe.status_code}）",
                target_state="paused",
            )
        else:
            raise _ItemTransferFailure(
                f"UPLOAD_PROBE_HTTP_{probe.status_code}",
                f"探测上传会话返回异常状态（HTTP {probe.status_code}）",
            )

    # 2. Initiate resumable session if needed (handling 409 by reconciling target ID!)
    if not session_uri:
        lease_ctx.assert_alive_and_renew()
        meta_body: dict[str, Any] = {
            "id": new_file_id,
            "name": staged_remote_name,
            "parents": [staged_parent_id],
            "mimeType": target_mime,
        }
        if app_properties is not None:
            meta_body["appProperties"] = dict(app_properties)

        init_resp = dst_drive._request(
            "POST",
            f"{dst_drive.upload_url}/files",
            params={"uploadType": "resumable", "fields": _DRIVE_ITEM_FIELDS},
            json_body=meta_body,
            headers={
                "X-Upload-Content-Type": target_mime,
                "X-Upload-Content-Length": str(target_size),
            },
            retryable=False,
        )
        if init_resp.status_code == 409:
            metrics.retry_count += 1
            rec = _reconcile_remote_target_by_id(
                dst_drive,
                file_id=new_file_id,
                expected_parent_id=staged_parent_id,
                expected_name=staged_remote_name,
                expected_size=target_size,
                expected_sha256=target_digest,
                expected_permission_id=expected_permission_id,
                metrics=metrics,
            )
            if rec is not None:
                return rec
            raise _ItemTransferFailure("TARGET_ID_CONFLICT", "目标文件 ID 已存在但内容或归属不匹配（HTTP 409）")
        if init_resp.status_code in {401, 403}:
            raise _PauseAccountJobSignal(
                "DRIVE_ACCOUNT_REAUTH_REQUIRED",
                f"目标账号上传授权失效（HTTP {init_resp.status_code}）",
            )
        if init_resp.status_code < 200 or init_resp.status_code >= 300:
            raise _ItemTransferFailure(
                f"UPLOAD_INIT_HTTP_{init_resp.status_code}",
                f"创建目标可续传会话失败（HTTP {init_resp.status_code}）",
            )
        loc = init_resp.headers.get("Location") or init_resp.headers.get("location") or ""
        session_uri = _validate_resumable_session_uri(dst_drive, loc)
        encrypted_uri = encrypt_secret(session_uri)
        with store.db_lock(), store.Session.begin() as session:
            store.begin_immediate(session)
            lease_ctx.assert_fenced_in_session(session)
            att = session.get(DriveAccountMigrationAttemptRow, attempt_id)
            if att is not None:
                att.upload_session_ref = encrypted_uri
                att.confirmed_offset = 0
                att.updated_at = utcnow()
        offset = 0

    if upload_hook is not None:
        upload_hook("after_session_ready", offset)

    # 3. Zero-byte file upload
    if target_size == 0:
        lease_ctx.assert_alive_and_renew()
        try:
            put_zero = dst_drive._request(
                "PUT",
                session_uri,
                headers={"Content-Range": "bytes */0", "Content-Length": "0"},
                content=b"",
                retryable=False,
            )
        except (_DriveTransportError, httpx.HTTPError) as exc:
            metrics.retry_count += 1
            rec = _reconcile_remote_target_by_id(
                dst_drive,
                file_id=new_file_id,
                expected_parent_id=staged_parent_id,
                expected_name=staged_remote_name,
                expected_size=0,
                expected_sha256=target_digest,
                expected_permission_id=expected_permission_id,
                metrics=metrics,
            )
            if rec is not None:
                return rec
            raise _ItemTransferFailure("UPLOAD_TRANSPORT_ERROR", "0 字节文件上传响应丢失且对账未落盘") from exc

        if put_zero.status_code in {200, 201}:
            return dst_drive._json(put_zero)
        if put_zero.status_code in {401, 403}:
            raise _PauseAccountJobSignal(
                "DRIVE_ACCOUNT_REAUTH_REQUIRED",
                f"目标账号上传授权失效（HTTP {put_zero.status_code}）",
                target_state="paused",
            )
        if put_zero.status_code == 409:
            rec = _reconcile_remote_target_by_id(
                dst_drive,
                file_id=new_file_id,
                expected_parent_id=staged_parent_id,
                expected_name=staged_remote_name,
                expected_size=0,
                expected_sha256=target_digest,
                expected_permission_id=expected_permission_id,
                metrics=metrics,
            )
            if rec is not None:
                return rec
        raise _ItemTransferFailure(
            f"UPLOAD_PUT_HTTP_{put_zero.status_code}",
            f"0 字节文件上传失败（HTTP {put_zero.status_code}）",
        )

    # 4. Stream chunks from staged_path starting at server-confirmed offset
    fd = os.open(staged_path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    with os.fdopen(fd, "rb") as fh:
        while offset < target_size:
            lease_ctx.assert_alive_and_renew()
            fh.seek(offset)
            to_send = min(step_bytes, target_size - offset)
            chunk = fh.read(to_send)
            if not chunk:
                raise _ItemTransferFailure("STAGED_TRUNCATED", "本地暂存文件读取提前结束")
            end_byte = offset + len(chunk) - 1
            hdrs = {
                "Content-Range": f"bytes {offset}-{end_byte}/{target_size}",
                "Content-Length": str(len(chunk)),
            }
            try:
                put_resp = dst_drive._request(
                    "PUT",
                    session_uri,
                    headers=hdrs,
                    content=chunk,
                    retryable=False,
                )
            except (_DriveTransportError, httpx.HTTPError) as exc:
                metrics.retry_count += 1
                metrics.upload_bytes += len(chunk)
                rec = _reconcile_remote_target_by_id(
                    dst_drive,
                    file_id=new_file_id,
                    expected_parent_id=staged_parent_id,
                    expected_name=staged_remote_name,
                    expected_size=target_size,
                    expected_sha256=target_digest,
                    expected_permission_id=expected_permission_id,
                    metrics=metrics,
                )
                if rec is not None:
                    return rec
                raise _ItemTransferFailure("UPLOAD_TRANSPORT_ERROR", "分块上传网络中断，待下次按偏移对账续传") from exc

            metrics.upload_bytes += len(chunk)

            if put_resp.status_code in {200, 201}:
                return dst_drive._json(put_resp)
            if put_resp.status_code in {401, 403}:
                raise _PauseAccountJobSignal(
                    "DRIVE_ACCOUNT_REAUTH_REQUIRED",
                    f"目标账号分块上传授权失效（HTTP {put_resp.status_code}）",
                    target_state="paused",
                )
            if put_resp.status_code == 308:
                next_off = _parse_range_confirmed_offset(put_resp.headers.get("Range"))
                offset = next_off if next_off > offset else (offset + len(chunk))
                with store.db_lock(), store.Session.begin() as session:
                    store.begin_immediate(session)
                    lease_ctx.assert_fenced_in_session(session)
                    att = session.get(DriveAccountMigrationAttemptRow, attempt_id)
                    if att is not None:
                        att.confirmed_offset = offset
                        att.updated_at = utcnow()
                if upload_hook is not None:
                    upload_hook("after_chunk_308", offset)
                continue
            if put_resp.status_code in {409, 500, 502, 503, 504}:
                metrics.retry_count += 1
                rec = _reconcile_remote_target_by_id(
                    dst_drive,
                    file_id=new_file_id,
                    expected_parent_id=staged_parent_id,
                    expected_name=staged_remote_name,
                    expected_size=target_size,
                    expected_sha256=target_digest,
                    expected_permission_id=expected_permission_id,
                    metrics=metrics,
                )
                if rec is not None:
                    return rec
            if put_resp.status_code in {404, 410}:
                metrics.retry_count += 1
                rec = _reconcile_remote_target_by_id(
                    dst_drive,
                    file_id=new_file_id,
                    expected_parent_id=staged_parent_id,
                    expected_name=staged_remote_name,
                    expected_size=target_size,
                    expected_sha256=target_digest,
                    expected_permission_id=expected_permission_id,
                    metrics=metrics,
                )
                if rec is not None:
                    return rec
                with store.db_lock(), store.Session.begin() as session:
                    store.begin_immediate(session)
                    lease_ctx.assert_fenced_in_session(session)
                    att = session.get(DriveAccountMigrationAttemptRow, attempt_id)
                    if att is not None:
                        att.upload_session_ref = None
                        att.confirmed_offset = 0
                        att.updated_at = utcnow()
                raise _ItemTransferFailure("UPLOAD_SESSION_EXPIRED", "可续传会话已过期（410），已清理会话待从零重传")

            raise _ItemTransferFailure(
                f"UPLOAD_PUT_HTTP_{put_resp.status_code}",
                f"分块上传失败（HTTP {put_resp.status_code}）",
            )

    rec = _reconcile_remote_target_by_id(
        dst_drive,
        file_id=new_file_id,
        expected_parent_id=staged_parent_id,
        expected_name=staged_remote_name,
        expected_size=target_size,
        expected_sha256=target_digest,
        expected_permission_id=expected_permission_id,
        metrics=metrics,
    )
    if rec is not None:
        return rec
    raise _ItemTransferFailure("UPLOAD_NOT_FINALIZED", "分块上传已完成但远端尚未返回完成元数据")
