"""Phase 1A local copy execution engine, controlled Vault key preparation, resumable upload
with pre-generated ID reconciliation, job lifecycle controls, and isolated target staged cleanup.

Specification: ``docs/specs/GOOGLE_DRIVE_CROSS_ACCOUNT_MIGRATION.md`` (§1.2–§1.3, §2, §3.1–§3.2,
§4.2, §6.2–§6.3, §7.2, §8; test cases T04, T05, T07, T11).
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import posixpath
import resource
import secrets
import shutil
import stat
import time
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote, urlsplit

import httpx
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from app.db import (
    DriveAccountMigrationAttemptRow,
    DriveAccountMigrationCommandRow,
    DriveAccountMigrationGuardRow,
    DriveAccountMigrationItemRow,
    DriveAccountMigrationJobRow,
    DriveAccountMigrationPreviewRow,
    DriveOutputLocationRow,
    DriveWorkspaceEntryRow,
    SettingRow,
    Store,
    utc_isoformat,
    utcnow,
)
from app.errors import APIError
from app.security import decrypt_secret, encrypt_secret

from . import (
    drive_crypto,
    drive_encrypted_reader,
    drive_encryption_config,
    native,
)
from .drive import FOLDER_MIME, DriveStorage, _DriveTransportError
from .drive_account_migration import (
    DEFAULT_LEASE_TTL_SECONDS,
    DEFAULT_PREVIEW_TTL_SECONDS,
    STAGING_RESERVED_DIR,
    _as_utc,
    _fetch_drive_about,
    _has_external_sharing,
    _parse_int_or_none,
    _parse_quota_info,
    _sha256_json,
    _store_of,
    _walk_subtree_files_readonly,
    acquire_job_lease,
    acquire_migration_guard_in_tx,
    detect_scope_drift_after_pause,
    list_folder_children_complete,
    public_migration_job,
    release_migration_guard_in_tx,
    renew_job_lease,
    require_migration_capability,
    sweep_expired_migration_previews,
    update_migration_guard_phase_in_tx,
    verify_physical_identity_unchanged,
)
from .drive_account_migration_jobs_db import (
    account_migration_staging_root_dir,
    compute_account_migration_item_counts,
    remove_account_migration_staging_directory,
    validate_staging_component,
)
from .drive_encrypted_reader import DriveEncryptedReader, RemoteObjectMeta
from .drive_encryption_migration import _drive_content_revision_drifted
from .drive_vault import (
    KEY_STATE_ACTIVE,
    KEY_STATE_DECRYPT_ONLY,
    DriveVaultError,
    DriveVaultStore,
    VaultKeyConflictError,
    VaultScope,
    VaultStateError,
)
from .repository import ModelLibraryRow, Repository
from .train_repository import TrainDatasetItemRow

STREAM_READ_BYTES = 64 * 1024
RESUMABLE_CHUNK_GRANULARITY = 256 * 1024
DEFAULT_UPLOAD_CHUNK_BYTES = 4 * RESUMABLE_CHUNK_GRANULARITY  # 1 MiB (multiple of 256 KiB)
DEFAULT_VPS_STAGING_SAFETY_MARGIN_BYTES = 64 * 1024 * 1024  # 64 MiB (§6.1)
DEFAULT_WORKSPACE_LOCK_TTL_SECONDS = 120.0

_DRIVE_ITEM_FIELDS = (
    "id,name,mimeType,size,quotaBytesUsed,md5Checksum,sha256Checksum,version,headRevisionId,"
    "parents,trashed,explicitlyTrashed,ownedByMe,shared,driveId,"
    "permissions(id,type,role,emailAddress),capabilities(canDownload,canTrash,canDelete,canEdit),"
    "appProperties,createdTime,modifiedTime"
)


# ---------------------------------------------------------------------------
# Internal Flow Signals & Exceptions
# ---------------------------------------------------------------------------


class _PauseAccountJobSignal(Exception):
    """Pause or yield signal preserving checkpoints and fencing state."""

    def __init__(self, code: str, message: str, *, target_state: str = "paused") -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.target_state = target_state


class _ItemDriftConflict(Exception):
    """Source or target drift detected for an item; isolates item without touching source A."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class _ItemTransferFailure(Exception):
    """Sanitized retryable/isolatable failure on a single item."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


# ---------------------------------------------------------------------------
# Bounded Resource & Staging Helpers (§1.3 rule 5, §3.2, T11)
# ---------------------------------------------------------------------------


@dataclass
class _RuntimeMetrics:
    download_bytes: int = 0
    upload_bytes: int = 0
    readback_bytes: int = 0
    retry_count: int = 0
    peak_rss_bytes: int = 0
    container_memory_current_bytes: int | None = None
    container_memory_peak_bytes: int | None = None
    peak_staging_bytes: int = 0
    peak_colab_staging_bytes: int = 0
    colab_download_bytes: int = 0
    colab_upload_bytes: int = 0

    @classmethod
    def from_progress(cls, prog: dict[str, Any] | None) -> _RuntimeMetrics:
        p = prog or {}
        return cls(
            download_bytes=int(p.get("download_bytes") or 0),
            upload_bytes=int(p.get("upload_bytes") or 0),
            readback_bytes=int(p.get("readback_bytes") or 0),
            retry_count=int(p.get("retry_count") or 0),
            peak_rss_bytes=int(p.get("peak_rss_bytes") or 0),
            container_memory_current_bytes=_parse_int_or_none(p.get("container_memory_current_bytes")),
            container_memory_peak_bytes=_parse_int_or_none(p.get("container_memory_peak_bytes")),
            peak_staging_bytes=int(p.get("peak_staging_bytes") or 0),
            peak_colab_staging_bytes=int(p.get("peak_colab_staging_bytes") or 0),
            colab_download_bytes=int(p.get("colab_download_bytes") or 0),
            colab_upload_bytes=int(p.get("colab_upload_bytes") or 0),
        )

    def sample_memory_and_staging(self, job_id: str) -> None:
        rss = _current_rss_bytes()
        if rss > self.peak_rss_bytes:
            self.peak_rss_bytes = rss
        cur_cg, peak_cg = _read_cgroup_memory_bytes()
        if cur_cg is not None:
            self.container_memory_current_bytes = cur_cg
            if self.container_memory_peak_bytes is None or cur_cg > self.container_memory_peak_bytes:
                self.container_memory_peak_bytes = cur_cg
        if peak_cg is not None:
            if self.container_memory_peak_bytes is None or peak_cg > self.container_memory_peak_bytes:
                self.container_memory_peak_bytes = peak_cg
        stg_bytes, _ = _measure_job_staging_usage(job_id)
        if stg_bytes > self.peak_staging_bytes:
            self.peak_staging_bytes = stg_bytes

    def to_progress_patch(self) -> dict[str, Any]:
        return {
            "download_bytes": self.download_bytes,
            "upload_bytes": self.upload_bytes,
            "readback_bytes": self.readback_bytes,
            "retry_count": self.retry_count,
            "peak_rss_bytes": self.peak_rss_bytes,
            "container_memory_current_bytes": self.container_memory_current_bytes,
            "container_memory_peak_bytes": self.container_memory_peak_bytes,
            "peak_staging_bytes": self.peak_staging_bytes,
            "peak_colab_staging_bytes": self.peak_colab_staging_bytes,
            "colab_download_bytes": self.colab_download_bytes,
            "colab_upload_bytes": self.colab_upload_bytes,
        }


def _current_rss_bytes() -> int:
    try:
        statm = Path("/proc/self/statm").read_text(encoding="ascii").split()
        if len(statm) >= 2:
            rss_pages = int(statm[1])
            page_sz = os.sysconf("SC_PAGE_SIZE")
            if rss_pages > 0 and page_sz > 0:
                return rss_pages * page_sz
    except Exception:
        pass
    try:
        ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(ru) * 1024
    except Exception:
        return 0


def _read_cgroup_memory_bytes() -> tuple[int | None, int | None]:
    cur_val: int | None = None
    peak_val: int | None = None
    for p in ("/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory/memory.usage_in_bytes"):
        try:
            raw = Path(p).read_text(encoding="ascii").strip()
            if raw.isdigit():
                cur_val = int(raw)
                break
        except OSError:
            continue
    for p in ("/sys/fs/cgroup/memory.peak", "/sys/fs/cgroup/memory/memory.max_usage_in_bytes"):
        try:
            raw = Path(p).read_text(encoding="ascii").strip()
            if raw.isdigit():
                peak_val = int(raw)
                break
        except OSError:
            continue
    return cur_val, peak_val


def _reject_symlink_strict(path: Path, label: str) -> None:
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return
    except OSError as exc:
        raise _ItemTransferFailure("STAGING_IO_ERROR", f"无法检查暂存路径 {label}：{exc.strerror or exc}") from exc
    if stat.S_ISLNK(st.st_mode):
        raise _ItemTransferFailure("STAGING_SYMLINK_REJECTED", f"拒绝符号链接暂存路径：{label}")


def _ensure_secure_staging_dir(path: Path, label: str) -> Path:
    _reject_symlink_strict(path, label)
    if not path.exists():
        os.mkdir(path, 0o700)
    _reject_symlink_strict(path, label)
    st = os.lstat(path)
    if not stat.S_ISDIR(st.st_mode):
        raise _ItemTransferFailure("STAGING_SECURITY_ERROR", f"暂存路径并非目录：{label}")
    if os.name != "nt":
        os.chmod(path, 0o700)
    return path


def _prepare_item_staging_dir(job_id: str, item_id: str) -> Path:
    try:
        safe_job = validate_staging_component(job_id, "job_id")
        safe_item = validate_staging_component(item_id, "item_id")
    except OSError as exc:
        raise _ItemTransferFailure("STAGING_PATH_INVALID", "非法的暂存标识，已拒绝越界路径") from exc

    base_data = account_migration_staging_root_dir().parent
    _reject_symlink_strict(base_data, "data_dir")
    base_data.mkdir(parents=True, exist_ok=True)
    _reject_symlink_strict(base_data, "data_dir")

    root = _ensure_secure_staging_dir(account_migration_staging_root_dir(), "migration-staging")
    jdir = _ensure_secure_staging_dir(root / safe_job, "job_staging_dir")
    idir = _ensure_secure_staging_dir(jdir / safe_item, "item_staging_dir")

    root_resolved = root.resolve()
    idir_resolved = idir.resolve()
    try:
        idir_resolved.relative_to(root_resolved)
    except ValueError as exc:
        raise _ItemTransferFailure("STAGING_PATH_ESCAPE", "检测到暂存目录越界，已阻断") from exc
    return idir


def _cleanup_item_staging(job_id: str, item_id: str) -> None:
    with contextlib.suppress(OSError):
        safe_job = validate_staging_component(job_id, "job_id")
        safe_item = validate_staging_component(item_id, "item_id")
        remove_account_migration_staging_directory(
            account_migration_staging_root_dir() / safe_job / safe_item
        )


def _cleanup_job_staging(job_id: str) -> None:
    with contextlib.suppress(OSError):
        safe_job = validate_staging_component(job_id, "job_id")
        remove_account_migration_staging_directory(account_migration_staging_root_dir() / safe_job)


def _measure_job_staging_usage(job_id: str) -> tuple[int, int]:
    try:
        safe_job = validate_staging_component(job_id, "job_id")
    except OSError:
        return 0, 0
    jdir = account_migration_staging_root_dir() / safe_job
    if not jdir.exists() or jdir.is_symlink() or not jdir.is_dir():
        return 0, 0
    total_bytes = 0
    file_count = 0
    for dirpath, dirnames, filenames in os.walk(jdir, followlinks=False):
        dp = Path(dirpath)
        dirnames[:] = [d for d in dirnames if not (dp / d).is_symlink()]
        for fn in filenames:
            fp = dp / fn
            try:
                st = os.lstat(fp)
                if stat.S_ISREG(st.st_mode):
                    total_bytes += int(st.st_size)
                    file_count += 1
            except OSError:
                continue
    return total_bytes, file_count


def _reconcile_job_local_staging(job_id: str, *, expect_empty: bool) -> dict[str, Any]:
    if expect_empty:
        _cleanup_job_staging(job_id)
    rem_bytes, rem_files = _measure_job_staging_usage(job_id)
    has_snap_leak = False
    try:
        safe_job = validate_staging_component(job_id, "job_id")
        jdir = account_migration_staging_root_dir() / safe_job
        if jdir.is_dir() and not jdir.is_symlink():
            for dirpath, _dirnames, filenames in os.walk(jdir, followlinks=False):
                for fn in filenames:
                    if fn in {"source.snap", "plain.snap"}:
                        has_snap_leak = True
                        with contextlib.suppress(OSError):
                            os.unlink(Path(dirpath) / fn)
    except OSError:
        pass
    if has_snap_leak:
        rem_bytes, rem_files = _measure_job_staging_usage(job_id)
    return {
        "reconciled": (rem_files == 0 if expect_empty else not has_snap_leak),
        "remaining_files": rem_files,
        "remaining_bytes": rem_bytes,
        "snap_leaks_detected": has_snap_leak,
    }


def _check_local_disk_budget(
    *,
    required_bytes: int,
    safety_margin_bytes: int = DEFAULT_VPS_STAGING_SAFETY_MARGIN_BYTES,
    disk_usage_fn: Callable[[Path], Any] | None = None,
) -> tuple[bool, int]:
    root = account_migration_staging_root_dir()
    base = root if root.exists() else root.parent
    base.mkdir(parents=True, exist_ok=True)
    fn = disk_usage_fn or shutil.disk_usage
    usage = fn(base)
    free_bytes = int(getattr(usage, "free", 0))
    need = max(0, int(required_bytes)) + max(0, int(safety_margin_bytes))
    return free_bytes >= need, free_bytes


def _hash_regular_file_streaming(path: Path) -> tuple[int, str, str]:
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    st = os.fstat(fd)
    if not stat.S_ISREG(st.st_mode):
        os.close(fd)
        raise _ItemTransferFailure("STAGING_SECURITY_ERROR", "暂存目标不是普通文件")
    h_sha = hashlib.sha256()
    h_md5 = hashlib.md5()
    total = 0
    with os.fdopen(fd, "rb") as fh:
        while True:
            chunk = fh.read(STREAM_READ_BYTES)
            if not chunk:
                break
            h_sha.update(chunk)
            h_md5.update(chunk)
            total += len(chunk)
    return total, h_sha.hexdigest(), h_md5.hexdigest()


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
        lease_ttl_seconds: int = DEFAULT_LEASE_TTL_SECONDS,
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

    def assert_fenced_in_session(self, session, *, allowed_states: tuple[str, ...] = ("preparing", "running")) -> DriveAccountMigrationJobRow:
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


# ---------------------------------------------------------------------------
# Controlled Key Preparation (§3.1, T04)
# ---------------------------------------------------------------------------


def prepare_job_keys(
    store_or_repo,
    owner_id: str,
    job_id: str,
    *,
    lease_ctx: _AccountMigrationLeaseContext,
    vault: DriveVaultStore | None = None,
    fault_hook: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Prepare required historical ``decrypt_only`` keys on Target B with crash-safe DB intent (§3.1).

    Invariants:
    - Records DB intent & ``pre_existing_target_key_ids`` BEFORE writing B's Vault.
    - Never imports keys in ``reencrypt_all`` mode; verifies B active key isolation.
    - Preserves B's existing ``active_key_id`` and ``backup_confirmed`` flags untouched.
    - Never deletes imported ``decrypt_only`` keys on later cancel/rollback; records ``added_readonly_key_ids``.
    """
    store = _store_of(store_or_repo)
    vstore = vault or DriveVaultStore()
    lease_ctx.assert_alive_and_renew()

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
        src_acct = str(job.source_account_id)
        dst_acct = str(job.target_account_id)
        subdir = str(job.subdir)
        opts = dict(job.options_json or {})
        existing_kp = dict(job.key_prep_json or {})

        # Verify policy_version has not drifted on A or B
        src_scope = VaultScope(owner_id, src_acct, subdir)
        dst_scope = VaultScope(owner_id, dst_acct, subdir)
        src_cfg_row = session.get(SettingRow, drive_encryption_config.config_setting_id(src_scope))
        dst_cfg_row = session.get(SettingRow, drive_encryption_config.config_setting_id(dst_scope))
        cur_src_pv = int((src_cfg_row.data or {}).get("policy_version") or 0) if src_cfg_row else 0
        cur_dst_pv = int((dst_cfg_row.data or {}).get("policy_version") or 0) if dst_cfg_row else 0
        if "source_encryption" in scope_doc and cur_src_pv != int(
            (scope_doc.get("source_encryption") or {}).get("policy_version") or 0
        ):
            raise _PauseAccountJobSignal("POLICY_VERSION_CONFLICT", "源账号加密策略版本已变化，迁移已暂停")
        if "target_encryption" in scope_doc and cur_dst_pv != int(
            (scope_doc.get("target_encryption") or {}).get("policy_version") or 0
        ):
            raise _PauseAccountJobSignal("POLICY_VERSION_CONFLICT", "目标账号加密策略版本已变化，迁移已暂停")

    enc_mode = str(opts.get("encryption_mode") or "preserve")
    expected_dst_kid = existing_kp.get("expected_target_active_key_id") or scope_doc.get("target_active_key_id")
    required_src_kids = list(
        existing_kp.get("required_source_key_ids") or scope_doc.get("required_source_key_ids") or []
    )
    planned_imports = (
        list(existing_kp.get("planned_import_key_ids") or scope_doc.get("keys_to_import") or [])
        if enc_mode in {"preserve", "encrypt_plaintext_only"}
        else []
    )

    try:
        dst_status_before = vstore.get_status(dst_scope)
        src_status_before = vstore.get_status(src_scope)
    except (DriveVaultError, drive_crypto.InvalidKeyError) as exc:
        raise _PauseAccountJobSignal("VAULT_CORRUPT", f"密钥环校验失败：{str(exc)[:140]}") from exc

    if expected_dst_kid or enc_mode in {"encrypt_plaintext_only", "reencrypt_all"}:
        if dst_status_before.active_key_id != expected_dst_kid:
            raise _PauseAccountJobSignal(
                "KEY_VERSION_CHANGED",
                "目标账号活动密钥在预演后已发生变化，已安全暂停迁移",
            )
        if enc_mode in {"encrypt_plaintext_only", "reencrypt_all"}:
            act_info = next(
                (k for k in dst_status_before.keys if k.key_id == dst_status_before.active_key_id), None
            )
            if act_info is None or not act_info.backup_confirmed:
                raise _PauseAccountJobSignal("MISSING_KEY", "目标账号活动密钥未完成备份确认")

    if enc_mode == "reencrypt_all":
        src_all_kids = {k.key_id for k in src_status_before.keys}
        if dst_status_before.active_key_id and dst_status_before.active_key_id in src_all_kids:
            raise _PauseAccountJobSignal(
                "KEY_ISOLATION_VIOLATION",
                "reencrypt_all 要求目标活动密钥不在源账号密钥集合内",
            )

    # Preserve baseline target keys recorded before any attempt so crash recovery reports exact net additions!
    pre_existing_kids = (
        list(existing_kp["pre_existing_target_key_ids"])
        if "pre_existing_target_key_ids" in existing_kp
        else sorted(k.key_id for k in dst_status_before.keys)
    )

    # Step 1: Record intent in DB BEFORE touching Vault file (§3.1 rule 3)
    with store.db_lock(), store.Session.begin() as session:
        store.begin_immediate(session)
        job = lease_ctx.assert_fenced_in_session(session)
        job.key_prep_json = {
            **existing_kp,
            "intent_recorded_at": existing_kp.get("intent_recorded_at") or utc_isoformat(utcnow()),
            "encryption_mode": enc_mode,
            "pre_existing_target_key_ids": pre_existing_kids,
            "planned_import_key_ids": planned_imports,
            "required_source_key_ids": required_src_kids,
            "expected_target_active_key_id": expected_dst_kid,
            "keys_ready": False,
        }
        job.updated_at = utcnow()

    if fault_hook is not None:
        fault_hook("after_key_intent_recorded")

    # Step 2: Atomic local Vault write (short lock ordered by scope_digest, zero network I/O)
    try:
        copy_summary = vstore.copy_keys_as_decrypt_only(src_scope, dst_scope, required_src_kids)
    except VaultKeyConflictError as exc:
        raise _PauseAccountJobSignal("KEY_FINGERPRINT_CONFLICT", str(exc)[:180]) from exc
    except VaultStateError as exc:
        raise _PauseAccountJobSignal("TARGET_KEY_PENDING", str(exc)[:180]) from exc
    except (DriveVaultError, drive_crypto.InvalidKeyError) as exc:
        raise _PauseAccountJobSignal("MISSING_KEY", f"导入目标只读密钥失败：{str(exc)[:160]}") from exc

    if fault_hook is not None:
        fault_hook("after_vault_file_written")

    # Step 3: Readback verification & mark keys_ready=True in DB
    dst_status_after = vstore.get_status(dst_scope)
    usable_after = {
        k.key_id for k in dst_status_after.keys if k.state in {KEY_STATE_ACTIVE, KEY_STATE_DECRYPT_ONLY}
    }
    if not set(required_src_kids).issubset(usable_after):
        raise _PauseAccountJobSignal("MISSING_KEY", "目标密钥环回读验证未包含全部所需历史读钥")
    if expected_dst_kid and dst_status_after.active_key_id != expected_dst_kid:
        raise _PauseAccountJobSignal("KEY_VERSION_CHANGED", "目标密钥环活动密钥在准备期间发生变化")

    all_after_kids = {k.key_id for k in dst_status_after.keys}
    added_readonly = sorted(all_after_kids - set(pre_existing_kids))

    final_kp = {
        "intent_recorded_at": existing_kp.get("intent_recorded_at") or utc_isoformat(utcnow()),
        "verified_at": utc_isoformat(utcnow()),
        "encryption_mode": enc_mode,
        "pre_existing_target_key_ids": pre_existing_kids,
        "planned_import_key_ids": planned_imports,
        "required_source_key_ids": required_src_kids,
        "imported_key_ids": copy_summary["imported_key_ids"],
        "already_present_key_ids": copy_summary["already_present_key_ids"],
        "added_readonly_key_ids": added_readonly,
        "expected_target_active_key_id": expected_dst_kid,
        "target_key_ids": sorted(usable_after),
        "keys_ready": True,
    }
    with store.db_lock(), store.Session.begin() as session:
        store.begin_immediate(session)
        job = lease_ctx.assert_fenced_in_session(session)
        job.key_prep_json = final_kp
        job.updated_at = utcnow()

    return final_kp


# ---------------------------------------------------------------------------
# Target B Isolated Staging Directory Verification & Creation (§1.2, §4.2)
# ---------------------------------------------------------------------------


def _create_verified_target_folder(
    dst_drive: DriveStorage,
    *,
    parent_id: str,
    name: str,
    prealloc_id: str,
    app_properties: dict[str, str],
    expected_permission_id: str,
) -> dict[str, Any]:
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


def _ensure_target_isolated_staging_dir(
    store: Store,
    dst_drive: DriveStorage,
    *,
    owner_id: str,
    job_id: str,
    lease_ctx: _AccountMigrationLeaseContext,
) -> tuple[str, str]:
    """Verify/create ``AI-Studio/<owner>/<subdir>/_migration_staging/<job_id>`` on Target B (§1.2, §4.2).

    Returns ``(subdir_folder_id, staging_job_folder_id)``.
    Blocks with ``TARGET_DRIFTED`` if any previously missing segment unexpectedly appeared from outside this job!
    """
    lease_ctx.assert_alive_and_renew()
    with store.db_lock(), store.Session() as session:
        job = session.scalar(
            select(DriveAccountMigrationJobRow).where(
                DriveAccountMigrationJobRow.id == job_id,
                DriveAccountMigrationJobRow.owner_id == owner_id,
            )
        )
        if job is None:
            raise APIError("NOT_FOUND", "迁移作业不存在", 404)
        tgt_identity = dict(job.target_identity_json or {})
        pub_guard = dict(job.publish_guard_json or {})
        subdir = str(job.subdir)

    expected_pid = str(tgt_identity.get("permission_id") or "")
    frozen_folders = dict(tgt_identity.get("folders") or {})
    created_folders: dict[str, str] = dict(pub_guard.get("created_folders") or {})
    planned_folders: dict[str, str] = dict(pub_guard.get("planned_folders") or {})

    chain = [
        ("ai_studio_id", "AI-Studio"),
        ("owner_folder_id", owner_id),
        ("subdir_folder_id", subdir),
    ]

    cur_parent = "root"
    resolved_ids: dict[str, str] = {}

    for key_name, seg_name in chain:
        lease_ctx.assert_alive_and_renew()
        children = list_folder_children_complete(
            dst_drive, cur_parent, include_trashed=False, name_filter=seg_name
        )
        non_folders = [c for c in children if c.get("mimeType") != FOLDER_MIME]
        folders = [c for c in children if c.get("mimeType") == FOLDER_MIME]
        if non_folders or len(folders) > 1:
            raise _PauseAccountJobSignal(
                "TARGET_DRIFTED",
                f"目标账号目录层级「{seg_name}」存在同名冲突，请重新预演",
            )

        frozen_fid = frozen_folders.get(key_name)
        if frozen_fid:
            if not folders or str(folders[0].get("id") or "") != str(frozen_fid):
                raise _PauseAccountJobSignal(
                    "TARGET_DRIFTED",
                    f"目标账号已验证目录「{seg_name}」缺失或 ID 已变化，已停止迁移",
                )
            node = folders[0]
            if (
                node.get("ownedByMe") is False
                or node.get("driveId")
                or _has_external_sharing(node, expected_pid)
            ):
                raise _PauseAccountJobSignal(
                    "SHARED_TARGET_BLOCKED",
                    f"目标账号目录「{seg_name}」权限或归属已变化，已阻断",
                )
            resolved_ids[key_name] = str(frozen_fid)
            cur_parent = str(frozen_fid)
            continue

        # Segment was missing at preview time (§1.2)
        known_job_fid = created_folders.get(key_name) or planned_folders.get(key_name)
        if folders:
            found = folders[0]
            found_id = str(found.get("id") or "")
            ap = found.get("appProperties") if isinstance(found.get("appProperties"), dict) else {}
            if found_id != known_job_fid and ap.get("cgs_mig_job") != job_id:
                raise _PauseAccountJobSignal(
                    "TARGET_DRIFTED",
                    f"目标账号在预演后意外出现非本作业创建的同名目录「{seg_name}」，必须重新预演",
                )
            if (
                found.get("ownedByMe") is False
                or found.get("driveId")
                or _has_external_sharing(found, expected_pid)
            ):
                raise _PauseAccountJobSignal(
                    "SHARED_TARGET_BLOCKED",
                    f"目标账号目录「{seg_name}」存在外部共享或归属异常",
                )
            created_folders[key_name] = found_id
            resolved_ids[key_name] = found_id
            cur_parent = found_id
            continue

        prealloc = planned_folders.get(key_name) or _generate_single_file_id(dst_drive)
        planned_folders[key_name] = prealloc
        with store.db_lock(), store.Session.begin() as session:
            store.begin_immediate(session)
            j = lease_ctx.assert_fenced_in_session(session)
            j.publish_guard_json = {
                **(j.publish_guard_json or {}),
                "planned_folders": dict(planned_folders),
                "created_folders": dict(created_folders),
            }
            j.updated_at = utcnow()

        created_node = _create_verified_target_folder(
            dst_drive,
            parent_id=cur_parent,
            name=seg_name,
            prealloc_id=prealloc,
            app_properties={"cgs_mig_created": "1", "cgs_mig_job": job_id},
            expected_permission_id=expected_pid,
        )
        fid = str(created_node["id"])
        created_folders[key_name] = fid
        resolved_ids[key_name] = fid
        cur_parent = fid

    subdir_fid = resolved_ids["subdir_folder_id"]

    # Verify or create <subdir>/_migration_staging
    stg_root_hits = list_folder_children_complete(
        dst_drive, subdir_fid, include_trashed=False, name_filter=STAGING_RESERVED_DIR
    )
    if len(stg_root_hits) > 1 or any(h.get("mimeType") != FOLDER_MIME for h in stg_root_hits):
        raise _PauseAccountJobSignal(
            "RESERVED_STAGING_CONFLICT",
            f"目标目录「{STAGING_RESERVED_DIR}」存在重名或非目录冲突",
        )
    if stg_root_hits:
        stg_root_node = stg_root_hits[0]
        ap = stg_root_node.get("appProperties") if isinstance(stg_root_node.get("appProperties"), dict) else {}
        if ap.get("studio_migration_staging") != "1":
            raise _PauseAccountJobSignal(
                "RESERVED_STAGING_CONFLICT",
                f"目标账号存在非本系统创建的同名保留目录「{STAGING_RESERVED_DIR}」，已阻断",
            )
        if (
            stg_root_node.get("ownedByMe") is False
            or stg_root_node.get("driveId")
            or _has_external_sharing(stg_root_node, expected_pid)
        ):
            raise _PauseAccountJobSignal("SHARED_TARGET_BLOCKED", "目标隔离暂存根目录存在共享或归属异常")
        stg_root_id = str(stg_root_node["id"])
    else:
        prealloc_stg = planned_folders.get("staging_root_id") or _generate_single_file_id(dst_drive)
        planned_folders["staging_root_id"] = prealloc_stg
        with store.db_lock(), store.Session.begin() as session:
            store.begin_immediate(session)
            j = lease_ctx.assert_fenced_in_session(session)
            j.publish_guard_json = {
                **(j.publish_guard_json or {}),
                "planned_folders": dict(planned_folders),
                "created_folders": dict(created_folders),
            }
            j.updated_at = utcnow()
        stg_root_node = _create_verified_target_folder(
            dst_drive,
            parent_id=subdir_fid,
            name=STAGING_RESERVED_DIR,
            prealloc_id=prealloc_stg,
            app_properties={"studio_migration_staging": "1", "cgs_mig_created": "1", "cgs_mig_job": job_id},
            expected_permission_id=expected_pid,
        )
        stg_root_id = str(stg_root_node["id"])
        created_folders["staging_root_id"] = stg_root_id

    # Verify or create <subdir>/_migration_staging/<job_id>
    job_stg_hits = list_folder_children_complete(
        dst_drive, stg_root_id, include_trashed=False, name_filter=job_id
    )
    if len(job_stg_hits) > 1 or any(h.get("mimeType") != FOLDER_MIME for h in job_stg_hits):
        raise _PauseAccountJobSignal("RESERVED_STAGING_CONFLICT", "作业隔离暂存子目录存在冲突")
    if job_stg_hits:
        job_stg_node = job_stg_hits[0]
        ap = job_stg_node.get("appProperties") if isinstance(job_stg_node.get("appProperties"), dict) else {}
        if ap.get("studio_migration_staging") != "1" or ap.get("cgs_mig_job") not in {job_id, None}:
            raise _PauseAccountJobSignal("RESERVED_STAGING_CONFLICT", "作业隔离暂存目录标记不匹配")
        if (
            job_stg_node.get("ownedByMe") is False
            or job_stg_node.get("driveId")
            or _has_external_sharing(job_stg_node, expected_pid)
        ):
            raise _PauseAccountJobSignal("SHARED_TARGET_BLOCKED", "作业隔离暂存目录存在共享权限")
        job_stg_id = str(job_stg_node["id"])
    else:
        prealloc_job_stg = planned_folders.get("staging_job_folder_id") or _generate_single_file_id(dst_drive)
        planned_folders["staging_job_folder_id"] = prealloc_job_stg
        with store.db_lock(), store.Session.begin() as session:
            store.begin_immediate(session)
            j = lease_ctx.assert_fenced_in_session(session)
            j.publish_guard_json = {
                **(j.publish_guard_json or {}),
                "planned_folders": dict(planned_folders),
                "created_folders": dict(created_folders),
            }
            j.updated_at = utcnow()
        job_stg_node = _create_verified_target_folder(
            dst_drive,
            parent_id=stg_root_id,
            name=job_id,
            prealloc_id=prealloc_job_stg,
            app_properties={"studio_migration_staging": "1", "cgs_mig_created": "1", "cgs_mig_job": job_id},
            expected_permission_id=expected_pid,
        )
        job_stg_id = str(job_stg_node["id"])
        created_folders["staging_job_folder_id"] = job_stg_id

    with store.db_lock(), store.Session.begin() as session:
        store.begin_immediate(session)
        j = lease_ctx.assert_fenced_in_session(session)
        j.publish_guard_json = {
            **(j.publish_guard_json or {}),
            "planned_folders": dict(planned_folders),
            "created_folders": dict(created_folders),
            "resolved_target_folders": resolved_ids,
            "staging_root_id": stg_root_id,
            "staging_job_folder_id": job_stg_id,
        }
        j.updated_at = utcnow()

    return subdir_fid, job_stg_id


# ---------------------------------------------------------------------------
# Source & Verified-Target Drift Inspection (§4.2, §6.2, §6.3, T07)
# ---------------------------------------------------------------------------


def _verify_source_item_unchanged(
    src_drive: DriveStorage,
    item: DriveAccountMigrationItemRow,
    *,
    expected_permission_id: str,
) -> dict[str, Any]:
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
    if item.source_size is not None and _parse_int_or_none(meta.get("size")) not in {None, int(item.source_size)}:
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
        if it.target_size is not None and _parse_int_or_none(meta_b.get("size")) != int(it.target_size):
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
    if _parse_int_or_none(meta.get("size")) != int(expected_size):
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


def _process_single_colab_cpu_item(
    store: Store,
    *,
    owner_id: str,
    job_id: str,
    item_id: str,
    src_drive: DriveStorage,
    dst_drive: DriveStorage,
    src_scope: VaultScope,
    dst_scope: VaultScope,
    src_permission_id: str,
    dst_permission_id: str,
    staging_job_folder_id: str,
    vault_store: DriveVaultStore,
    src_keyring: dict[str, bytes],
    dst_keyring: dict[str, bytes],
    dst_active_kid: str | None,
    dst_active_mk: bytes | None,
    lease_ctx: _AccountMigrationLeaseContext,
    metrics: _RuntimeMetrics,
    colab_manager: Any,
    upload_chunk_bytes: int = DEFAULT_UPLOAD_CHUNK_BYTES,
    checkpoint_hook: Callable[[str, DriveAccountMigrationItemRow], None] | None = None,
    upload_hook: Callable[[str, int], None] | None = None,
) -> DriveAccountMigrationItemRow:
    """Execute one ``effective_transport == 'colab_cpu'`` item via exclusive CPU relay + VPS independent verification (§3.3, §6.2, §6.3, T05, T10, T11)."""
    from .drive_account_migration_colab import (
        DEFAULT_UPLOAD_SESSION_LIFETIME_SECONDS,
        RelaySecretBundle,
        _ColabPreemptedRetryable,
        stream_decrypt_verify_drive_container,
    )

    if colab_manager is None:
        raise _PauseAccountJobSignal(
            "COLAB_RUNTIME_UNAVAILABLE",
            "当前作业缺少已确认的 Colab CPU 中转执行器，已暂停迁移；可切换至本机直传或重新授权后恢复",
            target_state="paused",
        )

    def _fire(stage: str, row: DriveAccountMigrationItemRow) -> None:
        if checkpoint_hook is not None:
            checkpoint_hook(stage, row)

    preemption_retries = 0
    while True:
        with store.db_lock(), store.Session() as session:
            item = session.get(DriveAccountMigrationItemRow, item_id)
            assert item is not None
            latest_att = session.scalar(
                select(DriveAccountMigrationAttemptRow)
                .where(DriveAccountMigrationAttemptRow.item_id == item_id)
                .order_by(DriveAccountMigrationAttemptRow.attempt.desc())
                .limit(1)
            )

        imeta = dict(item.meta_json or {})
        crypto_op = str(imeta.get("crypto_op") or ("cipher_passthrough" if item.source_encrypted else "plain_copy"))
        logical_relpath = str(imeta.get("logical_relpath") or item.source_relpath or "")
        mime_type = str(imeta.get("mime_type") or "application/octet-stream")
        is_target_encrypted = crypto_op in {"cipher_passthrough", "seal_plaintext", "reencrypt_ciphertext"}

        # 0. Reconcile existing active attempt first (§6.2 rule 1, §6.3, T05)
        active_attempt: DriveAccountMigrationAttemptRow | None = None
        if latest_att is not None and latest_att.state in {"active", "uploaded"}:
            att_meta = dict(latest_att.meta_json or {})
            staged_name_prev = str(att_meta.get("staged_remote_name") or imeta.get("staged_remote_name") or "")
            if latest_att.new_file_id and latest_att.target_digest and latest_att.target_size is not None:
                rec_meta = _reconcile_remote_target_by_id(
                    dst_drive,
                    file_id=latest_att.new_file_id,
                    expected_parent_id=staging_job_folder_id,
                    expected_name=staged_name_prev or None,
                    expected_size=int(latest_att.target_size),
                    expected_sha256=latest_att.target_digest,
                    expected_permission_id=dst_permission_id,
                    metrics=metrics,
                )
                if rec_meta is not None:
                    with store.db_lock(), store.Session.begin() as session:
                        store.begin_immediate(session)
                        lease_ctx.assert_fenced_in_session(session)
                        row = session.get(DriveAccountMigrationItemRow, item_id)
                        att = session.get(DriveAccountMigrationAttemptRow, latest_att.id)
                        assert row is not None and att is not None
                        att.upload_session_ref = None
                        att.confirmed_offset = int(latest_att.target_size)
                        att.state = "uploaded"
                        att.updated_at = utcnow()
                        row.new_file_id = latest_att.new_file_id
                        row.target_digest = latest_att.target_digest
                        row.target_size = latest_att.target_size
                        row.target_version = str(rec_meta.get("version") or "") or row.target_version
                        row.target_origin = "created"
                        row.checkpoint = "uploaded"
                        row.updated_at = utcnow()
                        item = row
                        active_attempt = att

            if active_attempt is None:
                if latest_att.target_digest and latest_att.target_size is not None:
                    # Only reuse VM-staged bytes if they live on the CURRENT active live CPU instance!
                    same_live_vm = bool(
                        colab_manager.active_instance_id is not None
                        and not colab_manager._is_current_stopping()
                        and att_meta.get("colab_instance_id") == colab_manager.active_instance_id
                        and att_meta.get("stage_execution_id")
                    )
                    if same_live_vm:
                        active_attempt = latest_att
                    else:
                        # VM was preempted/recreated or switched channel -> staged ciphertext lost!
                        # NEVER reuse old offset on a new ciphertext/session (§6.3, T05)!
                        cancel_code = _cancel_resumable_session_best_effort(dst_drive, latest_att.upload_session_ref)
                        _cleanup_item_staging(job_id, item.id)
                        metrics.retry_count += 1
                        with store.db_lock(), store.Session.begin() as session:
                            store.begin_immediate(session)
                            lease_ctx.assert_fenced_in_session(session)
                            old_att = session.get(DriveAccountMigrationAttemptRow, latest_att.id)
                            row = session.get(DriveAccountMigrationItemRow, item_id)
                            assert old_att is not None and row is not None
                            had_inflight = bool(old_att.upload_session_ref)
                            old_att.state = "abandoned_inflight" if had_inflight else "superseded"
                            old_att.upload_session_ref = None
                            old_att.staged_path = None
                            old_att.meta_json = {
                                **(old_att.meta_json or {}),
                                "frozen_reason": "colab_vm_staged_bytes_lost",
                                "legacy_file_id": old_att.new_file_id,
                                "session_cancel_http_status": cancel_code,
                            }
                            old_att.updated_at = utcnow()
                            row.checkpoint = "pending"
                            row.new_file_id = None
                            row.target_digest = None
                            row.updated_at = utcnow()
                            item = row
                else:
                    active_attempt = latest_att

        try:
            # ---- Step 1: pending -> id_allocated ----
            if active_attempt is None or item.checkpoint == "pending":
                lease_ctx.assert_alive_and_renew()
                _fire("before_id_allocated", item)
                _verify_source_item_unchanged(src_drive, item, expected_permission_id=src_permission_id)

                if active_attempt is not None and active_attempt.new_file_id:
                    pregen_id = active_attempt.new_file_id
                    staged_remote_name = str(
                        (active_attempt.meta_json or {}).get("staged_remote_name")
                        or (
                            posixpath.basename(item.target_path or "")
                            if is_target_encrypted and (item.target_path or "").endswith(".cgsenc")
                            else f"stg-{uuid.uuid4().hex}"
                        )
                    )
                    attempt_id = active_attempt.id
                else:
                    pregen_id = _generate_single_file_id(dst_drive)
                    if is_target_encrypted:
                        enc_fname = (
                            posixpath.basename(item.target_path)
                            if (latest_att is None and item.target_path and item.target_path.endswith(".cgsenc"))
                            else drive_crypto.generate_encrypted_filename()
                        )
                        staged_remote_name = enc_fname
                        parent_dir = posixpath.dirname(item.target_path or "")
                        new_target_path = f"{parent_dir}/{enc_fname}" if parent_dir else enc_fname
                    else:
                        staged_remote_name = f"stg-{uuid.uuid4().hex}"
                        new_target_path = item.target_path

                    next_num = (int(latest_att.attempt) + 1) if latest_att is not None else 1
                    now_ts = utcnow()
                    new_att = DriveAccountMigrationAttemptRow(
                        id=uuid.uuid4().hex,
                        item_id=item.id,
                        job_id=job_id,
                        owner_id=owner_id,
                        attempt=next_num,
                        lease_epoch=lease_ctx.lease_epoch,
                        new_file_id=pregen_id,
                        target_digest=None,
                        target_size=None,
                        staged_path=None,
                        upload_session_ref=None,
                        confirmed_offset=0,
                        state="active",
                        meta_json={
                            "transport": "colab_cpu",
                            "staged_parent_id": staging_job_folder_id,
                            "staged_remote_name": staged_remote_name,
                        },
                        created_at=now_ts,
                        updated_at=now_ts,
                    )
                    with store.db_lock(), store.Session.begin() as session:
                        store.begin_immediate(session)
                        lease_ctx.assert_fenced_in_session(session)
                        session.add(new_att)
                        row = session.get(DriveAccountMigrationItemRow, item_id)
                        assert row is not None
                        imeta["staged_parent_id"] = staging_job_folder_id
                        imeta["staged_remote_name"] = staged_remote_name
                        row.new_file_id = pregen_id
                        row.target_parent_id = staging_job_folder_id
                        row.target_path = new_target_path
                        row.target_origin = "created"
                        row.meta_json = dict(imeta)
                        row.checkpoint = "id_allocated"
                        row.updated_at = now_ts
                        session.flush()
                        active_attempt = new_att
                        attempt_id = new_att.id
                        item = row
                _fire("after_id_allocated", item)
            else:
                attempt_id = active_attempt.id

            assert active_attempt is not None
            staged_remote_name = str(
                (active_attempt.meta_json or {}).get("staged_remote_name") or imeta.get("staged_remote_name") or ""
            )

            # ---- Step 2: id_allocated -> staged (Colab CPU Stage 1: download + seal/reencrypt) ----
            if item.checkpoint == "id_allocated":
                lease_ctx.assert_alive_and_renew()
                _fire("before_staged", item)

                inst, lease, _ = colab_manager.ensure_exclusive_instance(
                    assert_alive_fn=lease_ctx.assert_alive_and_renew
                )
                meta_before = _verify_source_item_unchanged(
                    src_drive, item, expected_permission_id=src_permission_id
                )

                # Build minimal per-file master key dict (§3.3, T10):
                # - plain_copy / cipher_passthrough: ZERO keys
                # - seal_plaintext: ONLY B's active key
                # - reencrypt_ciphertext: ONLY this file's A read key + B's active key
                stage1_keys: dict[str, bytes] = {}
                src_kid_for_stage1: str | None = None
                dst_kid_for_stage1: str | None = None
                if crypto_op == "seal_plaintext":
                    if dst_active_mk is None or not dst_active_kid:
                        raise _PauseAccountJobSignal("MISSING_KEY", "目标账号活动密钥不可用，已暂停迁移")
                    dst_kid_for_stage1 = dst_active_kid
                    stage1_keys[dst_active_kid] = dst_active_mk
                elif crypto_op == "reencrypt_ciphertext":
                    if dst_active_mk is None or not dst_active_kid:
                        raise _PauseAccountJobSignal("MISSING_KEY", "目标账号活动密钥不可用，已暂停迁移")
                    src_kid = str(item.source_key_id or "").strip().lower()
                    if not src_kid or src_kid not in src_keyring:
                        raise _ItemTransferFailure("MISSING_KEY", f"源账号密钥环缺少历史读钥（{src_kid or 'unknown'}）")
                    src_kid_for_stage1 = src_kid
                    dst_kid_for_stage1 = dst_active_kid
                    stage1_keys[src_kid] = src_keyring[src_kid]
                    stage1_keys[dst_active_kid] = dst_active_mk

                extra_meta: dict[str, Any] = {}
                created_ts = imeta.get("created_time") or imeta.get("modified_time")
                if isinstance(created_ts, str) and created_ts:
                    extra_meta["created_at"] = created_ts

                stage_exec_id = str(uuid.uuid4())
                src_access_token = src_drive._access_token()
                stage1_payload: dict[str, Any] = {
                    "lease_id": str(lease["id"]),
                    "job_id": job_id,
                    "item_id": item.id,
                    "attempt": int(active_attempt.attempt),
                    "action": "stage_item",
                    "crypto_op": crypto_op,
                    "requires_crypto": crypto_op in {"seal_plaintext", "reencrypt_ciphertext"},
                    "old_file_id": item.old_file_id,
                    "category": item.category,
                    "logical_relpath": logical_relpath,
                    "mime_type": mime_type,
                    "source_key_id": src_kid_for_stage1 or item.source_key_id,
                    "target_key_id": dst_kid_for_stage1,
                    "expected_source_size": _parse_int_or_none(meta_before.get("size")),
                    "expected_source_md5": str(meta_before.get("md5Checksum") or "").strip().lower() or None,
                    "expected_source_sha256": str(meta_before.get("sha256Checksum") or "").strip().lower() or None,
                    "expected_plain_size": item.plain_size,
                    "expected_plain_sha256": item.plain_sha256,
                    "plugin_archive": bool(imeta.get("plugin_archive")),
                    "expected_archive_sha256": imeta.get("expected_archive_sha256"),
                    "expected_model_sha256": imeta.get("expected_model_sha256"),
                    "expected_dataset_sha256": imeta.get("expected_dataset_sha256"),
                    "extra_meta": extra_meta or None,
                }
                stage1_bundle = RelaySecretBundle(
                    lease_id=str(lease["id"]),
                    execution_id=stage_exec_id,
                    job_id=job_id,
                    item_id=item.id,
                    attempt=int(active_attempt.attempt),
                    action="stage_item",
                    crypto_op=crypto_op,
                    source_access_token=src_access_token,
                    source_key_id=src_kid_for_stage1,
                    target_key_id=dst_kid_for_stage1,
                    keys=stage1_keys,
                )

                def _refresh_src_token(prev_tok: str | None) -> str:
                    try:
                        return src_drive._access_token(failed_token=prev_tok)
                    except Exception as exc:  # noqa: BLE001
                        raise _PauseAccountJobSignal(
                            "DRIVE_ACCOUNT_REAUTH_REQUIRED",
                            "源盘访问令牌刷新失败或已被撤销，已停止下发凭据并暂停迁移",
                            target_state="paused",
                        ) from exc

                stage1_res = colab_manager.run_remote_execution(
                    payload=stage1_payload,
                    secret_bundle=stage1_bundle,
                    terminal_states=frozenset({"staged"}),
                    assert_alive_fn=lease_ctx.assert_alive_and_renew,
                    refresh_source_token_fn=_refresh_src_token,
                )
                if colab_manager.peak_colab_staging_bytes > metrics.peak_colab_staging_bytes:
                    metrics.peak_colab_staging_bytes = colab_manager.peak_colab_staging_bytes

                if stage1_res.get("state") != "staged":
                    colab_manager.cleanup_remote_execution_best_effort(stage_exec_id)
                    err_code = str(stage1_res.get("error_code") or "COLAB_STAGE_FAILED")
                    err_msg = str(stage1_res.get("error_message") or "Colab CPU 暂存处理失败")
                    if err_code in {"INSUFFICIENT_COLAB_DISK", "DRIVE_ACCOUNT_REAUTH_REQUIRED", "LEASE_LOST"}:
                        raise _PauseAccountJobSignal(err_code, err_msg, target_state="paused")
                    if err_code == "SOURCE_DRIFTED":
                        raise _ItemDriftConflict("SOURCE_DRIFTED", err_msg)
                    raise _ItemTransferFailure(err_code, err_msg)

                # Re-verify Source A post-download to detect mid-read mutations (§6.2 rule 2)
                try:
                    meta_after = _verify_source_item_unchanged(
                        src_drive, item, expected_permission_id=src_permission_id
                    )
                except Exception:
                    colab_manager.cleanup_remote_execution_best_effort(stage_exec_id)
                    raise

                dl_sha_rep = str(stage1_res.get("source_sha256") or "").strip().lower()
                dl_md5_rep = str(stage1_res.get("source_md5") or "").strip().lower()
                if (
                    _drive_content_revision_drifted(
                        str(meta_before.get("version") or "") or None,
                        str(meta_before.get("headRevisionId") or "") or None,
                        meta_after,
                    )
                    or (meta_after.get("md5Checksum") and dl_md5_rep and str(meta_after["md5Checksum"]).lower() != dl_md5_rep)
                    or (meta_after.get("sha256Checksum") and dl_sha_rep and str(meta_after["sha256Checksum"]).lower() != dl_sha_rep)
                ):
                    colab_manager.cleanup_remote_execution_best_effort(stage_exec_id)
                    raise _ItemDriftConflict("SOURCE_DRIFTED", "源文件在云端读取期间发生漂移修改，已隔离")

                dl_bytes = max(0, int(stage1_res.get("source_bytes_downloaded") or 0))
                metrics.download_bytes += dl_bytes
                metrics.colab_download_bytes += dl_bytes
                metrics.retry_count += max(0, int(stage1_res.get("retry_count") or 0))

                target_size = int(stage1_res["target_size"])
                target_sha256 = str(stage1_res["target_sha256"]).strip().lower()
                target_md5 = str(stage1_res.get("target_md5") or "").strip().lower()
                plain_size = _parse_int_or_none(stage1_res.get("plain_size"))
                plain_sha256 = str(stage1_res.get("plain_sha256") or "").strip().lower() or None
                final_target_kid = str(stage1_res.get("target_key_id") or "") or (item.target_key_id if is_target_encrypted else None)
                if stage1_res.get("logical_relpath"):
                    logical_relpath = str(stage1_res["logical_relpath"])

                with store.db_lock(), store.Session.begin() as session:
                    store.begin_immediate(session)
                    lease_ctx.assert_fenced_in_session(session)
                    att = session.get(DriveAccountMigrationAttemptRow, attempt_id)
                    row = session.get(DriveAccountMigrationItemRow, item_id)
                    assert att is not None and row is not None
                    att.target_digest = target_sha256
                    att.target_size = target_size
                    att.staged_path = None  # Staged on exclusive Colab VM, never VPS local disk!
                    att.meta_json = {
                        **(att.meta_json or {}),
                        "transport": "colab_cpu",
                        "colab_instance_id": str(inst["id"]),
                        "colab_lease_id": str(lease["id"]),
                        "stage_execution_id": stage_exec_id,
                    }
                    att.updated_at = utcnow()

                    imeta["target_md5"] = target_md5
                    imeta["logical_relpath"] = logical_relpath
                    row.plain_size = plain_size
                    row.plain_sha256 = plain_sha256
                    row.target_digest = target_sha256
                    row.target_size = target_size
                    row.target_key_id = final_target_kid
                    row.meta_json = dict(imeta)
                    row.checkpoint = "staged"
                    row.updated_at = utcnow()
                    session.flush()
                    active_attempt = att
                    item = row
                _fire("after_staged", item)

            # ---- Step 3: staged -> uploaded (Host creates B session + Colab CPU Stage 2 upload) ----
            if item.checkpoint == "staged":
                lease_ctx.assert_alive_and_renew()
                _fire("before_uploaded", item)
                assert item.new_file_id is not None and item.target_size is not None and item.target_digest is not None

                with store.db_lock(), store.Session() as session:
                    att_cur = session.get(DriveAccountMigrationAttemptRow, attempt_id)
                att_cur_meta = dict((att_cur.meta_json if att_cur else None) or {})
                stage_exec_id = str(att_cur_meta.get("stage_execution_id") or "")

                existing_remote = _reconcile_remote_target_by_id(
                    dst_drive,
                    file_id=item.new_file_id,
                    expected_parent_id=staging_job_folder_id,
                    expected_name=staged_remote_name,
                    expected_size=int(item.target_size),
                    expected_sha256=item.target_digest,
                    expected_permission_id=dst_permission_id,
                    metrics=metrics,
                )
                if existing_remote is not None:
                    colab_manager.cleanup_remote_execution_best_effort(stage_exec_id)
                    uploaded_meta = existing_remote
                else:
                    # Verify same live VM still holds stage_execution_id
                    if (
                        not stage_exec_id
                        or colab_manager.active_instance_id is None
                        or colab_manager._is_current_stopping()
                        or att_cur_meta.get("colab_instance_id") != colab_manager.active_instance_id
                    ):
                        raise _ColabPreemptedRetryable("云端暂存所在 Colab CPU 实例已变化，需重新拉起暂存")

                    # Per-file Target B quota check before upload (§6.1)
                    about_b = _fetch_drive_about(dst_drive)
                    quota_b = _parse_quota_info(about_b)
                    if quota_b["status"] in {"unavailable", "incomplete"}:
                        raise _PauseAccountJobSignal(
                            "TARGET_QUOTA_UNVERIFIABLE",
                            "无法核验目标账号 B 的实时剩余存储配额，已安全暂停",
                            target_state="paused",
                        )
                    if quota_b["status"] == "known" and int(quota_b.get("free_bytes") or 0) < int(item.target_size):
                        raise _PauseAccountJobSignal(
                            "TARGET_QUOTA_INSUFFICIENT",
                            f"目标账号 B 可用配额不足（可用 {quota_b.get('free_bytes')} B，当前文件需 {item.target_size} B），已安全暂停",
                            target_state="paused",
                        )
                    if quota_b.get("max_upload_size") is not None and int(item.target_size) > int(quota_b["max_upload_size"]):
                        colab_manager.cleanup_remote_execution_best_effort(stage_exec_id)
                        raise _ItemTransferFailure("MAX_UPLOAD_SIZE_EXCEEDED", "单文件大小超过目标 Drive 上传上限")

                    if is_target_encrypted:
                        assert item.target_key_id is not None and item.category is not None
                        target_mime = drive_crypto.DRIVE_ENCRYPTED_MIME
                        target_props = drive_crypto.build_drive_app_properties(item.category, item.target_key_id)
                    else:
                        target_mime = mime_type
                        target_props = None

                    uploaded_meta_candidate: dict[str, Any] | None = None
                    for _sess_round in range(2):
                        with store.db_lock(), store.Session() as session:
                            att_s = session.get(DriveAccountMigrationAttemptRow, attempt_id)
                        enc_ref = att_s.upload_session_ref if att_s else None
                        session_uri: str | None = None
                        resume_existing_session = False

                        if enc_ref:
                            with contextlib.suppress(Exception):
                                session_uri = _validate_resumable_session_uri(dst_drive, decrypt_secret(enc_ref))

                        if session_uri:
                            lease_ctx.assert_alive_and_renew()
                            try:
                                probe = dst_drive._request(
                                    "PUT",
                                    session_uri,
                                    headers={"Content-Range": f"bytes */{int(item.target_size)}", "Content-Length": "0"},
                                    content=b"",
                                    retryable=True,
                                )
                                if probe.status_code in {200, 201}:
                                    uploaded_meta_candidate = dst_drive._json(probe)
                                    colab_manager.cleanup_remote_execution_best_effort(stage_exec_id)
                                    break
                                if probe.status_code == 308:
                                    off_p = _parse_range_confirmed_offset(probe.headers.get("Range"))
                                    resume_existing_session = True
                                    with store.db_lock(), store.Session.begin() as session:
                                        store.begin_immediate(session)
                                        lease_ctx.assert_fenced_in_session(session)
                                        att_u = session.get(DriveAccountMigrationAttemptRow, attempt_id)
                                        if att_u is not None:
                                            att_u.confirmed_offset = off_p
                                            att_u.updated_at = utcnow()
                                elif probe.status_code in {404, 410}:
                                    metrics.retry_count += 1
                                    rec = _reconcile_remote_target_by_id(
                                        dst_drive,
                                        file_id=item.new_file_id,
                                        expected_parent_id=staging_job_folder_id,
                                        expected_name=staged_remote_name,
                                        expected_size=int(item.target_size),
                                        expected_sha256=item.target_digest,
                                        expected_permission_id=dst_permission_id,
                                        metrics=metrics,
                                    )
                                    if rec is not None:
                                        uploaded_meta_candidate = rec
                                        colab_manager.cleanup_remote_execution_best_effort(stage_exec_id)
                                        break
                                    session_uri = None
                                    with store.db_lock(), store.Session.begin() as session:
                                        store.begin_immediate(session)
                                        lease_ctx.assert_fenced_in_session(session)
                                        att_u = session.get(DriveAccountMigrationAttemptRow, attempt_id)
                                        if att_u is not None:
                                            att_u.upload_session_ref = None
                                            att_u.confirmed_offset = 0
                                            att_u.updated_at = utcnow()
                            except (_DriveTransportError, httpx.HTTPError):
                                resume_existing_session = True

                        if not session_uri:
                            lease_ctx.assert_alive_and_renew()
                            meta_body: dict[str, Any] = {
                                "id": item.new_file_id,
                                "name": staged_remote_name,
                                "parents": [staging_job_folder_id],
                                "mimeType": target_mime,
                            }
                            if target_props is not None:
                                meta_body["appProperties"] = dict(target_props)

                            init_resp = dst_drive._request(
                                "POST",
                                f"{dst_drive.upload_url}/files",
                                params={"uploadType": "resumable", "fields": _DRIVE_ITEM_FIELDS},
                                json_body=meta_body,
                                headers={
                                    "X-Upload-Content-Type": target_mime,
                                    "X-Upload-Content-Length": str(int(item.target_size)),
                                },
                                retryable=False,
                            )
                            if init_resp.status_code in {401, 403}:
                                raise _PauseAccountJobSignal(
                                    "DRIVE_ACCOUNT_REAUTH_REQUIRED",
                                    f"目标账号 B 上传凭据已失效（HTTP {init_resp.status_code}），已立即暂停",
                                    target_state="paused",
                                )
                            if init_resp.status_code == 409:
                                metrics.retry_count += 1
                                rec = _reconcile_remote_target_by_id(
                                    dst_drive,
                                    file_id=item.new_file_id,
                                    expected_parent_id=staging_job_folder_id,
                                    expected_name=staged_remote_name,
                                    expected_size=int(item.target_size),
                                    expected_sha256=item.target_digest,
                                    expected_permission_id=dst_permission_id,
                                    metrics=metrics,
                                )
                                if rec is not None:
                                    uploaded_meta_candidate = rec
                                    colab_manager.cleanup_remote_execution_best_effort(stage_exec_id)
                                    break
                                colab_manager.cleanup_remote_execution_best_effort(stage_exec_id)
                                raise _ItemTransferFailure("TARGET_ID_CONFLICT", "预生成目标文件 ID 在目标端冲突（HTTP 409）")
                            if init_resp.status_code not in {200, 201}:
                                raise _ItemTransferFailure(
                                    f"UPLOAD_INIT_HTTP_{init_resp.status_code}",
                                    f"创建目标端单文件上传会话失败（HTTP {init_resp.status_code}）",
                                )
                            session_uri = _validate_resumable_session_uri(
                                dst_drive, init_resp.headers.get("Location") or ""
                            )
                            created_dt = utcnow()
                            expires_dt = created_dt + timedelta(seconds=DEFAULT_UPLOAD_SESSION_LIFETIME_SECONDS)
                            enc_session = encrypt_secret(session_uri)
                            with store.db_lock(), store.Session.begin() as session:
                                store.begin_immediate(session)
                                lease_ctx.assert_fenced_in_session(session)
                                att_u = session.get(DriveAccountMigrationAttemptRow, attempt_id)
                                assert att_u is not None
                                att_u.upload_session_ref = enc_session
                                att_u.confirmed_offset = 0
                                att_u.meta_json = {
                                    **(att_u.meta_json or {}),
                                    "upload_session_created_at": utc_isoformat(created_dt),
                                    "upload_session_expires_at": utc_isoformat(expires_dt),
                                }
                                att_u.updated_at = created_dt

                        inst_u, lease_u, _ = colab_manager.ensure_exclusive_instance(
                            assert_alive_fn=lease_ctx.assert_alive_and_renew
                        )
                        if str(inst_u["id"]) != att_cur_meta.get("colab_instance_id"):
                            raise _ColabPreemptedRetryable("上传启动前实例已切换，重新拉起暂存")

                        upload_exec_id = str(uuid.uuid4())
                        stage2_payload = {
                            "lease_id": str(lease_u["id"]),
                            "job_id": job_id,
                            "item_id": item.id,
                            "attempt": int(active_attempt.attempt),
                            "action": "upload_staged",
                            "crypto_op": crypto_op,
                            "requires_crypto": False,
                            "stage_execution_id": stage_exec_id,
                            "expected_target_size": int(item.target_size),
                            "expected_target_sha256": item.target_digest,
                            "resume_existing_session": resume_existing_session,
                            "upload_chunk_bytes": upload_chunk_bytes,
                        }
                        stage2_bundle = RelaySecretBundle(
                            lease_id=str(lease_u["id"]),
                            execution_id=upload_exec_id,
                            job_id=job_id,
                            item_id=item.id,
                            attempt=int(active_attempt.attempt),
                            action="upload_staged",
                            crypto_op=crypto_op,
                            target_upload_url=session_uri,
                            keys={},
                        )

                        def _on_remote_offset(confirmed_off: int) -> None:
                            with store.db_lock(), store.Session.begin() as s_off:
                                store.begin_immediate(s_off)
                                lease_ctx.assert_fenced_in_session(s_off)
                                a_off = s_off.get(DriveAccountMigrationAttemptRow, attempt_id)
                                if a_off is not None and confirmed_off > int(a_off.confirmed_offset or 0):
                                    a_off.confirmed_offset = confirmed_off
                                    a_off.updated_at = utcnow()
                            if upload_hook is not None and confirmed_off > 0:
                                upload_hook(item.old_file_id, confirmed_off)

                        stage2_res = colab_manager.run_remote_execution(
                            payload=stage2_payload,
                            secret_bundle=stage2_bundle,
                            terminal_states=frozenset({"completed"}),
                            assert_alive_fn=lease_ctx.assert_alive_and_renew,
                            on_offset_fn=_on_remote_offset,
                        )
                        colab_manager.cleanup_remote_execution_best_effort(upload_exec_id)

                        if stage2_res.get("state") == "completed":
                            colab_manager.cleanup_remote_execution_best_effort(stage_exec_id)
                            sent_b = max(0, int(stage2_res.get("upload_bytes_sent") or int(item.target_size)))
                            metrics.upload_bytes += sent_b
                            metrics.colab_upload_bytes += sent_b
                            metrics.retry_count += max(0, int(stage2_res.get("retry_count") or 0))
                            up_doc = stage2_res.get("upload_result")
                            uploaded_meta_candidate = up_doc if isinstance(up_doc, dict) else {}
                            break

                        # Stage 2 failed -> ALWAYS reconcile by pre-generated target ID first (lost 200 response)!
                        metrics.retry_count += 1
                        rec_after = _reconcile_remote_target_by_id(
                            dst_drive,
                            file_id=item.new_file_id,
                            expected_parent_id=staging_job_folder_id,
                            expected_name=staged_remote_name,
                            expected_size=int(item.target_size),
                            expected_sha256=item.target_digest,
                            expected_permission_id=dst_permission_id,
                            metrics=metrics,
                        )
                        if rec_after is not None:
                            colab_manager.cleanup_remote_execution_best_effort(stage_exec_id)
                            uploaded_meta_candidate = rec_after
                            break

                        err_c2 = str(stage2_res.get("error_code") or "COLAB_UPLOAD_FAILED")
                        err_m2 = str(stage2_res.get("error_message") or "Colab CPU 分块上传失败")
                        if err_c2 == "UPLOAD_SESSION_EXPIRED" and _sess_round == 0:
                            # Session expired while staged file is STILL intact on the same VM -> recreate session once!
                            with store.db_lock(), store.Session.begin() as session:
                                store.begin_immediate(session)
                                lease_ctx.assert_fenced_in_session(session)
                                att_u = session.get(DriveAccountMigrationAttemptRow, attempt_id)
                                if att_u is not None:
                                    att_u.upload_session_ref = None
                                    att_u.confirmed_offset = 0
                                    att_u.updated_at = utcnow()
                            continue

                        if err_c2 in {"STAGED_FILE_MISSING", "STAGED_DIGEST_MISMATCH"}:
                            cancel_code = _cancel_resumable_session_best_effort(
                                dst_drive, att_s.upload_session_ref if att_s else None
                            )
                            colab_manager.cleanup_remote_execution_best_effort(stage_exec_id)
                            with store.db_lock(), store.Session.begin() as session:
                                store.begin_immediate(session)
                                lease_ctx.assert_fenced_in_session(session)
                                att_u = session.get(DriveAccountMigrationAttemptRow, attempt_id)
                                row_u = session.get(DriveAccountMigrationItemRow, item_id)
                                if att_u is not None:
                                    att_u.state = "abandoned_inflight"
                                    att_u.upload_session_ref = None
                                    att_u.staged_path = None
                                    att_u.meta_json = {
                                        **(att_u.meta_json or {}),
                                        "frozen_reason": err_c2.lower(),
                                        "legacy_file_id": att_u.new_file_id,
                                        "session_cancel_http_status": cancel_code,
                                    }
                                    att_u.updated_at = utcnow()
                                if row_u is not None:
                                    row_u.checkpoint = "pending"
                                    row_u.new_file_id = None
                                    row_u.target_digest = None
                                    row_u.updated_at = utcnow()
                            raise _ItemTransferFailure(err_c2, err_m2)

                        raise _ItemTransferFailure(err_c2, err_m2)

                    if uploaded_meta_candidate is None:
                        raise _ItemTransferFailure("UPLOAD_NOT_FINALIZED", "云端分块上传未确认完成")
                    uploaded_meta = uploaded_meta_candidate

                with store.db_lock(), store.Session.begin() as session:
                    store.begin_immediate(session)
                    lease_ctx.assert_fenced_in_session(session)
                    att = session.get(DriveAccountMigrationAttemptRow, attempt_id)
                    row = session.get(DriveAccountMigrationItemRow, item_id)
                    assert att is not None and row is not None
                    att.upload_session_ref = None
                    att.confirmed_offset = int(item.target_size)
                    att.state = "uploaded"
                    att.updated_at = utcnow()
                    row.target_version = str(uploaded_meta.get("version") or "") or row.target_version
                    row.checkpoint = "uploaded"
                    row.updated_at = utcnow()
                    session.flush()
                    item = row
                _fire("after_uploaded", item)

            # ---- Step 4: uploaded -> verified (Independent VPS Verification — §6.2 rule 5) ----
            if item.checkpoint == "uploaded":
                lease_ctx.assert_alive_and_renew()
                _fire("before_verified", item)
                assert item.new_file_id is not None and item.target_size is not None and item.target_digest is not None

                meta_a = _verify_source_item_unchanged(
                    src_drive, item, expected_permission_id=src_permission_id
                )
                st_t, meta_t = _fetch_file_meta(dst_drive, item.new_file_id)
                if st_t != 200 or meta_t is None or meta_t.get("trashed") is True:
                    raise _ItemTransferFailure("VERIFY_TARGET_MISSING", "远端目标文件缺失或已被移入回收站")
                if meta_t.get("ownedByMe") is False or meta_t.get("driveId") or _has_external_sharing(meta_t, dst_permission_id):
                    raise _ItemTransferFailure("SHARED_TARGET_BLOCKED", "远端目标文件归属或共享权限校验未通过")
                if staging_job_folder_id not in (meta_t.get("parents") or []):
                    raise _ItemTransferFailure("VERIFY_PARENT_MISMATCH", "远端目标文件不在预期隔离暂存目录内")
                if staged_remote_name and str(meta_t.get("name") or "") != staged_remote_name:
                    raise _ItemTransferFailure("VERIFY_NAME_MISMATCH", "远端目标文件名称与登记暂存标识不符")
                if _parse_int_or_none(meta_t.get("size")) != int(item.target_size):
                    raise _ItemTransferFailure("VERIFY_SIZE_MISMATCH", "远端目标文件字节长度校验失败")

                exp_md5 = str(imeta.get("target_md5") or "").strip().lower()
                rem_md5 = str(meta_t.get("md5Checksum") or "").strip().lower()
                if exp_md5 and rem_md5 and exp_md5 != rem_md5:
                    raise _ItemTransferFailure("VERIFY_MD5_MISMATCH", "远端目标文件 MD5 校验失败")

                verified_plain_size = item.plain_size
                verified_plain_sha256 = item.plain_sha256

                if crypto_op == "plain_copy":
                    src_sz_a = _parse_int_or_none(meta_a.get("size"))
                    if src_sz_a is not None and src_sz_a != int(item.target_size):
                        raise _ItemTransferFailure("VERIFY_SIZE_MISMATCH", "目标明文大小与源盘独立复核不一致")
                    src_sha_a = str(meta_a.get("sha256Checksum") or "").strip().lower()
                    if len(src_sha_a) != 64:
                        _, src_sha_a, _ = _stream_readback_hash(
                            src_drive, item.old_file_id, expected_size=src_sz_a, metrics=metrics
                        )
                    if src_sha_a.lower() != item.target_digest.lower():
                        raise _ItemTransferFailure("VERIFY_SHA256_MISMATCH", "worker 报告摘要与源盘独立复核摘要不符")

                    rem_sha = str(meta_t.get("sha256Checksum") or "").strip().lower()
                    if len(rem_sha) == 64:
                        if rem_sha != src_sha_a.lower():
                            raise _ItemTransferFailure("VERIFY_SHA256_MISMATCH", "目标端 SHA-256 与源盘摘要不符")
                    else:
                        rb_sz, rb_sha, rb_md5 = _stream_readback_hash(
                            dst_drive, item.new_file_id, expected_size=int(item.target_size), metrics=metrics
                        )
                        if rb_sz != int(item.target_size) or rb_sha.lower() != src_sha_a.lower():
                            raise _ItemTransferFailure("VERIFY_READBACK_SHA256_MISMATCH", "目标端流式回读 SHA-256 校验失败")
                        if exp_md5 and rb_md5.lower() != exp_md5:
                            raise _ItemTransferFailure("VERIFY_READBACK_MD5_MISMATCH", "目标端流式回读 MD5 校验失败")
                    verified_plain_size = int(item.target_size)
                    verified_plain_sha256 = src_sha_a.lower()

                elif crypto_op == "cipher_passthrough":
                    assert item.target_key_id is not None and item.category is not None
                    exp_props = drive_crypto.build_drive_app_properties(item.category, item.target_key_id)
                    act_props = meta_t.get("appProperties") if isinstance(meta_t.get("appProperties"), dict) else {}
                    if act_props != exp_props:
                        raise _ItemTransferFailure("VERIFY_APP_PROPERTIES_MISMATCH", "远端密文 appProperties 与预期不符")

                    src_sz_a = _parse_int_or_none(meta_a.get("size"))
                    src_sha_a = str(meta_a.get("sha256Checksum") or "").strip().lower()
                    if len(src_sha_a) != 64:
                        _, src_sha_a, _ = _stream_readback_hash(
                            src_drive, item.old_file_id, expected_size=src_sz_a, metrics=metrics
                        )

                    # Full chunk-by-chunk AEAD streaming verification of B on VPS using B's Vault keyring (§6.2 rule 3 & 5)
                    b_opened, rb_sz, rb_sha, rb_md5 = stream_decrypt_verify_drive_container(
                        dst_drive,
                        item.new_file_id,
                        dst_keyring,
                        expected_container_size=int(item.target_size),
                        metrics=metrics,
                    )
                    if rb_sz != int(item.target_size) or rb_sha.lower() != src_sha_a.lower() or rb_sha.lower() != item.target_digest.lower():
                        raise _ItemTransferFailure("VERIFY_SHA256_MISMATCH", "透传容器字节摘要独立复核不一致")
                    if exp_md5 and rb_md5.lower() != exp_md5:
                        raise _ItemTransferFailure("VERIFY_READBACK_MD5_MISMATCH", "透传容器回读 MD5 校验失败")
                    if (
                        b_opened.header.key_id_hex != item.target_key_id
                        or b_opened.metadata.cat != item.category
                        or b_opened.metadata.relpath != logical_relpath
                    ):
                        raise _ItemTransferFailure("VERIFY_ENCRYPTED_HEADER_FAILED", "透传密文认证头独立复核不一致")
                    verified_plain_size = int(b_opened.metadata.plain_size)
                    verified_plain_sha256 = str(b_opened.metadata.plain_sha256)

                elif crypto_op in {"seal_plaintext", "reencrypt_ciphertext"}:
                    assert item.target_key_id is not None and item.category is not None
                    if dst_active_mk is None or dst_active_kid != item.target_key_id:
                        raise _PauseAccountJobSignal("MISSING_KEY", "独立复核时目标活动密钥不可用或已变化")
                    exp_props = drive_crypto.build_drive_app_properties(item.category, item.target_key_id)
                    act_props = meta_t.get("appProperties") if isinstance(meta_t.get("appProperties"), dict) else {}
                    if act_props != exp_props:
                        raise _ItemTransferFailure("VERIFY_APP_PROPERTIES_MISMATCH", "远端密文 appProperties 与预期不符")

                    # Derive VPS-trusted plaintext digest from Source A without trusting worker report (§6.2 rule 5)!
                    if crypto_op == "seal_plaintext":
                        trusted_plain_size = _parse_int_or_none(meta_a.get("size")) or 0
                        src_sha_a = str(meta_a.get("sha256Checksum") or "").strip().lower()
                        if len(src_sha_a) == 64:
                            trusted_plain_sha = src_sha_a
                        else:
                            trusted_plain_size, trusted_plain_sha, _ = _stream_readback_hash(
                                src_drive, item.old_file_id, expected_size=trusted_plain_size, metrics=metrics
                            )
                        trusted_cat = str(item.category)
                        trusted_rel = logical_relpath
                    else:
                        a_opened, _, _, _ = stream_decrypt_verify_drive_container(
                            src_drive,
                            item.old_file_id,
                            src_keyring,
                            expected_container_size=_parse_int_or_none(meta_a.get("size")),
                            metrics=metrics,
                        )
                        trusted_plain_size = int(a_opened.metadata.plain_size)
                        trusted_plain_sha = str(a_opened.metadata.plain_sha256)
                        trusted_cat = str(a_opened.metadata.cat)
                        trusted_rel = str(a_opened.metadata.relpath)

                    # Independently read back & decrypt every AEAD chunk of Target B on VPS!
                    b_opened, rb_sz, rb_sha, rb_md5 = stream_decrypt_verify_drive_container(
                        dst_drive,
                        item.new_file_id,
                        {dst_active_kid: dst_active_mk},
                        expected_container_size=int(item.target_size),
                        metrics=metrics,
                    )
                    if rb_sz != int(item.target_size) or rb_sha.lower() != item.target_digest.lower():
                        raise _ItemTransferFailure("VERIFY_READBACK_SHA256_MISMATCH", "云端封装容器存储字节与预期摘要不一致")
                    rem_sha = str(meta_t.get("sha256Checksum") or "").strip().lower()
                    if len(rem_sha) == 64 and rem_sha != rb_sha.lower():
                        raise _ItemTransferFailure("VERIFY_SHA256_MISMATCH", "目标端元数据 SHA-256 与回读字节不一致")
                    if exp_md5 and rb_md5.lower() != exp_md5:
                        raise _ItemTransferFailure("VERIFY_READBACK_MD5_MISMATCH", "云端封装容器回读 MD5 校验失败")
                    if (
                        b_opened.header.key_id_hex != dst_active_kid
                        or int(b_opened.metadata.plain_size) != int(trusted_plain_size)
                        or not secrets.compare_digest(b_opened.metadata.plain_sha256.lower(), trusted_plain_sha.lower())
                        or b_opened.metadata.cat != trusted_cat
                        or b_opened.metadata.relpath != trusted_rel
                    ):
                        raise _ItemTransferFailure(
                            "VERIFY_PLAINTEXT_DIGEST_MISMATCH",
                            "VPS 独立验解目标密文所得明文摘要、大小或逻辑路径与可信源不一致",
                        )
                    verified_plain_size = trusted_plain_size
                    verified_plain_sha256 = trusted_plain_sha.lower()
                else:
                    raise _ItemTransferFailure("UNSUPPORTED_CRYPTO_OP", f"未知传输操作：{crypto_op}")

                _verify_source_item_unchanged(src_drive, item, expected_permission_id=src_permission_id)
                _cleanup_item_staging(job_id, item.id)

                with store.db_lock(), store.Session.begin() as session:
                    store.begin_immediate(session)
                    lease_ctx.assert_fenced_in_session(session)
                    att = session.get(DriveAccountMigrationAttemptRow, attempt_id)
                    row = session.get(DriveAccountMigrationItemRow, item_id)
                    assert att is not None and row is not None
                    att.staged_path = None
                    att.upload_session_ref = None
                    att.state = "completed"
                    att.updated_at = utcnow()

                    imeta["target_remote_md5"] = rem_md5 or exp_md5
                    imeta["target_revision"] = str(meta_t.get("headRevisionId") or "") or None
                    imeta["staged_parent_id"] = staging_job_folder_id
                    imeta["staged_remote_name"] = staged_remote_name
                    imeta.pop("error_message", None)
                    row.plain_size = verified_plain_size
                    row.plain_sha256 = verified_plain_sha256
                    row.target_version = str(meta_t.get("version") or "") or row.target_version
                    row.target_parent_id = staging_job_folder_id
                    row.meta_json = dict(imeta)
                    row.checkpoint = "verified"
                    row.state = "done"
                    row.error_code = None
                    row.updated_at = utcnow()
                    session.flush()
                    item = row
                _fire("after_verified", item)

            return item

        except _ColabPreemptedRetryable as exc:
            preemption_retries += 1
            metrics.retry_count += 1
            if preemption_retries > 3:
                raise _ItemTransferFailure(
                    "COLAB_PREEMPTION_LIMIT_EXCEEDED",
                    f"单文件连续多次遭遇云端实例回收中断：{exc}",
                ) from exc
            continue


def _process_single_migration_item(
    store: Store,
    *,
    owner_id: str,
    job_id: str,
    item_id: str,
    src_drive: DriveStorage,
    dst_drive: DriveStorage,
    src_scope: VaultScope,
    dst_scope: VaultScope,
    src_permission_id: str,
    dst_permission_id: str,
    staging_job_folder_id: str,
    vault_store: DriveVaultStore,
    src_keyring: dict[str, bytes],
    dst_keyring: dict[str, bytes],
    dst_active_kid: str | None,
    dst_active_mk: bytes | None,
    lease_ctx: _AccountMigrationLeaseContext,
    metrics: _RuntimeMetrics,
    colab_manager: Any | None = None,
    disk_usage_fn: Callable[[Path], Any] | None = None,
    disk_safety_margin_bytes: int = DEFAULT_VPS_STAGING_SAFETY_MARGIN_BYTES,
    upload_chunk_bytes: int = DEFAULT_UPLOAD_CHUNK_BYTES,
    checkpoint_hook: Callable[[str, DriveAccountMigrationItemRow], None] | None = None,
    upload_hook: Callable[[str, int], None] | None = None,
) -> DriveAccountMigrationItemRow:
    """Advance one ``DriveAccountMigrationItemRow`` safely to ``verified`` / ``verified_reuse`` / ``reference_ready``."""

    def _fire(stage: str, row: DriveAccountMigrationItemRow) -> None:
        if checkpoint_hook is not None:
            checkpoint_hook(stage, row)

    with store.db_lock(), store.Session.begin() as session:
        store.begin_immediate(session)
        lease_ctx.assert_fenced_in_session(session)
        item = session.get(DriveAccountMigrationItemRow, item_id)
        if item is None:
            raise _ItemTransferFailure("ITEM_NOT_FOUND", "迁移条目不存在")
        item.state = "in_progress"
        item.error_code = None
        session.flush()

    # Metadata-only items
    if item.target_origin == "metadata_only":
        with store.db_lock(), store.Session.begin() as session:
            store.begin_immediate(session)
            lease_ctx.assert_fenced_in_session(session)
            row = session.get(DriveAccountMigrationItemRow, item_id)
            assert row is not None
            row.checkpoint = "reference_ready"
            row.state = "done"
            row.cleanup_eligible = False
            row.updated_at = utcnow()
            return row

    # Reused target objects (§6.2: pending -> verified_reuse)
    if item.target_origin == "reused":
        lease_ctx.assert_alive_and_renew()
        if not item.new_file_id:
            raise _ItemTransferFailure("REUSE_MISSING_TARGET_ID", "复用条目缺少目标文件 ID")
        _verify_source_item_unchanged(src_drive, item, expected_permission_id=src_permission_id)
        st_b, meta_b = _fetch_file_meta(dst_drive, item.new_file_id)
        if st_b != 200 or meta_b is None or meta_b.get("trashed") is True:
            raise _ItemDriftConflict("TARGET_DRIFTED", "目标复用对象不存在或已进入回收站")
        if meta_b.get("ownedByMe") is False or meta_b.get("driveId") or _has_external_sharing(meta_b, dst_permission_id):
            raise _ItemDriftConflict("SHARED_TARGET_BLOCKED", "目标复用对象存在外部共享或非目标账号所有")
        expected_sz = int(item.target_size if item.target_size is not None else (item.source_size or 0))
        if _parse_int_or_none(meta_b.get("size")) != expected_sz:
            raise _ItemDriftConflict("TARGET_DRIFTED", "目标复用对象大小不匹配")
        if item.target_digest:
            rem_sha = str(meta_b.get("sha256Checksum") or "").strip().lower()
            if len(rem_sha) == 64:
                if rem_sha != item.target_digest.lower():
                    raise _ItemDriftConflict("TARGET_DRIFTED", "目标复用对象 SHA-256 不匹配")
            else:
                _, rb_sha, _ = _stream_readback_hash(
                    dst_drive, item.new_file_id, expected_size=expected_sz, metrics=metrics
                )
                if rb_sha.lower() != item.target_digest.lower():
                    raise _ItemDriftConflict("TARGET_DRIFTED", "目标复用对象回读 SHA-256 不匹配")
        with store.db_lock(), store.Session.begin() as session:
            store.begin_immediate(session)
            lease_ctx.assert_fenced_in_session(session)
            row = session.get(DriveAccountMigrationItemRow, item_id)
            assert row is not None
            row.target_version = str(meta_b.get("version") or "") or row.target_version
            row.checkpoint = "verified_reuse"
            row.state = "done"
            row.cleanup_eligible = False
            row.meta_json = {
                **(row.meta_json or {}),
                "target_revision": str(meta_b.get("headRevisionId") or "") or None,
            }
            row.updated_at = utcnow()
            return row

    if str(item.effective_transport or "local") == "colab_cpu":
        return _process_single_colab_cpu_item(
            store,
            owner_id=owner_id,
            job_id=job_id,
            item_id=item_id,
            src_drive=src_drive,
            dst_drive=dst_drive,
            src_scope=src_scope,
            dst_scope=dst_scope,
            src_permission_id=src_permission_id,
            dst_permission_id=dst_permission_id,
            staging_job_folder_id=staging_job_folder_id,
            vault_store=vault_store,
            src_keyring=src_keyring,
            dst_keyring=dst_keyring,
            dst_active_kid=dst_active_kid,
            dst_active_mk=dst_active_mk,
            lease_ctx=lease_ctx,
            metrics=metrics,
            colab_manager=colab_manager,
            upload_chunk_bytes=upload_chunk_bytes,
            checkpoint_hook=checkpoint_hook,
            upload_hook=upload_hook,
        )

    # Physical copy: pending -> id_allocated -> staged -> uploaded -> verified
    with store.db_lock(), store.Session() as session:
        item = session.get(DriveAccountMigrationItemRow, item_id)
        assert item is not None
        latest_att = session.scalar(
            select(DriveAccountMigrationAttemptRow)
            .where(DriveAccountMigrationAttemptRow.item_id == item_id)
            .order_by(DriveAccountMigrationAttemptRow.attempt.desc())
            .limit(1)
        )

    imeta = dict(item.meta_json or {})
    crypto_op = str(imeta.get("crypto_op") or ("cipher_passthrough" if item.source_encrypted else "plain_copy"))
    logical_relpath = str(imeta.get("logical_relpath") or item.source_relpath or "")
    mime_type = str(imeta.get("mime_type") or "application/octet-stream")
    is_target_encrypted = crypto_op in {"cipher_passthrough", "seal_plaintext", "reencrypt_ciphertext"}

    # Reconcile existing active attempt before deciding whether to reuse, resume, or supersede (§6.2, §6.3, T05)
    active_attempt: DriveAccountMigrationAttemptRow | None = None
    if latest_att is not None and latest_att.state in {"active", "uploaded"}:
        att_meta = dict(latest_att.meta_json or {})
        staged_name_prev = str(att_meta.get("staged_remote_name") or imeta.get("staged_remote_name") or "")
        # 1. Check if previous attempt already finalized on Target B (e.g. lost final upload response!)
        if latest_att.new_file_id and latest_att.target_digest and latest_att.target_size is not None:
            rec_meta = _reconcile_remote_target_by_id(
                dst_drive,
                file_id=latest_att.new_file_id,
                expected_parent_id=staging_job_folder_id,
                expected_name=staged_name_prev or None,
                expected_size=int(latest_att.target_size),
                expected_sha256=latest_att.target_digest,
                expected_permission_id=dst_permission_id,
                metrics=metrics,
            )
            if rec_meta is not None:
                with store.db_lock(), store.Session.begin() as session:
                    store.begin_immediate(session)
                    lease_ctx.assert_fenced_in_session(session)
                    row = session.get(DriveAccountMigrationItemRow, item_id)
                    att = session.get(DriveAccountMigrationAttemptRow, latest_att.id)
                    assert row is not None and att is not None
                    att.upload_session_ref = None
                    att.confirmed_offset = int(latest_att.target_size)
                    att.state = "uploaded"
                    att.updated_at = utcnow()
                    row.new_file_id = latest_att.new_file_id
                    row.target_digest = latest_att.target_digest
                    row.target_size = latest_att.target_size
                    row.target_version = str(rec_meta.get("version") or "") or row.target_version
                    row.target_origin = "created"
                    row.checkpoint = "uploaded"
                    row.updated_at = utcnow()
                    item = row
                    active_attempt = att

        # 2. If not finalized remotely yet, check if local staged bytes still match recorded target_digest
        if active_attempt is None:
            if latest_att.target_digest and latest_att.target_size is not None:
                local_valid = False
                if latest_att.staged_path:
                    sp = Path(latest_att.staged_path)
                    if sp.exists() and not sp.is_symlink() and sp.is_file():
                        sz_l, sha_l, _ = _hash_regular_file_streaming(sp)
                        if sz_l == int(latest_att.target_size) and sha_l == latest_att.target_digest:
                            local_valid = True
                if local_valid:
                    active_attempt = latest_att
                else:
                    # Staged ciphertext/file lost or changed! NEVER splice new bytes onto old offset (§6.3, T05)!
                    cancel_code = _cancel_resumable_session_best_effort(dst_drive, latest_att.upload_session_ref)
                    metrics.retry_count += 1
                    with store.db_lock(), store.Session.begin() as session:
                        store.begin_immediate(session)
                        lease_ctx.assert_fenced_in_session(session)
                        old_att = session.get(DriveAccountMigrationAttemptRow, latest_att.id)
                        row = session.get(DriveAccountMigrationItemRow, item_id)
                        assert old_att is not None and row is not None
                        had_inflight = bool(old_att.upload_session_ref)
                        old_att.state = "abandoned_inflight" if had_inflight else "superseded"
                        old_att.upload_session_ref = None
                        old_att.staged_path = None
                        old_att.meta_json = {
                            **(old_att.meta_json or {}),
                            "frozen_reason": "staged_file_missing_or_digest_changed",
                            "session_cancel_http_status": cancel_code,
                        }
                        old_att.updated_at = utcnow()
                        row.checkpoint = "pending"
                        row.new_file_id = None
                        row.target_digest = None
                        row.updated_at = utcnow()
                        item = row
            else:
                # Attempt was only at id_allocated (never staged/uploaded yet) -> safe to reuse pre-allocated ID
                active_attempt = latest_att

    # ---- Step 1: pending -> id_allocated ----
    if active_attempt is None or item.checkpoint == "pending":
        lease_ctx.assert_alive_and_renew()
        _fire("before_id_allocated", item)
        _verify_source_item_unchanged(src_drive, item, expected_permission_id=src_permission_id)

        if active_attempt is not None and active_attempt.new_file_id:
            pregen_id = active_attempt.new_file_id
            staged_remote_name = str(
                (active_attempt.meta_json or {}).get("staged_remote_name")
                or (
                    posixpath.basename(item.target_path or "")
                    if is_target_encrypted and (item.target_path or "").endswith(".cgsenc")
                    else f"stg-{uuid.uuid4().hex}"
                )
            )
            attempt_id = active_attempt.id
        else:
            pregen_id = _generate_single_file_id(dst_drive)
            if is_target_encrypted:
                # Re-encryption / fresh attempt gets a fresh random UUID .cgsenc filename (§2.1, §4.2)
                enc_fname = (
                    posixpath.basename(item.target_path)
                    if (latest_att is None and item.target_path and item.target_path.endswith(".cgsenc"))
                    else drive_crypto.generate_encrypted_filename()
                )
                staged_remote_name = enc_fname
                parent_dir = posixpath.dirname(item.target_path or "")
                new_target_path = f"{parent_dir}/{enc_fname}" if parent_dir else enc_fname
            else:
                # Plaintext staged name MUST NOT contain business path (§4.2)
                staged_remote_name = f"stg-{uuid.uuid4().hex}"
                new_target_path = item.target_path

            next_num = (int(latest_att.attempt) + 1) if latest_att is not None else 1
            now_ts = utcnow()
            new_att = DriveAccountMigrationAttemptRow(
                id=uuid.uuid4().hex,
                item_id=item.id,
                job_id=job_id,
                owner_id=owner_id,
                attempt=next_num,
                lease_epoch=lease_ctx.lease_epoch,
                new_file_id=pregen_id,
                target_digest=None,
                target_size=None,
                staged_path=None,
                upload_session_ref=None,
                confirmed_offset=0,
                state="active",
                meta_json={
                    "staged_parent_id": staging_job_folder_id,
                    "staged_remote_name": staged_remote_name,
                },
                created_at=now_ts,
                updated_at=now_ts,
            )
            with store.db_lock(), store.Session.begin() as session:
                store.begin_immediate(session)
                lease_ctx.assert_fenced_in_session(session)
                session.add(new_att)
                row = session.get(DriveAccountMigrationItemRow, item_id)
                assert row is not None
                imeta["staged_parent_id"] = staging_job_folder_id
                imeta["staged_remote_name"] = staged_remote_name
                row.new_file_id = pregen_id
                row.target_parent_id = staging_job_folder_id
                row.target_path = new_target_path
                row.target_origin = "created"
                row.meta_json = dict(imeta)
                row.checkpoint = "id_allocated"
                row.updated_at = now_ts
                session.flush()
                active_attempt = new_att
                attempt_id = new_att.id
                item = row
        _fire("after_id_allocated", item)
    else:
        attempt_id = active_attempt.id

    assert active_attempt is not None
    staged_remote_name = str(
        (active_attempt.meta_json or {}).get("staged_remote_name") or imeta.get("staged_remote_name") or ""
    )

    # ---- Step 2: id_allocated -> staged ----
    if item.checkpoint == "id_allocated":
        lease_ctx.assert_alive_and_renew()
        _fire("before_staged", item)

        src_sz = max(0, int(item.source_size or 0))
        est_tgt_sz = max(0, int(item.target_size or src_sz))
        peak_item_disk = (
            src_sz + est_tgt_sz + max(0, int(item.plain_size or src_sz))
            if crypto_op == "reencrypt_ciphertext"
            else (src_sz + est_tgt_sz if crypto_op == "seal_plaintext" else max(src_sz, est_tgt_sz))
        )
        disk_ok, disk_free = _check_local_disk_budget(
            required_bytes=peak_item_disk,
            safety_margin_bytes=disk_safety_margin_bytes,
            disk_usage_fn=disk_usage_fn,
        )
        if not disk_ok:
            raise _PauseAccountJobSignal(
                "INSUFFICIENT_STAGING_DISK",
                f"本机暂存盘空间不足（可用 {disk_free} B，当前峰值需 {peak_item_disk + disk_safety_margin_bytes} B），已安全暂停",
                target_state="paused",
            )

        item_dir = _prepare_item_staging_dir(job_id, item.id)
        src_snap = item_dir / "source.snap"
        plain_snap = item_dir / "plain.snap"
        target_staged = item_dir / "target.staged"

        try:
            meta_before = _verify_source_item_unchanged(
                src_drive, item, expected_permission_id=src_permission_id
            )
            dl_size, dl_sha256, dl_md5 = _stream_download_to_path(
                src_drive,
                item.old_file_id,
                src_snap,
                expected_size=_parse_int_or_none(meta_before.get("size")),
                metrics=metrics,
            )
            metrics.sample_memory_and_staging(job_id)

            # Re-verify source A immediately after download to detect mid-read mutations (§6.2 rule 2)
            meta_after = _verify_source_item_unchanged(
                src_drive, item, expected_permission_id=src_permission_id
            )
            if _drive_content_revision_drifted(
                str(meta_before.get("version") or "") or None,
                str(meta_before.get("headRevisionId") or "") or None,
                meta_after,
            ) or (
                meta_after.get("md5Checksum") and str(meta_after["md5Checksum"]).lower() != dl_md5.lower()
            ) or (
                meta_after.get("sha256Checksum") and str(meta_after["sha256Checksum"]).lower() != dl_sha256.lower()
            ):
                raise _ItemDriftConflict("SOURCE_DRIFTED", "源文件在读取期间发生漂移修改，已隔离")

            if crypto_op == "plain_copy":
                if imeta.get("plugin_archive"):
                    from . import drive_account_migration_extended as ext_mig

                    try:
                        ext_mig.verify_plugin_archive_integrity(
                            src_snap,
                            expected_sha256=imeta.get("expected_archive_sha256"),
                        )
                    except APIError as exc:
                        raise _ItemTransferFailure(exc.code, exc.message) from exc
                exp_model_sha = str(imeta.get("expected_model_sha256") or "").strip().lower()
                if exp_model_sha and dl_sha256.lower() != exp_model_sha:
                    raise _ItemDriftConflict(
                        "SOURCE_DRIFTED",
                        f"模型权重流式 SHA-256 校验不符（预期 {exp_model_sha[:16]}，实际 {dl_sha256[:16]}）",
                    )
                exp_ds_sha = str(imeta.get("expected_dataset_sha256") or "").strip().lower()
                if exp_ds_sha and dl_sha256.lower() != exp_ds_sha:
                    raise _ItemDriftConflict(
                        "SOURCE_DRIFTED",
                        f"数据集图片流式 SHA-256 校验不符（预期 {exp_ds_sha[:16]}，实际 {dl_sha256[:16]}）",
                    )
                os.replace(src_snap, target_staged)
                if os.name != "nt":
                    os.chmod(target_staged, 0o600)
                plain_size = dl_size
                plain_sha256 = dl_sha256
                target_size = dl_size
                target_sha256 = dl_sha256
                target_md5 = dl_md5
                target_key_id = None

            elif crypto_op == "cipher_passthrough":
                # Mandatory full chunk-by-chunk AEAD decrypt check using TARGET B's keyring (§6.2 rule 3)!
                try:
                    verified_src = drive_crypto.decrypt_file(
                        src_snap,
                        dst_keyring,
                        verify_only=True,
                    )
                except drive_crypto.MissingKeyError as exc:
                    raise _ItemTransferFailure(
                        "MISSING_KEY", f"目标账号密钥环缺少透传密文读钥（{exc.key_id_hex}）"
                    ) from exc
                except drive_crypto.DriveCryptoError as exc:
                    raise _ItemTransferFailure("CORRUPT_CIPHERTEXT", f"透传密文完整验解失败：{exc}") from exc

                if item.category and verified_src.metadata.cat != item.category:
                    raise _ItemTransferFailure("CATEGORY_CONFLICT", "密文认证类别与预期不一致")
                os.replace(src_snap, target_staged)
                if os.name != "nt":
                    os.chmod(target_staged, 0o600)
                plain_size = int(verified_src.metadata.plain_size)
                plain_sha256 = str(verified_src.metadata.plain_sha256)
                target_size = dl_size
                target_sha256 = dl_sha256
                target_md5 = dl_md5
                target_key_id = verified_src.header.key_id_hex

            elif crypto_op == "seal_plaintext":
                if dst_active_mk is None or not dst_active_kid:
                    raise _PauseAccountJobSignal("MISSING_KEY", "目标账号活动密钥不可用，已暂停迁移")
                cat = str(item.category or "user")
                thumb_webp: bytes | None = None
                if cat != "workflow" and mime_type.startswith("image/"):
                    thumb_webp = drive_encrypted_reader.generate_bounded_webp_thumbnail(src_snap)
                extra_meta: dict[str, Any] = {}
                created_ts = imeta.get("created_time") or imeta.get("modified_time")
                if isinstance(created_ts, str) and created_ts:
                    extra_meta["created_at"] = created_ts

                drive_crypto.encrypt_file(
                    src_snap,
                    target_staged,
                    mk=dst_active_mk,
                    cat=cat,
                    relpath=logical_relpath,
                    mime=mime_type,
                    thumb_webp=thumb_webp,
                    extra_meta=extra_meta or None,
                )
                metrics.sample_memory_and_staging(job_id)
                with contextlib.suppress(OSError):
                    src_snap.unlink(missing_ok=True)

                # Mandatory full chunk-by-chunk verification with B's active key (§6.2 rule 4)
                verified_sealed = drive_crypto.decrypt_file(
                    target_staged,
                    {dst_active_kid: dst_active_mk},
                    verify_only=True,
                )
                if (
                    verified_sealed.metadata.plain_sha256 != dl_sha256
                    or verified_sealed.metadata.plain_size != dl_size
                    or verified_sealed.metadata.cat != cat
                    or verified_sealed.metadata.relpath != logical_relpath
                ):
                    raise _ItemTransferFailure("SEAL_SELF_VERIFY_FAILED", "目标密文封装自检失败")

                if os.name != "nt":
                    os.chmod(target_staged, 0o600)
                target_size, target_sha256, target_md5 = _hash_regular_file_streaming(target_staged)
                plain_size = dl_size
                plain_sha256 = dl_sha256
                target_key_id = dst_active_kid

            elif crypto_op == "reencrypt_ciphertext":
                if dst_active_mk is None or not dst_active_kid:
                    raise _PauseAccountJobSignal("MISSING_KEY", "目标账号活动密钥不可用，已暂停迁移")
                try:
                    src_opened = drive_crypto.decrypt_file(
                        src_snap,
                        src_keyring,
                        dst_path=plain_snap,
                        allow_overwrite=True,
                    )
                except drive_crypto.MissingKeyError as exc:
                    raise _ItemTransferFailure(
                        "MISSING_KEY", f"源账号密钥环缺少历史读钥（{exc.key_id_hex}）"
                    ) from exc
                except drive_crypto.DriveCryptoError as exc:
                    raise _ItemTransferFailure("CORRUPT_CIPHERTEXT", f"源密文逐块验解失败：{exc}") from exc

                metrics.sample_memory_and_staging(job_id)
                # Delete source ciphertext snapshot immediately before sealing target container
                with contextlib.suppress(OSError):
                    src_snap.unlink(missing_ok=True)

                re_extra: dict[str, Any] = {}
                for k_opt in ("created_at", "modified_at", "width", "height", "duration_ms", "attribution"):
                    if k_opt in src_opened.metadata.raw:
                        re_extra[k_opt] = src_opened.metadata.raw[k_opt]

                drive_crypto.encrypt_file(
                    plain_snap,
                    target_staged,
                    mk=dst_active_mk,
                    cat=src_opened.metadata.cat,
                    relpath=src_opened.metadata.relpath,
                    mime=src_opened.metadata.mime,
                    thumb_webp=src_opened.thumb_webp,
                    extra_meta=re_extra or None,
                )
                metrics.sample_memory_and_staging(job_id)
                with contextlib.suppress(OSError):
                    plain_snap.unlink(missing_ok=True)

                # Mandatory full chunk-by-chunk verification with B's active key (§6.2 rule 4)
                verified_reenc = drive_crypto.decrypt_file(
                    target_staged,
                    {dst_active_kid: dst_active_mk},
                    verify_only=True,
                )
                if (
                    verified_reenc.metadata.plain_sha256 != src_opened.metadata.plain_sha256
                    or verified_reenc.metadata.plain_size != src_opened.metadata.plain_size
                    or verified_reenc.metadata.cat != src_opened.metadata.cat
                    or verified_reenc.metadata.relpath != src_opened.metadata.relpath
                ):
                    raise _ItemTransferFailure("REENCRYPT_SELF_VERIFY_FAILED", "重加密密文逐块自检不一致")

                if os.name != "nt":
                    os.chmod(target_staged, 0o600)
                target_size, target_sha256, target_md5 = _hash_regular_file_streaming(target_staged)
                plain_size = int(src_opened.metadata.plain_size)
                plain_sha256 = str(src_opened.metadata.plain_sha256)
                logical_relpath = src_opened.metadata.relpath
                target_key_id = dst_active_kid
            else:
                raise _ItemTransferFailure("UNSUPPORTED_CRYPTO_OP", f"未知传输封装策略：{crypto_op}")
        finally:
            with contextlib.suppress(OSError):
                src_snap.unlink(missing_ok=True)
            with contextlib.suppress(OSError):
                plain_snap.unlink(missing_ok=True)

        with store.db_lock(), store.Session.begin() as session:
            store.begin_immediate(session)
            lease_ctx.assert_fenced_in_session(session)
            att = session.get(DriveAccountMigrationAttemptRow, attempt_id)
            row = session.get(DriveAccountMigrationItemRow, item_id)
            assert att is not None and row is not None
            att.target_digest = target_sha256
            att.target_size = target_size
            att.staged_path = str(target_staged)
            att.updated_at = utcnow()

            imeta["target_md5"] = target_md5
            imeta["logical_relpath"] = logical_relpath
            row.plain_size = plain_size
            row.plain_sha256 = plain_sha256
            row.target_digest = target_sha256
            row.target_size = target_size
            row.target_key_id = target_key_id
            row.meta_json = dict(imeta)
            row.checkpoint = "staged"
            row.updated_at = utcnow()
            session.flush()
            active_attempt = att
            item = row
        _fire("after_staged", item)

    # ---- Step 3: staged -> uploaded ----
    if item.checkpoint == "staged":
        lease_ctx.assert_alive_and_renew()
        _fire("before_uploaded", item)
        assert item.new_file_id is not None and item.target_size is not None and item.target_digest is not None

        # Pre-upload reconciliation by ID (§6.2 rule 1)
        existing_remote = _reconcile_remote_target_by_id(
            dst_drive,
            file_id=item.new_file_id,
            expected_parent_id=staging_job_folder_id,
            expected_name=staged_remote_name,
            expected_size=int(item.target_size),
            expected_sha256=item.target_digest,
            expected_permission_id=dst_permission_id,
            metrics=metrics,
        )
        if existing_remote is not None:
            uploaded_meta = existing_remote
        else:
            # Per-file Target B quota check before upload (§6.1)
            about_b = _fetch_drive_about(dst_drive)
            quota_b = _parse_quota_info(about_b)
            if quota_b["status"] in {"unavailable", "incomplete"}:
                raise _PauseAccountJobSignal(
                    "TARGET_QUOTA_UNVERIFIABLE",
                    "无法核验目标账号 B 的实时剩余存储配额，已安全暂停",
                    target_state="paused",
                )
            if quota_b["status"] == "known" and int(quota_b.get("free_bytes") or 0) < int(item.target_size):
                raise _PauseAccountJobSignal(
                    "TARGET_QUOTA_INSUFFICIENT",
                    f"目标账号 B 可用配额不足（可用 {quota_b.get('free_bytes')} B，当前文件需 {item.target_size} B），已安全暂停",
                    target_state="paused",
                )
            if quota_b.get("max_upload_size") is not None and int(item.target_size) > int(quota_b["max_upload_size"]):
                raise _ItemTransferFailure("MAX_UPLOAD_SIZE_EXCEEDED", "单文件大小超过目标 Drive 上传上限")

            with store.db_lock(), store.Session() as session:
                att_cur = session.get(DriveAccountMigrationAttemptRow, attempt_id)
            staged_p = Path(att_cur.staged_path) if (att_cur and att_cur.staged_path) else None
            if staged_p is None or not staged_p.exists() or staged_p.is_symlink() or not staged_p.is_file():
                cancel_code = _cancel_resumable_session_best_effort(
                    dst_drive, att_cur.upload_session_ref if att_cur else None
                )
                with store.db_lock(), store.Session.begin() as session:
                    store.begin_immediate(session)
                    lease_ctx.assert_fenced_in_session(session)
                    att_upd = session.get(DriveAccountMigrationAttemptRow, attempt_id)
                    row_upd = session.get(DriveAccountMigrationItemRow, item_id)
                    if att_upd is not None:
                        att_upd.state = "abandoned_inflight" if att_upd.upload_session_ref else "superseded"
                        att_upd.upload_session_ref = None
                        att_upd.staged_path = None
                        att_upd.meta_json = {
                            **(att_upd.meta_json or {}),
                            "frozen_reason": "staged_file_lost_before_upload",
                            "session_cancel_http_status": cancel_code,
                        }
                        att_upd.updated_at = utcnow()
                    if row_upd is not None:
                        row_upd.checkpoint = "pending"
                        row_upd.new_file_id = None
                        row_upd.target_digest = None
                        row_upd.updated_at = utcnow()
                raise _ItemTransferFailure("STAGED_FILE_MISSING", "本地暂存文件丢失，已冻结旧会话并回退待重传")

            st_sz, st_sha, _ = _hash_regular_file_streaming(staged_p)
            if st_sz != int(item.target_size) or st_sha != item.target_digest:
                cancel_code = _cancel_resumable_session_best_effort(
                    dst_drive, att_cur.upload_session_ref if att_cur else None
                )
                with store.db_lock(), store.Session.begin() as session:
                    store.begin_immediate(session)
                    lease_ctx.assert_fenced_in_session(session)
                    att_upd = session.get(DriveAccountMigrationAttemptRow, attempt_id)
                    row_upd = session.get(DriveAccountMigrationItemRow, item_id)
                    if att_upd is not None:
                        att_upd.state = "abandoned_inflight"
                        att_upd.upload_session_ref = None
                        att_upd.staged_path = None
                        att_upd.meta_json = {
                            **(att_upd.meta_json or {}),
                            "frozen_reason": "staged_digest_mismatch",
                            "session_cancel_http_status": cancel_code,
                        }
                        att_upd.updated_at = utcnow()
                    if row_upd is not None:
                        row_upd.checkpoint = "pending"
                        row_upd.new_file_id = None
                        row_upd.target_digest = None
                        row_upd.updated_at = utcnow()
                raise _ItemTransferFailure("STAGED_DIGEST_MISMATCH", "本地暂存摘要变化，已冻结旧偏移防止错位拼接")

            if is_target_encrypted:
                assert item.target_key_id is not None and item.category is not None
                target_mime = drive_crypto.DRIVE_ENCRYPTED_MIME
                target_props = drive_crypto.build_drive_app_properties(item.category, item.target_key_id)
            else:
                target_mime = mime_type
                target_props = None

            uploaded_meta = _resumable_upload_attempt(
                store,
                dst_drive,
                attempt_id=attempt_id,
                new_file_id=item.new_file_id,
                staged_path=staged_p,
                target_size=int(item.target_size),
                target_digest=item.target_digest,
                staged_parent_id=staging_job_folder_id,
                staged_remote_name=staged_remote_name,
                target_mime=target_mime,
                app_properties=target_props,
                expected_permission_id=dst_permission_id,
                lease_ctx=lease_ctx,
                metrics=metrics,
                chunk_bytes=upload_chunk_bytes,
                upload_hook=upload_hook,
            )

        with store.db_lock(), store.Session.begin() as session:
            store.begin_immediate(session)
            lease_ctx.assert_fenced_in_session(session)
            att = session.get(DriveAccountMigrationAttemptRow, attempt_id)
            row = session.get(DriveAccountMigrationItemRow, item_id)
            assert att is not None and row is not None
            att.upload_session_ref = None
            att.confirmed_offset = int(item.target_size)
            att.state = "uploaded"
            att.updated_at = utcnow()
            row.target_version = str(uploaded_meta.get("version") or "") or row.target_version
            row.checkpoint = "uploaded"
            row.updated_at = utcnow()
            session.flush()
            item = row
        _fire("after_uploaded", item)

    # ---- Step 4: uploaded -> verified (§6.2 rule 3-5) ----
    if item.checkpoint == "uploaded":
        lease_ctx.assert_alive_and_renew()
        _fire("before_verified", item)
        assert item.new_file_id is not None and item.target_size is not None and item.target_digest is not None

        st_t, meta_t = _fetch_file_meta(dst_drive, item.new_file_id)
        if st_t != 200 or meta_t is None or meta_t.get("trashed") is True:
            raise _ItemTransferFailure("VERIFY_TARGET_MISSING", "远端目标文件缺失或已被移入回收站")
        if meta_t.get("ownedByMe") is False or meta_t.get("driveId") or _has_external_sharing(meta_t, dst_permission_id):
            raise _ItemTransferFailure("SHARED_TARGET_BLOCKED", "远端目标文件归属或共享权限校验未通过")
        if staging_job_folder_id not in (meta_t.get("parents") or []):
            raise _ItemTransferFailure("VERIFY_PARENT_MISMATCH", "远端目标文件不在预期隔离暂存目录内")
        if staged_remote_name and str(meta_t.get("name") or "") != staged_remote_name:
            raise _ItemTransferFailure("VERIFY_NAME_MISMATCH", "远端目标文件名称与登记暂存标识不符")
        if _parse_int_or_none(meta_t.get("size")) != int(item.target_size):
            raise _ItemTransferFailure("VERIFY_SIZE_MISMATCH", "远端目标文件字节长度校验失败")

        exp_md5 = str(imeta.get("target_md5") or "").strip().lower()
        rem_md5 = str(meta_t.get("md5Checksum") or "").strip().lower()
        if exp_md5 and rem_md5 and exp_md5 != rem_md5:
            raise _ItemTransferFailure("VERIFY_MD5_MISMATCH", "远端目标文件 MD5 校验失败")

        rem_sha = str(meta_t.get("sha256Checksum") or "").strip().lower()
        if len(rem_sha) == 64:
            if rem_sha != item.target_digest.lower():
                raise _ItemTransferFailure("VERIFY_SHA256_MISMATCH", "远端目标文件 SHA-256 校验失败")
        else:
            rb_sz, rb_sha, rb_md5 = _stream_readback_hash(
                dst_drive, item.new_file_id, expected_size=int(item.target_size), metrics=metrics
            )
            if rb_sz != int(item.target_size) or rb_sha.lower() != item.target_digest.lower():
                raise _ItemTransferFailure("VERIFY_READBACK_SHA256_MISMATCH", "远端流式回读 SHA-256 校验失败")
            if exp_md5 and rb_md5.lower() != exp_md5:
                raise _ItemTransferFailure("VERIFY_READBACK_MD5_MISMATCH", "远端流式回读 MD5 校验失败")

        # Independent cloud encrypted header & Target B Vault read-key verification (§6.2 rule 3-5)
        if is_target_encrypted:
            assert item.target_key_id is not None and item.category is not None
            exp_props = drive_crypto.build_drive_app_properties(item.category, item.target_key_id)
            act_props = meta_t.get("appProperties") if isinstance(meta_t.get("appProperties"), dict) else {}
            if act_props != exp_props:
                raise _ItemTransferFailure("VERIFY_APP_PROPERTIES_MISMATCH", "远端密文 appProperties 与预期不符")

            reader = DriveEncryptedReader(vault=vault_store)
            hres = reader.inspect_header(
                dst_drive,
                dst_scope,
                RemoteObjectMeta.from_drive_dict(
                    meta_t,
                    parent_relpath=f"{STAGING_RESERVED_DIR}/{job_id}",
                ),
                expected_category=item.category,
                use_cache=False,
            )
            if (
                not hres.readable
                or hres.metadata is None
                or hres.key_id != item.target_key_id
                or hres.metadata.cat != item.category
                or hres.metadata.relpath != logical_relpath
                or hres.metadata.plain_sha256 != item.plain_sha256
                or int(hres.metadata.plain_size) != int(item.plain_size or 0)
            ):
                raise _ItemTransferFailure(
                    "VERIFY_ENCRYPTED_HEADER_FAILED",
                    f"目标端密文认证头或目标读钥核验失败（{hres.status}）",
                )

        # Final pre-checkpoint check that source A did not drift
        _verify_source_item_unchanged(src_drive, item, expected_permission_id=src_permission_id)

        _cleanup_item_staging(job_id, item.id)

        with store.db_lock(), store.Session.begin() as session:
            store.begin_immediate(session)
            lease_ctx.assert_fenced_in_session(session)
            att = session.get(DriveAccountMigrationAttemptRow, attempt_id)
            row = session.get(DriveAccountMigrationItemRow, item_id)
            assert att is not None and row is not None
            att.staged_path = None
            att.upload_session_ref = None
            att.state = "completed"
            att.updated_at = utcnow()

            imeta["target_remote_md5"] = rem_md5 or exp_md5
            imeta["target_revision"] = str(meta_t.get("headRevisionId") or "") or None
            imeta["staged_parent_id"] = staging_job_folder_id
            imeta["staged_remote_name"] = staged_remote_name
            imeta.pop("error_message", None)
            row.target_version = str(meta_t.get("version") or "") or row.target_version
            row.target_parent_id = staging_job_folder_id
            row.meta_json = dict(imeta)
            row.checkpoint = "verified"
            row.state = "done"
            row.error_code = None
            row.updated_at = utcnow()
            session.flush()
            item = row
        _fire("after_verified", item)

    return item


# ---------------------------------------------------------------------------
# Phase 1A Local Copy Orchestrator (`run_account_migration_job`) (§4.1, §4.2, §7.2)
# ---------------------------------------------------------------------------


def run_account_migration_job(
    repo: Repository,
    job_id: str,
    *,
    source_storage: DriveStorage | None = None,
    target_storage: DriveStorage | None = None,
    vault: DriveVaultStore | None = None,
    max_items: int | None = None,
    lease_ttl_seconds: int = DEFAULT_LEASE_TTL_SECONDS,
    workspace_lock_ttl_seconds: float = DEFAULT_WORKSPACE_LOCK_TTL_SECONDS,
    disk_usage_fn: Callable[[Path], Any] | None = None,
    disk_safety_margin_bytes: int = DEFAULT_VPS_STAGING_SAFETY_MARGIN_BYTES,
    upload_chunk_bytes: int = DEFAULT_UPLOAD_CHUNK_BYTES,
    checkpoint_hook: Callable[[str, DriveAccountMigrationItemRow], None] | None = None,
    upload_hook: Callable[[str, int], None] | None = None,
    key_fault_hook: Callable[[str], None] | None = None,
    colab_provider_factory: Callable[[dict[str, Any]], Any] | None = None,
    colab_executor_factory: Callable[[dict[str, Any]], Any] | None = None,
    colab_poll_interval: float | None = None,
    clock: Callable[[], float] | None = None,
    sleep: Callable[[float], None] | None = None,
    stopping: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Claim and execute a queued cross-account migration job sequentially (concurrency 1).

    In Phase 1A (``phase_mode == 'copy_only'``):
    - Prepares read-only keys on B if confirmed, verifies/creates isolated ``_migration_staging/<job_id>`` on B,
      copies and verifies every item, and transitions ``running -> copy_verified``, releasing the owner guard.
    - NEVER publishes to B's business directories, NEVER rebinds delegations/default storage, and NEVER modifies A!
    """
    require_migration_capability("copy_enabled")
    store = repo.store
    vstore = vault or DriveVaultStore()

    with store.db_lock(), store.Session() as session:
        job_row = session.get(DriveAccountMigrationJobRow, job_id)
        if job_row is None:
            raise APIError("NOT_FOUND", "迁移作业不存在", 404)
        owner_id = str(job_row.owner_id)
        if job_row.state not in {"queued", "preparing", "running"} or (stopping is not None and stopping()):
            return public_migration_job(job_row)

    lease_info = acquire_job_lease(
        store,
        owner_id,
        job_id,
        expected_states=("queued", "preparing", "running"),
        ttl_seconds=lease_ttl_seconds,
    )
    lease_epoch = int(lease_info["lease_epoch"])
    lease_token = str(lease_info["lease_token"])
    ws_lock_id: str | None = None
    owns_src = source_storage is None
    owns_dst = target_storage is None
    src_drive: DriveStorage | None = source_storage
    dst_drive: DriveStorage | None = target_storage
    metrics = _RuntimeMetrics()
    colab_manager: Any | None = None

    def _collect_colab_progress_fields() -> dict[str, Any]:
        patch: dict[str, Any] = {}
        if colab_manager is not None:
            if colab_manager.peak_colab_staging_bytes > metrics.peak_colab_staging_bytes:
                metrics.peak_colab_staging_bytes = colab_manager.peak_colab_staging_bytes
            patch["colab_consecutive_alloc_failures"] = int(colab_manager.consecutive_alloc_failures)
            patch["colab_total_allocations"] = int(colab_manager.total_allocations)
            patch["colab_preemption_count"] = int(colab_manager.preemption_count)
            if colab_manager.unconfirmed_teardowns:
                patch["pending_instance_reconcile"] = list(colab_manager.unconfirmed_teardowns)
            else:
                patch["pending_instance_reconcile"] = []
        return patch

    def _settle_paused_or_queued(code: str, message: str, *, target_state: str = "paused") -> dict[str, Any]:
        if colab_manager is not None:
            ok_td, err_td = colab_manager.teardown_current(reason=f"settle_{target_state}_{code}")
            if not ok_td and target_state == "queued":
                target_state = "paused"
                code = "COLAB_INSTANCE_DESTROY_UNCONFIRMED"
                message = f"停止切换时 Colab CPU 实例销毁尚未确认（{err_td}），已记录待对账并暂停"
        colab_patch = _collect_colab_progress_fields()
        with store.db_lock(), store.Session.begin() as session:
            store.begin_immediate(session)
            j = session.get(DriveAccountMigrationJobRow, job_id, with_for_update=True)
            assert j is not None
            # Never overwrite user cancel/pause or newer lease epoch!
            if int(j.lease_epoch or 0) != lease_epoch or j.lease_token != lease_token:
                return public_migration_job(j)
            all_items = list(
                session.scalars(
                    select(DriveAccountMigrationItemRow).where(DriveAccountMigrationItemRow.job_id == job_id)
                ).all()
            )
            now_dt = utcnow()
            for it in all_items:
                if it.state == "in_progress":
                    it.state = "pending"
                    it.updated_at = now_dt
            counts = compute_account_migration_item_counts(all_items)
            stg_rec = _reconcile_job_local_staging(job_id, expect_empty=False)
            prog = {
                **(j.progress_json or {}),
                **counts,
                **metrics.to_progress_patch(),
                **colab_patch,
                "stage": target_state,
                "staging_reconciled": stg_rec["reconciled"],
                "staging_files_remaining": stg_rec["remaining_files"],
                "staging_bytes_remaining": stg_rec["remaining_bytes"],
            }
            if target_state == "paused":
                j.paused_from_state = j.state
                prog["pause_reason"] = code
                prog["pause_message"] = str(message)[:240]
            j.state = target_state
            j.lease_token = None
            j.lease_until = None
            j.progress_json = prog
            j.version = int(j.version or 0) + 1
            j.updated_at = now_dt

            guard = session.get(DriveAccountMigrationGuardRow, owner_id)
            if guard is not None and guard.job_id == job_id and target_state == "paused":
                guard.guard_phase = "paused"
                guard.version = int(guard.version or 0) + 1
                guard.updated_at = now_dt
            session.flush()
            return public_migration_job(j)

    try:
        # 1. Acquire single owner-unique workspace write lock (§4.2 — never acquire twice!)
        try:
            ws_lock_id = native.acquire_workspace_write_lock(
                repo,
                owner_id,
                reason=f"drive_account_migration:{job_id}",
                ttl_seconds=workspace_lock_ttl_seconds,
                now=(clock() if clock else None),
            )
        except APIError as exc:
            return _settle_paused_or_queued(exc.code, exc.message, target_state="paused")

        lease_ctx = _AccountMigrationLeaseContext(
            repo,
            owner_id,
            job_id,
            lease_epoch=lease_epoch,
            lease_token=lease_token,
            workspace_lock_id=ws_lock_id,
            lease_ttl_seconds=lease_ttl_seconds,
            workspace_lock_ttl_seconds=workspace_lock_ttl_seconds,
            clock=clock,
            stopping=stopping,
        )

        # Load job config & initialize metrics
        with store.db_lock(), store.Session.begin() as session:
            store.begin_immediate(session)
            j = lease_ctx.assert_fenced_in_session(session, allowed_states=("queued", "preparing", "running"))
            src_acct = str(j.source_account_id)
            dst_acct = str(j.target_account_id)
            subdir = str(j.subdir)
            src_identity = dict(j.source_identity_json or {})
            dst_identity = dict(j.target_identity_json or {})
            opts = dict(j.options_json or {})
            metrics = _RuntimeMetrics.from_progress(j.progress_json)
            if j.state == "queued":
                j.state = "preparing"
                j.progress_json = {**(j.progress_json or {}), "stage": "preparing"}
                j.version = int(j.version or 0) + 1
                j.updated_at = utcnow()
            update_migration_guard_phase_in_tx(
                session, owner_id=owner_id, job_id=job_id, guard_phase="active"
            )

        src_scope = VaultScope(owner_id, src_acct, subdir)
        dst_scope = VaultScope(owner_id, dst_acct, subdir)

        # Verify no conflicting active session/job/cleanup on A or B
        for sc in (src_scope, dst_scope):
            idle, idle_code, idle_reason = drive_encryption_config.check_scope_idle(
                repo, sc, ignore_account_migration_job_id=job_id
            )
            if not idle:
                return _settle_paused_or_queued(
                    idle_code or "DEPENDENCY_BLOCKED",
                    idle_reason or "存在活跃会话或任务冲突",
                    target_state="paused",
                )

        # Construct strict physical DriveStorage clients (§1.2)
        try:
            if src_drive is None:
                src_drive = DriveStorage.for_physical_account(repo, owner_id, src_acct)
            if dst_drive is None:
                dst_drive = DriveStorage.for_physical_account(repo, owner_id, dst_acct)
            if str(getattr(src_drive, "account_id", "")) != src_acct:
                raise APIError("PHYSICAL_ACCOUNT_CHANGED", "源物理存储客户端账号不匹配", 409)
            if str(getattr(dst_drive, "account_id", "")) != dst_acct:
                raise APIError("PHYSICAL_ACCOUNT_CHANGED", "目标物理存储客户端账号不匹配", 409)
            verify_physical_identity_unchanged(src_drive, src_identity)
            verify_physical_identity_unchanged(dst_drive, dst_identity)
        except APIError as exc:
            return _settle_paused_or_queued(exc.code, exc.message, target_state="paused")

        # 2. Prepare keys on Target B (§3.1)
        prepare_job_keys(
            repo,
            owner_id,
            job_id,
            lease_ctx=lease_ctx,
            vault=vstore,
            fault_hook=key_fault_hook,
        )

        # 3. Verify/create isolated staging directory on Target B & check scope/target drift (§1.2, §4.2)
        _subdir_fid, staging_job_folder_id = _ensure_target_isolated_staging_dir(
            store, dst_drive, owner_id=owner_id, job_id=job_id, lease_ctx=lease_ctx
        )
        try:
            verify_job_scope_and_verified_targets(
                store, owner_id, job_id, src_drive=src_drive, dst_drive=dst_drive
            )
        except APIError as exc:
            return _settle_paused_or_queued(exc.code, exc.message, target_state="paused")

        # Load Vault keyrings into local memory only (NEVER persisted to DB/logs!)
        enc_mode = str(opts.get("encryption_mode") or "preserve")
        try:
            src_keyring = vstore.get_keyring(src_scope) if vstore.vault_exists(src_scope) else {}
            dst_keyring = vstore.get_keyring(dst_scope) if vstore.vault_exists(dst_scope) else {}
            dst_active_kid: str | None = None
            dst_active_mk: bytes | None = None
            if enc_mode in {"encrypt_plaintext_only", "reencrypt_all"}:
                dst_active_kid, dst_active_mk = vstore.get_active_key(dst_scope)
        except (DriveVaultError, drive_crypto.InvalidKeyError) as exc:
            return _settle_paused_or_queued("MISSING_KEY", str(exc)[:180], target_state="paused")

        # Transition preparing -> running
        with store.db_lock(), store.Session.begin() as session:
            store.begin_immediate(session)
            j = lease_ctx.assert_fenced_in_session(session, allowed_states=("preparing", "running"))
            if j.state != "running":
                j.state = "running"
                j.version = int(j.version or 0) + 1
            j.progress_json = {**(j.progress_json or {}), "stage": "running"}
            j.updated_at = utcnow()

        src_pid = str(src_identity.get("permission_id") or "")
        dst_pid = str(dst_identity.get("permission_id") or "")

        # Reconcile any leftover Colab CPU relay instances from prior epochs before processing items (§3.3, T10)
        from .drive_account_migration_colab import (
            MIGRATION_RELAY_POLL_INTERVAL_SECONDS,
            MigrationColabRelayManager,
            is_colab_cpu_feature_toggle_enabled,
            reconcile_job_relay_instances,
        )

        leftover_unconfirmed = reconcile_job_relay_instances(
            repo,
            owner_id,
            job_id,
            provider_factory=colab_provider_factory,
            clock=clock or time.time,
        )
        if leftover_unconfirmed:
            with store.db_lock(), store.Session.begin() as session:
                store.begin_immediate(session)
                j = lease_ctx.assert_fenced_in_session(session)
                j.progress_json = {**(j.progress_json or {}), "pending_instance_reconcile": leftover_unconfirmed}
            return _settle_paused_or_queued(
                "COLAB_INSTANCE_DESTROY_UNCONFIRMED",
                "存在尚未确认销毁的旧 Colab CPU 中转实例，为防止并发写入已暂停等待对账",
                target_state="paused",
            )

        with store.db_lock(), store.Session() as session:
            has_colab_items = (
                session.scalar(
                    select(DriveAccountMigrationItemRow.id)
                    .where(
                        DriveAccountMigrationItemRow.job_id == job_id,
                        DriveAccountMigrationItemRow.state.in_(("pending", "in_progress")),
                        DriveAccountMigrationItemRow.effective_transport == "colab_cpu",
                    )
                    .limit(1)
                )
                is not None
            )
            init_alloc_failures = int(
                ((session.get(DriveAccountMigrationJobRow, job_id) or job_row).progress_json or {}).get(
                    "colab_consecutive_alloc_failures"
                )
                or 0
            )

        if has_colab_items:
            if not is_colab_cpu_feature_toggle_enabled():
                return _settle_paused_or_queued(
                    "MIGRATION_PHASE_DISABLED",
                    "Colab CPU 云端中转通道当前已关闭，请通过通道变更预演切换为本机直传后恢复",
                    target_state="paused",
                )
            eff_colab_acct = str(
                opts.get("effective_colab_account_id") or opts.get("colab_account_id") or ""
            ).strip()
            if not eff_colab_acct:
                return _settle_paused_or_queued(
                    "COLAB_CPU_NO_ELIGIBLE_ACCOUNT",
                    "当前作业未绑定有效的 Colab CPU 中转账号，请重新预演或切换为本机直传",
                    target_state="paused",
                )
            if opts.get("colab_trust_accepted") is not True:
                return _settle_paused_or_queued(
                    "COLAB_TRUST_BOUNDARY_CONFIRMATION_REQUIRED",
                    "尚未确认 Colab CPU 信任边界与凭据下发告知，已拒绝启动云端中转",
                    target_state="paused",
                )
            colab_manager = MigrationColabRelayManager(
                repo,
                owner_id=owner_id,
                job_id=job_id,
                lease_epoch=lease_epoch,
                colab_account_id=eff_colab_acct,
                provider_factory=colab_provider_factory,
                executor_factory=colab_executor_factory,
                clock=clock or time.time,
                sleep=sleep or time.sleep,
                poll_interval=(
                    float(colab_poll_interval)
                    if colab_poll_interval is not None
                    else MIGRATION_RELAY_POLL_INTERVAL_SECONDS
                ),
                initial_consecutive_alloc_failures=init_alloc_failures,
            )

        # 4. Process items sequentially (concurrency = 1, §1.3 rule 5)
        processed = 0
        while True:
            if max_items is not None and processed >= max_items:
                return _settle_paused_or_queued(
                    "BATCH_SLICE_LIMIT",
                    "已达到单批次处理上限，等待继续执行",
                    target_state="queued",
                )

            lease_ctx.assert_alive_and_renew()
            metrics.sample_memory_and_staging(job_id)

            with store.db_lock(), store.Session() as session:
                next_item = session.scalar(
                    select(DriveAccountMigrationItemRow)
                    .where(
                        DriveAccountMigrationItemRow.job_id == job_id,
                        DriveAccountMigrationItemRow.state.in_(("pending", "in_progress")),
                    )
                    .order_by(
                        DriveAccountMigrationItemRow.created_at.asc(),
                        DriveAccountMigrationItemRow.id.asc(),
                    )
                    .limit(1)
                )
            if next_item is None:
                break

            try:
                _process_single_migration_item(
                    store,
                    owner_id=owner_id,
                    job_id=job_id,
                    item_id=next_item.id,
                    src_drive=src_drive,
                    dst_drive=dst_drive,
                    src_scope=src_scope,
                    dst_scope=dst_scope,
                    src_permission_id=src_pid,
                    dst_permission_id=dst_pid,
                    staging_job_folder_id=staging_job_folder_id,
                    vault_store=vstore,
                    src_keyring=src_keyring,
                    dst_keyring=dst_keyring,
                    dst_active_kid=dst_active_kid,
                    dst_active_mk=dst_active_mk,
                    lease_ctx=lease_ctx,
                    metrics=metrics,
                    colab_manager=colab_manager,
                    disk_usage_fn=disk_usage_fn,
                    disk_safety_margin_bytes=disk_safety_margin_bytes,
                    upload_chunk_bytes=upload_chunk_bytes,
                    checkpoint_hook=checkpoint_hook,
                    upload_hook=upload_hook,
                )
            except _ItemDriftConflict as exc:
                with store.db_lock(), store.Session.begin() as session:
                    store.begin_immediate(session)
                    lease_ctx.assert_fenced_in_session(session)
                    row = session.get(DriveAccountMigrationItemRow, next_item.id)
                    if row is not None:
                        row.state = "conflict"
                        row.error_code = exc.code
                        row.meta_json = {**(row.meta_json or {}), "error_message": exc.message[:240]}
                        row.updated_at = utcnow()
                _cleanup_item_staging(job_id, next_item.id)
            except _ItemTransferFailure as exc:
                with store.db_lock(), store.Session.begin() as session:
                    store.begin_immediate(session)
                    lease_ctx.assert_fenced_in_session(session)
                    row = session.get(DriveAccountMigrationItemRow, next_item.id)
                    if row is not None:
                        row.state = "failed"
                        row.error_code = exc.code[:128]
                        row.meta_json = {**(row.meta_json or {}), "error_message": exc.message[:240]}
                        row.updated_at = utcnow()

            processed += 1
            metrics.sample_memory_and_staging(job_id)

            # Persist live progress after each item
            with store.db_lock(), store.Session.begin() as session:
                store.begin_immediate(session)
                j = lease_ctx.assert_fenced_in_session(session)
                all_items = list(
                    session.scalars(
                        select(DriveAccountMigrationItemRow).where(DriveAccountMigrationItemRow.job_id == job_id)
                    ).all()
                )
                counts = compute_account_migration_item_counts(all_items)
                j.progress_json = {
                    **(j.progress_json or {}),
                    **counts,
                    **metrics.to_progress_patch(),
                    **_collect_colab_progress_fields(),
                    "stage": "running",
                }
                j.updated_at = utcnow()

        # Tear down exclusive Colab CPU instance immediately when copy loop completes (§3.3)!
        if colab_manager is not None:
            ok_end_td, err_end_td = colab_manager.teardown_current(reason="migration_copy_stage_completed")
            if not ok_end_td:
                return _settle_paused_or_queued(
                    "COLAB_INSTANCE_DESTROY_UNCONFIRMED",
                    f"复制阶段结束后销毁 Colab CPU 实例未确认（{err_end_td}），已暂停并记录待对账",
                    target_state="paused",
                )

        # 5. All items processed -> finalize copy stage!
        with store.db_lock(), store.Session.begin() as session:
            store.begin_immediate(session)
            j = lease_ctx.assert_fenced_in_session(session)
            all_items = list(
                session.scalars(
                    select(DriveAccountMigrationItemRow).where(DriveAccountMigrationItemRow.job_id == job_id)
                ).all()
            )
            counts = compute_account_migration_item_counts(all_items)
            now_dt = utcnow()

            if counts["failed_items"] > 0 or counts["conflict_items"] > 0:
                stg_rec = _reconcile_job_local_staging(job_id, expect_empty=False)
                j.paused_from_state = "running"
                j.state = "paused"
                j.lease_token = None
                j.lease_until = None
                j.progress_json = {
                    **(j.progress_json or {}),
                    **counts,
                    **metrics.to_progress_patch(),
                    **_collect_colab_progress_fields(),
                    "stage": "paused",
                    "pause_reason": "SOURCE_DRIFTED" if counts["conflict_items"] > 0 else "ITEMS_FAILED",
                    "pause_message": (
                        f"已完成扫描传输，存在 {counts['conflict_items']} 项冲突、{counts['failed_items']} 项失败，请检查处理"
                    ),
                    "staging_reconciled": stg_rec["reconciled"],
                    "staging_files_remaining": stg_rec["remaining_files"],
                    "staging_bytes_remaining": stg_rec["remaining_bytes"],
                }
                j.version = int(j.version or 0) + 1
                j.updated_at = now_dt
                update_migration_guard_phase_in_tx(
                    session, owner_id=owner_id, job_id=job_id, guard_phase="paused", now=now_dt
                )
                session.flush()
                return public_migration_job(j)

            stg_rec = _reconcile_job_local_staging(job_id, expect_empty=True)
            prog = {
                **(j.progress_json or {}),
                **counts,
                **metrics.to_progress_patch(),
                **_collect_colab_progress_fields(),
                "staging_reconciled": stg_rec["reconciled"],
                "staging_files_remaining": stg_rec["remaining_files"],
                "staging_bytes_remaining": stg_rec["remaining_bytes"],
            }
            prog.pop("pause_reason", None)
            prog.pop("pause_message", None)

            if j.phase_mode == "copy_only":
                # Phase 1A terminal state: copy_verified, release owner guard, forbid upgrade to cutover (§7.2, §8)
                prog["stage"] = "copy_verified"
                j.state = "copy_verified"
                j.lease_token = None
                j.lease_until = None
                j.progress_json = prog
                kp = dict(j.key_prep_json or {})
                j.finalization_json = {
                    **(j.finalization_json or {}),
                    "mode": "copy_only",
                    "completed_at": utc_isoformat(now_dt),
                    "staging_job_folder_id": staging_job_folder_id,
                    "source_untouched": True,
                    "target_published": False,
                    "delegations_rebound": False,
                    "added_readonly_key_ids": list(kp.get("added_readonly_key_ids") or []),
                    "staging_reconciled": stg_rec["reconciled"],
                }
                j.version = int(j.version or 0) + 1
                j.updated_at = now_dt
                release_migration_guard_in_tx(session, owner_id=owner_id, job_id=job_id)
            else:
                prog["stage"] = "awaiting_cutover"
                j.state = "awaiting_cutover"
                j.lease_token = None
                j.lease_until = None
                j.progress_json = prog
                j.version = int(j.version or 0) + 1
                j.updated_at = now_dt
                update_migration_guard_phase_in_tx(
                    session, owner_id=owner_id, job_id=job_id, guard_phase="active", now=now_dt
                )

            session.flush()
            return public_migration_job(j)

    except _PauseAccountJobSignal as sig:
        return _settle_paused_or_queued(sig.code, sig.message, target_state=sig.target_state)
    finally:
        if colab_manager is not None:
            with contextlib.suppress(Exception):
                colab_manager.teardown_current(reason="migration_job_finally")
        if ws_lock_id is not None:
            with contextlib.suppress(Exception):
                native.release_workspace_write_lock(repo, owner_id, ws_lock_id)
        if owns_src and src_drive is not None and getattr(src_drive, "_owns_client", False):
            src_drive.client.close()
        if owns_dst and dst_drive is not None and getattr(dst_drive, "_owns_client", False):
            dst_drive.client.close()


# ---------------------------------------------------------------------------
# Idempotent Lifecycle Control Commands (Pause, Resume, Retry-Failed, Cancel) (§6.3, §7.2)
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


def pause_migration_job(
    store_or_repo,
    owner_id: str,
    job_id: str,
    *,
    idempotency_key: str,
    expected_version: int | None = None,
) -> dict[str, Any]:
    """Safely pause a pre-publish migration job, fencing any in-flight worker via ``lease_epoch`` (§4.2, §7.2)."""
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
        current_migration_stage,
        get_migration_capabilities,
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
    from .drive_account_migration import get_migration_capabilities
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


def preview_migration_cleanup(
    repo: Repository,
    owner_id: str,
    job_id: str,
    *,
    action: str = "target_staged",
    source_storage: DriveStorage | None = None,
    target_storage: DriveStorage | None = None,
    vault: DriveVaultStore | None = None,
    ttl_seconds: int = DEFAULT_PREVIEW_TTL_SECONDS,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Build an immutable cleanup preview strictly bound to ``(owner, job, action, physical_drive, candidates)`` (§6.3, §6.4, §7.2).

    - ``action='source_trash'`` is strictly gated behind ``source_trash_enabled`` (Phase 4).
    - ``action='target_staged'`` requires ``copy_enabled`` and is allowed ONLY on ``copy_verified``,
      ``cancelled``, or uncommitted ``failed`` jobs.
    - Lists ONLY ``target_origin == 'created'`` copies with job creation evidence whose parent chain,
      name, revision, and checksum remain unmodified and unreferenced. ``reused``, ``metadata_only``,
      modified, or unrelated files are ALWAYS retained!
    """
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
    if norm_action != "target_staged":
        raise APIError("VALIDATION_ERROR", f"不支持的清理预演动作：{action}", 422)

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
            if expected_size is not None and _parse_int_or_none(meta.get("size")) != int(expected_size):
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
                    "size": _parse_int_or_none(meta.get("size")) or 0,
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
    """Consume a ``target_staged_cleanup`` or ``source_trash_cleanup`` preview (§6.3, §6.4, §7.2, T07, T12).

    Invariants:
    - NEVER permanently deletes (`DELETE`); ONLY calls ``PATCH {'trashed': True}``!
    - ``target_staged`` NEVER touches Source A; ``source_trash`` requires verified B copy safety!
    - Scope can only shrink (`selected_file_ids` must be a subset of preview's `eligible_items`).
    - Re-verifies every file's parent, name, revision, and checksum right before trashing; modified files are retained!
    - Job-created folders are trashed ONLY if created by this job and confirmed completely empty!
    """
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
    if norm_action != "target_staged":
        raise APIError("VALIDATION_ERROR", f"不支持的清理动作：{action}", 422)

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
            if _parse_int_or_none(meta.get("size")) != int(entry.get("size") or 0):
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
