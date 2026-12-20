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
    clock: Callable[[], float] | None = None,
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

    def _settle_paused_or_queued(code: str, message: str, *, target_state: str = "paused") -> dict[str, Any]:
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
                    "stage": "running",
                }
                j.updated_at = utcnow()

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
        return {**res, "replayed": False}


def resume_migration_job(
    repo: Repository,
    owner_id: str,
    job_id: str,
    *,
    idempotency_key: str,
    expected_version: int | None = None,
    source_storage: DriveStorage | None = None,
    target_storage: DriveStorage | None = None,
    vault: DriveVaultStore | None = None,
) -> dict[str, Any]:
    """Re-verify idle admission, physical identity, policy/key stability, and scope/target drift before resuming (§4.2, T07)."""
    require_migration_capability("copy_enabled")
    idem = _require_idempotency_key(idempotency_key, "恢复迁移作业")
    store = repo.store
    req_hash = _sha256_json({"action": "resume", "job_id": job_id, "expected_version": expected_version})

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
        src_acct = str(job_snap.source_account_id)
        dst_acct = str(job_snap.target_account_id)
        subdir = str(job_snap.subdir)
        opts = dict(job_snap.options_json or {})
        kp = dict(job_snap.key_prep_json or {})
        prow = session.get(DriveAccountMigrationPreviewRow, job_snap.preview_id)
        scope_doc = (prow.scope_json if prow and isinstance(prow.scope_json, dict) else {}) or {}

    src_scope = VaultScope(owner_id, src_acct, subdir)
    dst_scope = VaultScope(owner_id, dst_acct, subdir)
    for label, sc in (("源账号", src_scope), ("目标账号", dst_scope)):
        idle, code, reason = drive_encryption_config.check_scope_idle(
            repo, sc, ignore_account_migration_job_id=job_id
        )
        if not idle:
            raise APIError(code or "DEPENDENCY_BLOCKED", f"{label}存在并发活动冲突：{reason}", 409)

    # Check policy_version & target Vault active key stability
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
    try:
        verify_job_scope_and_verified_targets(
            store, owner_id, job_id, src_drive=src_drive, dst_drive=dst_drive
        )
    finally:
        if owns_src and getattr(src_drive, "_owns_client", False):
            src_drive.client.close()
        if owns_dst and getattr(dst_drive, "_owns_client", False):
            dst_drive.client.close()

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

        now = utcnow()
        items = list(
            session.scalars(
                select(DriveAccountMigrationItemRow).where(DriveAccountMigrationItemRow.job_id == job.id)
            ).all()
        )
        if any(it.state == "conflict" and it.bucket in {"native_workspace", "native_plugins", "native_input"} for it in items):
            raise APIError("SOURCE_DRIFTED", "存在核心工作区漂移冲突项，无法恢复旧作业，请取消后重新预演", 409)

        for it in items:
            if it.state == "in_progress":
                it.state = "pending"
                it.updated_at = now
        counts = compute_account_migration_item_counts(items)
        prog = {**(job.progress_json or {}), **counts, "stage": "queued"}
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
        update_migration_guard_phase_in_tx(
            session, owner_id=owner_id, job_id=job.id, guard_phase="active", now=now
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
                created_at=now,
                updated_at=now,
            )
        )
        session.flush()
        return {**res, "replayed": False}


def retry_failed_migration_items(
    repo: Repository,
    owner_id: str,
    job_id: str,
    *,
    idempotency_key: str,
    expected_version: int | None = None,
) -> dict[str, Any]:
    """Reset failed items to ``pending`` and re-queue the job (§7.2)."""
    require_migration_capability("copy_enabled")
    idem = _require_idempotency_key(idempotency_key, "重试失败项")
    store = repo.store
    req_hash = _sha256_json({"action": "retry_failed", "job_id": job_id, "expected_version": expected_version})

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
        prog = {**(job.progress_json or {}), **counts, "stage": "queued"}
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
    target_storage: DriveStorage | None = None,
    ttl_seconds: int = DEFAULT_PREVIEW_TTL_SECONDS,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Build an immutable cleanup preview strictly bound to ``(owner, job, action, physical_drive, candidates)`` (§6.3, §7.2).

    - ``action='source_trash'`` is strictly gated behind ``source_trash_enabled`` (Phase 4).
    - ``action='target_staged'`` requires ``copy_enabled`` and is allowed ONLY on ``copy_verified``,
      ``cancelled``, or uncommitted ``failed`` jobs.
    - Lists ONLY ``target_origin == 'created'`` copies with job creation evidence whose parent chain,
      name, revision, and checksum remain unmodified and unreferenced. ``reused``, ``metadata_only``,
      modified, or unrelated files are ALWAYS retained!
    """
    norm_action = str(action or "target_staged").strip().lower()
    if norm_action == "source_trash":
        require_migration_capability("source_trash_enabled")
        raise APIError("MIGRATION_PHASE_DISABLED", "源端回收接口尚未在当前阶段开放", 403)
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
    target_storage: DriveStorage | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Consume a ``target_staged_cleanup`` preview and move confirmed B staged copies to B's Trash (§6.3, §7.2, T07).

    Invariants:
    - NEVER permanently deletes (`DELETE`); ONLY calls ``PATCH {'trashed': True}`` on Target B!
    - NEVER touches Source A!
    - Scope can only shrink (`selected_file_ids` must be a subset of preview's `eligible_items`).
    - Re-verifies every file's parent, name, revision, and checksum right before trashing; modified files are retained!
    - Job-created folders are trashed ONLY if created by this job and confirmed completely empty!
    """
    norm_action = str(action or "target_staged").strip().lower()
    if norm_action == "source_trash":
        require_migration_capability("source_trash_enabled")
        raise APIError("MIGRATION_PHASE_DISABLED", "源端回收接口尚未在当前阶段开放", 403)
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
