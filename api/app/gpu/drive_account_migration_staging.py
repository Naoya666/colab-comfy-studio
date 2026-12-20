"""Local staging security, bounded resource metrics, disk budget checks, and internal copy flow signals
for cross-account Google Drive migration.

Kept free of ``drive_account_migration``, ``drive_account_migration_copy``, Drive HTTP clients,
Native workspace/SSH, FastAPI, and Pillow imports so lower-layer modules (upload, colab relay,
cutover, controls) share a single authoritative staging and signal layer without cycles.

Specification: ``docs/specs/GOOGLE_DRIVE_CROSS_ACCOUNT_MIGRATION.md`` (§1.3 rule 5, §3.2, §6.1, T11).
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import resource
import shutil
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .drive_account_migration_jobs_db import (
    account_migration_staging_root_dir,
    remove_account_migration_staging_directory,
    validate_staging_component,
)

STREAM_READ_BYTES = 64 * 1024
DEFAULT_VPS_STAGING_SAFETY_MARGIN_BYTES = 64 * 1024 * 1024  # 64 MiB (§6.1)


def _parse_nonneg_int_or_none(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        parsed = int(val)
        return parsed if parsed >= 0 else None
    except (TypeError, ValueError):
        return None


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
            container_memory_current_bytes=_parse_nonneg_int_or_none(p.get("container_memory_current_bytes")),
            container_memory_peak_bytes=_parse_nonneg_int_or_none(p.get("container_memory_peak_bytes")),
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
