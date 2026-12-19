"""Pure-stdlib incremental Google Drive sync daemon for Native ComfyUI Colab VMs.

Replaces ``rclone mount`` (FUSE) with a local SSD workspace
(``/content/ai-studio/native/workspace/<native_drive_subdir>/{user,input,output,warmup}``)
backed by Google Drive API v3 (``native_drive_client.py``) and a crash-safe SQLite
WAL queue (``sync-queue.db``).

Implements Phase 3 of ``docs/specs/NATIVE_COMFYUI_DRIVE_API_SYNC.md``:
- SQLite WAL ``file_baselines`` + ``upload_jobs`` + ``pregen_id_pool`` + ``completed_uploads``
- Crash-idempotent recovery using persisted ``pregen_file_id`` and ``308``/``Range`` probes
- Boot hydration: blocking ``user/`` & ``warmup/``, bounded newest-first ``input/``,
  empty ``output/``
- Dual-threshold disk protection for ``input/`` background backfill
  (``NATIVE_INPUT_HYDRATE_MAX_MB`` cap + ``max(local_min_free_gb, 20)`` GiB free floor)
- Anti-partial-write detection (``/proc/[0-9]*/fd`` + ``fdinfo`` + two-sample stability)
- Transactional SQLite snapshot uploads (``?mode=ro`` + ``sqlite3.backup()``)
- Strict cloud deletion policy (no auto-delete on local absence; explicit ``POST /delete``
  restricted to ``warmup/`` with boundary & traversal checks)
- Local loopback HTTP control plane (``127.0.0.1:5573``) with 256-bit Bearer token auth
  and redacted diagnostics
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import ctypes
import fnmatch
import gc
import hashlib
import hmac
import http.client
import http.server
import json
import logging
import os
import posixpath
import re
import secrets
import shutil
import signal
import socketserver
import sqlite3
import sys
import tempfile
import threading
import time
import urllib.parse
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator

try:
    from .native_drive_client import (
        DEFAULT_UPLOAD_CHUNK_BYTES,
        DriveAuthError,
        DriveBoundaryError,
        DriveChecksumError,
        DriveClientError,
        DriveConflictError,
        DriveNotFoundError,
        DriveSecurityError,
        DriveUploadError,
        DriveValidationError,
        NativeDriveClient,
        build_output_app_properties,
        compute_file_md5_and_size,
        normalize_relpath,
        redact_sensitive_text,
        validate_app_properties,
        validate_file_id,
        validate_subdir_name,
    )
except ImportError:  # Standalone deployment under /content/ai-studio/native
    from native_drive_client import (
        DEFAULT_UPLOAD_CHUNK_BYTES,
        DriveAuthError,
        DriveBoundaryError,
        DriveChecksumError,
        DriveClientError,
        DriveConflictError,
        DriveNotFoundError,
        DriveSecurityError,
        DriveUploadError,
        DriveValidationError,
        NativeDriveClient,
        build_output_app_properties,
        compute_file_md5_and_size,
        normalize_relpath,
        redact_sensitive_text,
        validate_app_properties,
        validate_file_id,
        validate_subdir_name,
    )

LOG = logging.getLogger("studio.native_drive_sync")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_SYNC_HOST = "127.0.0.1"
DEFAULT_SYNC_PORT = 5573

DEFAULT_INPUT_HYDRATE_BOOT_MB = 512
DEFAULT_INPUT_HYDRATE_BOOT_TIMEOUT_SEC = 25.0
DEFAULT_INPUT_HYDRATE_MAX_MB = 2048
DEFAULT_MIN_FREE_GB = 20
HARD_MIN_FREE_GB = 20

DEFAULT_SCAN_INTERVAL_SEC = 0.5
DEFAULT_FILE_SETTLE_SEC = 1.0
DEFAULT_MEDIA_SETTLE_SEC = 1.5
MEDIA_SIZE_THRESHOLD_BYTES = 8 * 1024 * 1024

DEFAULT_MAX_JOB_ATTEMPTS = 5
PREGEN_ID_BATCH_SIZE = 20
SQLITE_SNAPSHOT_MAX_MB = 256
SQLITE_SNAPSHOT_TIMEOUT_SEC = 10.0
RECENT_UPLOADS_LIMIT = 50
HYDRATE_CONCURRENCY = 4

SYNC_CATEGORIES: tuple[str, ...] = ("output", "warmup", "user", "input")
CATEGORY_PRIORITY: dict[str, int] = {
    "output": 0,
    "warmup": 1,
    "user": 2,
    "input": 3,
}
DEFAULT_CATEGORY_DEBOUNCE_SEC: dict[str, float] = {
    "output": 0.0,
    "warmup": 1.0,
    "user": 2.0,
    "input": 2.0,
}
EXPLICIT_DELETE_ALLOWED_CATEGORIES: frozenset[str] = frozenset({"warmup"})

MEDIA_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".mp4",
        ".webm",
        ".mkv",
        ".mov",
        ".avi",
        ".gif",
        ".wav",
        ".flac",
        ".mp3",
        ".ogg",
        ".m4v",
        ".m4a",
    }
)
SQLITE_EXTENSIONS: frozenset[str] = frozenset({".db", ".sqlite", ".sqlite3"})
SQLITE_COMPANION_SUFFIXES: tuple[str, ...] = ("-wal", "-shm", "-journal")
IGNORED_SUFFIXES: tuple[str, ...] = (".tmp", ".part", ".lock", "-wal", "-shm", "-journal")
IGNORED_PREFIXES: tuple[str, ...] = (".studio-workflow-", ".drive-dl-", ".sync-snap-")
IGNORED_EXACT_NAMES: frozenset[str] = frozenset({".DS_Store", "Thumbs.db"})

ACTIVE_JOB_STATES: tuple[str, ...] = ("pending", "id_allocated", "uploading", "verifying")
INCOMPLETE_RECOVERY_STATES: tuple[str, ...] = ("id_allocated", "uploading", "verifying")


class SyncControlError(RuntimeError):
    """Raised when an authenticated control-plane call to 127.0.0.1:5573 fails."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        self.status_code = status_code
        super().__init__(message)


class SqliteSnapshotError(RuntimeError):
    """Transient error taking a consistent read-only SQLite backup snapshot."""


# ---------------------------------------------------------------------------
# Environment, Token & Atomic File Helpers
# ---------------------------------------------------------------------------


def _env_int(name: str, default: int, *, minimum: int = 0) -> int:
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        return max(minimum, int(str(raw).strip()))
    except ValueError:
        return default


def _env_float(name: str, default: float, *, minimum: float = 0.0) -> float:
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        return max(minimum, float(str(raw).strip()))
    except ValueError:
        return default


def atomic_write_bytes(path: Path | str, data: bytes, *, mode: int = 0o600) -> Path:
    """Atomically write ``data`` to ``path`` with strict permissions."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}-", suffix=".tmp", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        os.chmod(tmp_path, mode)
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp_path, mode)
        os.replace(tmp_path, target)
        os.chmod(target, mode)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return target


def atomic_write_json(path: Path | str, payload: dict[str, Any], *, mode: int = 0o600) -> Path:
    raw = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True).encode("utf-8")
    return atomic_write_bytes(path, raw, mode=mode)


def ensure_sync_token(root: Path | str) -> str:
    """Ensure ``<root>/sync-token`` exists with a 256-bit random token and 0600 permissions."""
    token_path = Path(root) / "sync-token"
    if token_path.is_symlink():
        raise DriveSecurityError("sync-token must not be a symlink")
    if token_path.is_file():
        existing = token_path.read_text(encoding="utf-8").strip()
        if len(existing) >= 32:
            try:
                os.chmod(token_path, 0o600)
            except OSError:
                pass
            return existing
    token = secrets.token_hex(32)
    atomic_write_bytes(token_path, (token + "\n").encode("ascii"), mode=0o600)
    return token


def read_sync_token(root: Path | str) -> str | None:
    """Read ``<root>/sync-token`` if present (refusing symlinks)."""
    token_path = Path(root) / "sync-token"
    if token_path.is_symlink() or not token_path.is_file():
        return None
    try:
        token = token_path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return token if len(token) >= 16 else None


def resolve_sync_addr(root: Path | str, explicit_addr: str | None = None) -> str:
    """Resolve the loopback ``host:port`` for the local sync daemon."""
    if explicit_addr and str(explicit_addr).strip():
        addr = str(explicit_addr).strip()
    else:
        addr = f"{DEFAULT_SYNC_HOST}:{DEFAULT_SYNC_PORT}"
        state_path = Path(root) / "sync-state.json"
        if state_path.is_file() and not state_path.is_symlink():
            try:
                data = json.loads(state_path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and isinstance(data.get("sync_addr"), str) and data["sync_addr"].strip():
                    addr = data["sync_addr"].strip()
            except (OSError, ValueError):
                pass
    parsed = urllib.parse.urlsplit(f"http://{addr}" if "://" not in addr else addr)
    host = (parsed.hostname or "").lower()
    if host not in {"127.0.0.1", "localhost"}:
        raise DriveSecurityError(f"Refused non-loopback sync control address: {addr!r}")
    port = parsed.port or DEFAULT_SYNC_PORT
    return f"127.0.0.1:{port}"


def request_sync_control(
    root: Path | str,
    method: str,
    endpoint: str,
    *,
    payload: dict[str, Any] | None = None,
    sync_addr: str | None = None,
    token: str | None = None,
    timeout: float = 30.0,
) -> tuple[int, dict[str, Any]]:
    """Send a Bearer-authenticated loopback HTTP request to the local sync control server."""
    resolved_token = token if token is not None else read_sync_token(root)
    if not resolved_token:
        raise SyncControlError("Missing sync-token for local sync control request", status_code=401)
    addr = resolve_sync_addr(root, sync_addr)
    parsed = urllib.parse.urlsplit(f"http://{addr}")
    port = parsed.port or DEFAULT_SYNC_PORT
    clean_ep = endpoint if endpoint.startswith("/") else f"/{endpoint}"
    headers = {
        "Authorization": f"Bearer {resolved_token}",
        "Accept": "application/json",
        "Connection": "close",
    }
    body: bytes | None = None
    if payload is not None:
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        headers["Content-Type"] = "application/json; charset=utf-8"
        headers["Content-Length"] = str(len(body))
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request(method.upper(), clean_ep, body=body, headers=headers)
        resp = conn.getresponse()
        status = int(resp.status)
        raw = resp.read()
    except (http.client.HTTPException, TimeoutError, OSError) as exc:
        raise SyncControlError(
            redact_sensitive_text(f"Sync control request failed: {exc}", (resolved_token,))
        ) from None
    finally:
        try:
            conn.close()
        except Exception:
            pass

    try:
        parsed_body = json.loads(raw.decode("utf-8")) if raw else {}
    except (ValueError, UnicodeDecodeError):
        parsed_body = {"raw": redact_sensitive_text(raw.decode("utf-8", errors="replace")[:200], (resolved_token,))}
    if not isinstance(parsed_body, dict):
        parsed_body = {"data": parsed_body}
    return status, parsed_body


def proc_start_id(pid: int, *, proc_root: Path = Path("/proc")) -> str | None:
    try:
        raw = (proc_root / str(pid) / "stat").read_text(encoding="utf-8")
        return raw.rsplit(")", 1)[1].split()[19]
    except (OSError, IndexError, ValueError):
        return None


# ---------------------------------------------------------------------------
# File Filtering, Path Safety, Open-Write Scan & SQLite Snapshot
# ---------------------------------------------------------------------------


def is_ignored_filename(name: str) -> bool:
    """Return True for logs, temp/part/lock files, and SQLite WAL/SHM/journal sidecars."""
    if not name:
        return True
    if name in IGNORED_EXACT_NAMES:
        return True
    lower = name.lower()
    if fnmatch.fnmatch(lower, "comfyui*.log") or fnmatch.fnmatch(lower, "comfyui*.log.*"):
        return True
    if lower.endswith(IGNORED_SUFFIXES):
        return True
    if any(name.startswith(prefix) for prefix in IGNORED_PREFIXES):
        return True
    return False


def is_ignored_relpath(relpath: str) -> bool:
    """Return True if any segment of ``relpath`` is an ignored temp/log/lock/WAL file."""
    parts = [p for p in relpath.replace("\\", "/").split("/") if p]
    if not parts:
        return True
    if is_ignored_filename(parts[-1]):
        return True
    for seg in parts[:-1]:
        if seg in {".", "..", "__pycache__"} or seg.startswith(".sync-snap-"):
            return True
    return False


def is_sqlite_file(path: Path | str) -> bool:
    return Path(path).suffix.lower() in SQLITE_EXTENSIONS


def is_media_file(path: Path | str, size: int = 0) -> bool:
    return Path(path).suffix.lower() in MEDIA_EXTENSIONS or int(size) >= MEDIA_SIZE_THRESHOLD_BYTES


def category_of_relpath(relpath: str) -> str | None:
    norm = normalize_relpath(relpath)
    first = norm.split("/", 1)[0]
    return first if first in SYNC_CATEGORIES else None


def relpath_short_hash(relpath: str) -> str:
    return hashlib.sha256(normalize_relpath(relpath).encode("utf-8")).hexdigest()[:24]


def _resolve_safe_local_path(workspace_subdir: Path, relpath: str) -> Path:
    """Resolve ``workspace_subdir / relpath`` rejecting symlinks and path escapes."""
    norm = normalize_relpath(relpath)
    if workspace_subdir.is_symlink():
        raise DriveSecurityError("Workspace root must not be a symlink")
    root_resolved = workspace_subdir.resolve()
    current = workspace_subdir
    for part in norm.split("/"):
        current = current / part
        if current.is_symlink():
            raise DriveSecurityError(f"Symlink path refused inside workspace: {norm!r}")
    resolved = current.resolve()
    if not resolved.is_relative_to(root_resolved) or resolved == root_resolved:
        raise DriveSecurityError(f"Workspace path escapes root: {norm!r}")
    return current


def scan_open_writes(
    workspace_subdir: Path,
    *,
    proc_root: Path = Path("/proc"),
    include_sqlite: bool = False,
) -> set[str]:
    """Scan ``/proc/[0-9]*/fd`` + ``fdinfo`` for files under ``workspace_subdir`` opened for writing."""
    open_relpaths: set[str] = set()
    if not proc_root.is_dir():
        return open_relpaths
    raw_prefix = str(workspace_subdir).rstrip("/") + "/"
    try:
        resolved_prefix = str(workspace_subdir.resolve()).rstrip("/") + "/"
    except OSError:
        resolved_prefix = raw_prefix
    prefixes = (resolved_prefix,) if resolved_prefix == raw_prefix else (resolved_prefix, raw_prefix)

    try:
        proc_entries = list(proc_root.iterdir())
    except OSError:
        return open_relpaths

    for process in proc_entries:
        if not process.name.isdigit():
            continue
        fd_dir = process / "fd"
        try:
            fds = list(fd_dir.iterdir())
        except OSError:
            continue
        for fd in fds:
            try:
                target = os.readlink(fd)
            except OSError:
                continue
            # Linux appends " (deleted)" when an open file was unlinked.
            if target.endswith(" (deleted)"):
                target = target[: -len(" (deleted)")]
            matched_prefix = next((p for p in prefixes if target.startswith(p)), None)
            if matched_prefix is None:
                continue
            raw_rel = target[len(matched_prefix) :]
            try:
                rel = normalize_relpath(raw_rel)
            except DriveClientError:
                continue
            if is_ignored_relpath(rel):
                continue
            if not include_sqlite and is_sqlite_file(rel):
                continue
            try:
                info = (process / "fdinfo" / fd.name).read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            flags_val: int | None = None
            for line in info.splitlines():
                if line.startswith("flags:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        try:
                            flags_val = int(parts[1], 8)
                        except ValueError:
                            flags_val = None
                    break
            # O_WRONLY (1) or O_RDWR (2) => flags & 3 != 0
            if flags_val is not None and (flags_val & 3):
                open_relpaths.add(rel)
    return open_relpaths


def _sqlite_change_stamp(path: Path) -> tuple[int, int, int, int] | None:
    """Return ``(db_mtime_ns, db_size, wal_mtime_ns, wal_size)`` to detect WAL-mode writes."""
    try:
        st = path.stat()
    except OSError:
        return None
    wal = Path(str(path) + "-wal")
    try:
        wst = wal.stat()
        wal_mtime, wal_size = wst.st_mtime_ns, wst.st_size
    except OSError:
        wal_mtime, wal_size = 0, 0
    return (st.st_mtime_ns, st.st_size, wal_mtime, wal_size)


def create_sqlite_snapshot(
    source_path: Path | str,
    dest_path: Path | str,
    *,
    max_mb: int = SQLITE_SNAPSHOT_MAX_MB,
    timeout_sec: float = SQLITE_SNAPSHOT_TIMEOUT_SEC,
) -> tuple[str, int]:
    """Create a transactionally consistent snapshot of a live SQLite DB via ``?mode=ro`` + ``backup()``."""
    src = Path(source_path)
    dst = Path(dest_path)
    if src.is_symlink() or not src.is_file():
        raise SqliteSnapshotError(f"SQLite source is not a regular file: {src.name}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".sync-snap-", suffix=".sqlite", dir=str(dst.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    deadline = time.monotonic() + max(1.0, float(timeout_sec))

    def _check_progress(_status: int, _remaining: int, _total: int) -> None:
        if time.monotonic() >= deadline:
            raise SqliteSnapshotError(f"SQLite snapshot timed out for {src.name}")

    try:
        os.chmod(tmp_path, 0o600)
        uri = src.resolve().as_uri() + "?mode=ro"
        try:
            with closing(sqlite3.connect(uri, uri=True, timeout=1.0)) as source:
                source.execute("BEGIN")
                page_size = int(source.execute("PRAGMA page_size").fetchone()[0])
                page_count = int(source.execute("PRAGMA page_count").fetchone()[0])
                if page_size * page_count > int(max_mb) * 1024 * 1024:
                    raise SqliteSnapshotError(f"SQLite snapshot exceeds {max_mb} MiB limit: {src.name}")
                with closing(sqlite3.connect(str(tmp_path))) as target:
                    source.backup(target, pages=256, progress=_check_progress)
        except sqlite3.Error as exc:
            raise SqliteSnapshotError(f"Cannot snapshot SQLite database {src.name}: {exc}") from None

        os.chmod(tmp_path, 0o600)
        os.replace(tmp_path, dst)
        os.chmod(dst, 0o600)
        return compute_file_md5_and_size(dst)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


@contextmanager
def sqlite_snapshot(
    source_path: Path | str,
    *,
    max_mb: int = SQLITE_SNAPSHOT_MAX_MB,
    timeout_sec: float = SQLITE_SNAPSHOT_TIMEOUT_SEC,
) -> Iterator[Path]:
    """Context manager yielding a temporary transactionally consistent SQLite snapshot."""
    src = Path(source_path)
    with tempfile.TemporaryDirectory(prefix="studio-sync-db-") as temp_dir:
        snap = Path(temp_dir) / src.name
        create_sqlite_snapshot(src, snap, max_mb=max_mb, timeout_sec=timeout_sec)
        yield snap


# ---------------------------------------------------------------------------
# SQLite WAL Queue & Baseline Store (`sync-queue.db`)
# ---------------------------------------------------------------------------


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS file_baselines (
    relpath TEXT PRIMARY KEY,
    category TEXT NOT NULL,
    drive_file_id TEXT NOT NULL,
    md5 TEXT NOT NULL,
    size INTEGER NOT NULL,
    remote_modified_time TEXT,
    local_mtime_ns INTEGER NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS upload_jobs (
    job_id TEXT PRIMARY KEY,
    relpath TEXT NOT NULL,
    category TEXT NOT NULL,
    op TEXT NOT NULL,
    local_mtime_ns INTEGER NOT NULL,
    local_size INTEGER NOT NULL,
    local_md5 TEXT NOT NULL,
    expected_file_id TEXT,
    expected_md5 TEXT,
    pregen_file_id TEXT,
    upload_session_uri TEXT,
    confirmed_offset INTEGER NOT NULL DEFAULT 0,
    app_props_json TEXT,
    snapshot_path TEXT,
    prompt_id TEXT,
    state TEXT NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0,
    next_retry_at REAL NOT NULL DEFAULT 0,
    last_error TEXT,
    drive_file_id TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_upload_jobs_state ON upload_jobs(state, next_retry_at);
CREATE INDEX IF NOT EXISTS idx_upload_jobs_relpath ON upload_jobs(relpath, state);

CREATE TABLE IF NOT EXISTS pregen_id_pool (
    file_id TEXT PRIMARY KEY,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS completed_uploads (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT UNIQUE NOT NULL,
    lease_id TEXT NOT NULL,
    relpath TEXT NOT NULL,
    relpath_hash TEXT NOT NULL,
    category TEXT NOT NULL,
    drive_file_id TEXT NOT NULL,
    md5 TEXT NOT NULL,
    size INTEGER NOT NULL,
    prompt_id TEXT,
    uploaded_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_completed_uploads_relpath ON completed_uploads(relpath, seq);

CREATE TABLE IF NOT EXISTS input_backfill_queue (
    relpath TEXT PRIMARY KEY,
    drive_file_id TEXT NOT NULL,
    md5 TEXT,
    size INTEGER NOT NULL,
    remote_modified_time TEXT,
    state TEXT NOT NULL,
    sort_order INTEGER NOT NULL DEFAULT 0,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS sync_meta (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL,
    updated_at REAL NOT NULL
);
"""


class SyncQueueStore:
    """Thread-safe SQLite WAL persistence for baselines, upload jobs, and completions."""

    def __init__(self, db_path: Path | str, *, clock: Callable[[], float] = time.time) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._clock = clock
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), timeout=10.0, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA busy_timeout=5000")
            self._conn.executescript(_SCHEMA_SQL)
            self._conn.commit()
        self._enforce_permissions()

    def _enforce_permissions(self) -> None:
        for candidate in (
            self.db_path,
            Path(str(self.db_path) + "-wal"),
            Path(str(self.db_path) + "-shm"),
        ):
            if candidate.is_file() and not candidate.is_symlink():
                try:
                    os.chmod(candidate, 0o600)
                except OSError:
                    pass

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except Exception:
                pass

    # ------------------------------------------------------------------
    # file_baselines
    # ------------------------------------------------------------------

    def upsert_baseline(
        self,
        *,
        relpath: str,
        category: str,
        drive_file_id: str,
        md5: str,
        size: int,
        remote_modified_time: str | None,
        local_mtime_ns: int,
    ) -> None:
        norm = normalize_relpath(relpath)
        now = float(self._clock())
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO file_baselines
                    (relpath, category, drive_file_id, md5, size, remote_modified_time, local_mtime_ns, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(relpath) DO UPDATE SET
                    category = excluded.category,
                    drive_file_id = excluded.drive_file_id,
                    md5 = excluded.md5,
                    size = excluded.size,
                    remote_modified_time = excluded.remote_modified_time,
                    local_mtime_ns = excluded.local_mtime_ns,
                    updated_at = excluded.updated_at
                """,
                (
                    norm,
                    category,
                    drive_file_id,
                    md5.lower(),
                    int(size),
                    remote_modified_time,
                    int(local_mtime_ns),
                    now,
                ),
            )
            self._conn.commit()

    def touch_baseline_mtime(self, relpath: str, local_mtime_ns: int) -> None:
        norm = normalize_relpath(relpath)
        now = float(self._clock())
        with self._lock:
            self._conn.execute(
                "UPDATE file_baselines SET local_mtime_ns = ?, updated_at = ? WHERE relpath = ?",
                (int(local_mtime_ns), now, norm),
            )
            self._conn.commit()

    def get_baseline(self, relpath: str) -> dict[str, Any] | None:
        norm = normalize_relpath(relpath)
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM file_baselines WHERE relpath = ?",
                (norm,),
            ).fetchone()
            return dict(row) if row is not None else None

    def delete_baseline(self, relpath: str) -> None:
        norm = normalize_relpath(relpath)
        with self._lock:
            self._conn.execute("DELETE FROM file_baselines WHERE relpath = ?", (norm,))
            self._conn.commit()

    def list_baselines(self, category: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            if category is not None:
                rows = self._conn.execute(
                    "SELECT * FROM file_baselines WHERE category = ? ORDER BY relpath",
                    (category,),
                ).fetchall()
            else:
                rows = self._conn.execute("SELECT * FROM file_baselines ORDER BY relpath").fetchall()
            return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # upload_jobs & pregen_id_pool
    # ------------------------------------------------------------------

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM upload_jobs WHERE job_id = ?", (job_id,)).fetchone()
            return dict(row) if row is not None else None

    def get_active_jobs_for_relpath(self, relpath: str) -> list[dict[str, Any]]:
        norm = normalize_relpath(relpath)
        placeholders = ",".join("?" for _ in ACTIVE_JOB_STATES)
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM upload_jobs WHERE relpath = ? AND state IN ({placeholders}) ORDER BY created_at ASC",
                (norm, *ACTIVE_JOB_STATES),
            ).fetchall()
            return [dict(r) for r in rows]

    def enqueue_job(
        self,
        *,
        relpath: str,
        category: str,
        op: str,
        local_mtime_ns: int,
        local_size: int,
        local_md5: str,
        expected_file_id: str | None = None,
        expected_md5: str | None = None,
        app_props: dict[str, str] | None = None,
        snapshot_path: str | None = None,
        prompt_id: str | None = None,
    ) -> tuple[str, bool, list[str]]:
        """Atomically enqueue an upload/delete job.

        Returns ``(job_id, created_or_updated, obsolete_snapshot_paths)``.
        """
        norm = normalize_relpath(relpath)
        validated_props = validate_app_properties(app_props)
        app_props_json = json.dumps(validated_props, separators=(",", ":"), sort_keys=True) if validated_props else None
        norm_md5 = local_md5.lower()
        now = float(self._clock())
        obsolete_snapshots: list[str] = []

        with self._lock:
            active = self.get_active_jobs_for_relpath(norm)
            if op == "upload_new":
                for row in active:
                    if (
                        row["op"] == "upload_new"
                        and row["local_md5"] == norm_md5
                        and int(row["local_size"]) == int(local_size)
                        and int(row["local_mtime_ns"]) == int(local_mtime_ns)
                    ):
                        if snapshot_path and snapshot_path != row.get("snapshot_path"):
                            obsolete_snapshots.append(snapshot_path)
                        return str(row["job_id"]), False, obsolete_snapshots
            elif op == "upsert":
                # If an in-flight (id_allocated/uploading/verifying) job already matches exact content, dedup.
                for row in active:
                    if (
                        row["op"] == "upsert"
                        and row["local_md5"] == norm_md5
                        and int(row["local_size"]) == int(local_size)
                    ):
                        if snapshot_path and snapshot_path != row.get("snapshot_path"):
                            obsolete_snapshots.append(snapshot_path)
                        return str(row["job_id"]), False, obsolete_snapshots
                # Supersede any unstarted pending upsert job with the newer content.
                pending_upserts = [r for r in active if r["op"] == "upsert" and r["state"] == "pending"]
                if pending_upserts:
                    target = pending_upserts[-1]
                    old_snap = target.get("snapshot_path")
                    if old_snap and old_snap != snapshot_path:
                        obsolete_snapshots.append(str(old_snap))
                    self._conn.execute(
                        """
                        UPDATE upload_jobs
                        SET local_mtime_ns = ?, local_size = ?, local_md5 = ?,
                            expected_file_id = ?, expected_md5 = ?,
                            app_props_json = ?, snapshot_path = ?, prompt_id = ?,
                            attempts = 0, next_retry_at = 0, last_error = NULL, updated_at = ?
                        WHERE job_id = ?
                        """,
                        (
                            int(local_mtime_ns),
                            int(local_size),
                            norm_md5,
                            expected_file_id,
                            expected_md5.lower() if expected_md5 else None,
                            app_props_json,
                            snapshot_path,
                            prompt_id,
                            now,
                            target["job_id"],
                        ),
                    )
                    self._conn.commit()
                    return str(target["job_id"]), True, obsolete_snapshots
                # If an upsert is already in-flight for a different version, wait for it to finish before queuing next.
                if any(r["op"] == "upsert" and r["state"] != "pending" for r in active):
                    if snapshot_path:
                        obsolete_snapshots.append(snapshot_path)
                    return str(active[0]["job_id"]), False, obsolete_snapshots
            elif op == "delete_explicit":
                # Cancel any pending uploads for this relpath before deleting.
                for row in active:
                    if row["state"] == "pending" and row["op"] != "delete_explicit":
                        if row.get("snapshot_path"):
                            obsolete_snapshots.append(str(row["snapshot_path"]))
                        self._conn.execute("DELETE FROM upload_jobs WHERE job_id = ?", (row["job_id"],))

            job_id = uuid.uuid4().hex
            self._conn.execute(
                """
                INSERT INTO upload_jobs (
                    job_id, relpath, category, op, local_mtime_ns, local_size, local_md5,
                    expected_file_id, expected_md5, pregen_file_id, upload_session_uri,
                    confirmed_offset, app_props_json, snapshot_path, prompt_id,
                    state, attempts, next_retry_at, last_error, drive_file_id,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, 0, ?, ?, ?, 'pending', 0, 0, NULL, NULL, ?, ?)
                """,
                (
                    job_id,
                    norm,
                    category,
                    op,
                    int(local_mtime_ns),
                    int(local_size),
                    norm_md5,
                    expected_file_id,
                    expected_md5.lower() if expected_md5 else None,
                    app_props_json,
                    snapshot_path,
                    prompt_id,
                    now,
                    now,
                ),
            )
            self._conn.commit()
            return job_id, True, obsolete_snapshots

    def allocate_pregen_id_for_job(
        self,
        job_id: str,
        fetch_ids_fn: Callable[[int], list[str]],
        *,
        batch_size: int = PREGEN_ID_BATCH_SIZE,
    ) -> str:
        """Persist a pre-generated Drive file ID on ``job_id`` BEFORE any upload starts."""
        with self._lock:
            row = self._conn.execute(
                "SELECT pregen_file_id, state FROM upload_jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown upload job: {job_id}")
            if row["pregen_file_id"]:
                if row["state"] == "pending":
                    self._conn.execute(
                        "UPDATE upload_jobs SET state = 'id_allocated', updated_at = ? WHERE job_id = ?",
                        (float(self._clock()), job_id),
                    )
                    self._conn.commit()
                return str(row["pregen_file_id"])

            pool_row = self._conn.execute(
                "SELECT file_id FROM pregen_id_pool ORDER BY rowid ASC LIMIT 1"
            ).fetchone()

        if pool_row is None:
            new_ids = fetch_ids_fn(batch_size)
            if not new_ids:
                raise DriveClientError("Drive generateIds returned no file IDs")
            now = float(self._clock())
            with self._lock:
                self._conn.executemany(
                    "INSERT OR IGNORE INTO pregen_id_pool (file_id, created_at) VALUES (?, ?)",
                    [(validate_file_id(fid, label="pregen_file_id"), now) for fid in new_ids],
                )
                self._conn.commit()

        with self._lock:
            row = self._conn.execute(
                "SELECT pregen_file_id FROM upload_jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown upload job: {job_id}")
            if row["pregen_file_id"]:
                return str(row["pregen_file_id"])
            pool_row = self._conn.execute(
                "SELECT file_id FROM pregen_id_pool ORDER BY rowid ASC LIMIT 1"
            ).fetchone()
            if pool_row is None:
                raise DriveClientError("Pregen ID pool unexpectedly empty after refill")
            allocated = str(pool_row["file_id"])
            now = float(self._clock())
            self._conn.execute("DELETE FROM pregen_id_pool WHERE file_id = ?", (allocated,))
            self._conn.execute(
                """
                UPDATE upload_jobs
                SET pregen_file_id = ?, state = 'id_allocated', updated_at = ?
                WHERE job_id = ?
                """,
                (allocated, now, job_id),
            )
            self._conn.commit()
            return allocated

    def mark_job_uploading(self, job_id: str, session_uri: str, confirmed_offset: int = 0) -> None:
        now = float(self._clock())
        with self._lock:
            self._conn.execute(
                """
                UPDATE upload_jobs
                SET upload_session_uri = ?, confirmed_offset = ?, state = 'uploading', updated_at = ?
                WHERE job_id = ?
                """,
                (session_uri, max(0, int(confirmed_offset)), now, job_id),
            )
            self._conn.commit()

    def update_job_offset(self, job_id: str, confirmed_offset: int) -> None:
        now = float(self._clock())
        with self._lock:
            self._conn.execute(
                "UPDATE upload_jobs SET confirmed_offset = ?, updated_at = ? WHERE job_id = ?",
                (max(0, int(confirmed_offset)), now, job_id),
            )
            self._conn.commit()

    def reset_job_session(self, job_id: str, *, new_state: str = "id_allocated") -> None:
        now = float(self._clock())
        with self._lock:
            self._conn.execute(
                """
                UPDATE upload_jobs
                SET upload_session_uri = NULL, confirmed_offset = 0, state = ?, updated_at = ?
                WHERE job_id = ?
                """,
                (new_state, now, job_id),
            )
            self._conn.commit()

    def mark_job_verifying(self, job_id: str) -> None:
        now = float(self._clock())
        with self._lock:
            self._conn.execute(
                "UPDATE upload_jobs SET state = 'verifying', updated_at = ? WHERE job_id = ?",
                (now, job_id),
            )
            self._conn.commit()

    def mark_job_completed(
        self,
        job_id: str,
        *,
        drive_file_id: str | None,
        md5: str,
        size: int,
        remote_modified_time: str | None,
        local_mtime_ns: int,
        lease_id: str,
        update_baseline: bool = True,
        baseline_relpath: str | None = None,
        record_completion: bool = True,
    ) -> None:
        now = float(self._clock())
        with self._lock:
            job = self._conn.execute("SELECT * FROM upload_jobs WHERE job_id = ?", (job_id,)).fetchone()
            if job is None:
                return
            relpath = str(job["relpath"])
            category = str(job["category"])
            prompt_id = job["prompt_id"]
            self._conn.execute(
                """
                UPDATE upload_jobs
                SET state = 'completed', drive_file_id = ?, upload_session_uri = NULL,
                    last_error = NULL, next_retry_at = 0, updated_at = ?
                WHERE job_id = ?
                """,
                (drive_file_id, now, job_id),
            )
            # Clear any older failed attempts for the same relpath now that a newer upload succeeded.
            self._conn.execute(
                """
                UPDATE upload_jobs
                SET state = 'superseded', last_error = NULL, updated_at = ?
                WHERE relpath = ? AND state = 'failed' AND job_id != ?
                """,
                (now, relpath, job_id),
            )
            if update_baseline and drive_file_id:
                target_rel = normalize_relpath(baseline_relpath or relpath)
                self._conn.execute(
                    """
                    INSERT INTO file_baselines
                        (relpath, category, drive_file_id, md5, size, remote_modified_time, local_mtime_ns, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(relpath) DO UPDATE SET
                        category = excluded.category,
                        drive_file_id = excluded.drive_file_id,
                        md5 = excluded.md5,
                        size = excluded.size,
                        remote_modified_time = excluded.remote_modified_time,
                        local_mtime_ns = excluded.local_mtime_ns,
                        updated_at = excluded.updated_at
                    """,
                    (
                        target_rel,
                        category,
                        drive_file_id,
                        md5.lower(),
                        int(size),
                        remote_modified_time,
                        int(local_mtime_ns),
                        now,
                    ),
                )
            if record_completion and drive_file_id:
                comp_rel = normalize_relpath(baseline_relpath or relpath)
                self._conn.execute(
                    """
                    INSERT OR IGNORE INTO completed_uploads
                        (job_id, lease_id, relpath, relpath_hash, category, drive_file_id, md5, size, prompt_id, uploaded_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        job_id,
                        str(lease_id or ""),
                        comp_rel,
                        relpath_short_hash(comp_rel),
                        category,
                        drive_file_id,
                        md5.lower(),
                        int(size),
                        prompt_id,
                        now,
                    ),
                )
            self._conn.commit()

    def mark_job_retry_or_failed(
        self,
        job_id: str,
        *,
        error_msg: str,
        next_retry_at: float,
        permanent: bool = False,
        reset_session: bool = False,
    ) -> dict[str, Any] | None:
        now = float(self._clock())
        safe_error = redact_sensitive_text(error_msg)[:500]
        with self._lock:
            row = self._conn.execute("SELECT * FROM upload_jobs WHERE job_id = ?", (job_id,)).fetchone()
            if row is None:
                return None
            attempts = int(row["attempts"]) + 1
            if permanent:
                new_state = "failed"
                retry_at = 0.0
            else:
                new_state = row["state"]
                if reset_session:
                    new_state = "id_allocated" if row["pregen_file_id"] else "pending"
                retry_at = float(next_retry_at)
            if reset_session:
                self._conn.execute(
                    """
                    UPDATE upload_jobs
                    SET state = ?, attempts = ?, next_retry_at = ?, last_error = ?,
                        upload_session_uri = NULL, confirmed_offset = 0, updated_at = ?
                    WHERE job_id = ?
                    """,
                    (new_state, attempts, retry_at, safe_error, now, job_id),
                )
            else:
                self._conn.execute(
                    """
                    UPDATE upload_jobs
                    SET state = ?, attempts = ?, next_retry_at = ?, last_error = ?, updated_at = ?
                    WHERE job_id = ?
                    """,
                    (new_state, attempts, retry_at, safe_error, now, job_id),
                )
            self._conn.commit()
            updated = self._conn.execute("SELECT * FROM upload_jobs WHERE job_id = ?", (job_id,)).fetchone()
            return dict(updated) if updated is not None else None

    def list_incomplete_jobs(self) -> list[dict[str, Any]]:
        placeholders = ",".join("?" for _ in INCOMPLETE_RECOVERY_STATES)
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM upload_jobs WHERE state IN ({placeholders}) ORDER BY created_at ASC",
                INCOMPLETE_RECOVERY_STATES,
            ).fetchall()
            return [dict(r) for r in rows]

    def list_due_jobs(
        self,
        now: float,
        *,
        ignore_backoff: bool = False,
        include_failed_for_retry: bool = False,
        target_relpath: str | None = None,
    ) -> list[dict[str, Any]]:
        states = list(ACTIVE_JOB_STATES)
        if include_failed_for_retry:
            states.append("failed")
        placeholders = ",".join("?" for _ in states)
        params: list[Any] = list(states)
        clauses = [f"state IN ({placeholders})"]
        if not ignore_backoff:
            clauses.append("(next_retry_at <= ?)")
            params.append(float(now))
        if target_relpath is not None:
            clauses.append("relpath = ?")
            params.append(normalize_relpath(target_relpath))
        sql = f"SELECT * FROM upload_jobs WHERE {' AND '.join(clauses)} ORDER BY created_at ASC"
        with self._lock:
            rows = [dict(r) for r in self._conn.execute(sql, params).fetchall()]
        rows.sort(key=lambda r: (CATEGORY_PRIORITY.get(str(r["category"]), 99), float(r["created_at"])))
        return rows

    def list_referenced_snapshots(self) -> set[str]:
        placeholders = ",".join("?" for _ in (*ACTIVE_JOB_STATES, "failed"))
        with self._lock:
            rows = self._conn.execute(
                f"SELECT snapshot_path FROM upload_jobs WHERE snapshot_path IS NOT NULL AND state IN ({placeholders})",
                (*ACTIVE_JOB_STATES, "failed"),
            ).fetchall()
            return {str(r["snapshot_path"]) for r in rows if r["snapshot_path"]}

    def get_counts(self, *, relpath: str | None = None) -> dict[str, int]:
        with self._lock:
            if relpath is not None:
                norm = normalize_relpath(relpath)
                rows = self._conn.execute(
                    "SELECT state, COUNT(*) AS cnt FROM upload_jobs WHERE relpath = ? GROUP BY state",
                    (norm,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT state, COUNT(*) AS cnt FROM upload_jobs GROUP BY state"
                ).fetchall()
        by_state = {str(r["state"]): int(r["cnt"]) for r in rows}
        return {
            "uploads_queued": by_state.get("pending", 0) + by_state.get("id_allocated", 0),
            "uploads_in_progress": by_state.get("uploading", 0) + by_state.get("verifying", 0),
            "errored_files": by_state.get("failed", 0),
            "completed_count": by_state.get("completed", 0),
        }

    def get_last_error(self) -> str | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT last_error FROM upload_jobs WHERE last_error IS NOT NULL AND state NOT IN ('completed', 'superseded') "
                "ORDER BY updated_at DESC LIMIT 1"
            ).fetchone()
            return str(row["last_error"]) if row is not None and row["last_error"] else None

    def set_meta(self, key: str, value: Any) -> None:
        now = float(self._clock())
        raw = json.dumps(value, ensure_ascii=False, sort_keys=True)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO sync_meta (key, value_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value_json = excluded.value_json,
                    updated_at = excluded.updated_at
                """,
                (str(key), raw, now),
            )
            self._conn.commit()

    def get_meta(self, key: str) -> Any:
        with self._lock:
            row = self._conn.execute(
                "SELECT value_json FROM sync_meta WHERE key = ?",
                (str(key),),
            ).fetchone()
            if row is None or not row["value_json"]:
                return None
            try:
                return json.loads(str(row["value_json"]))
            except ValueError:
                return None

    def get_completions(self, *, since_seq: int = 0, limit: int = 100) -> list[dict[str, Any]]:
        lim = max(1, min(int(limit), 1000))
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT seq, job_id, lease_id, relpath, relpath_hash, category,
                       drive_file_id, md5, size, prompt_id, uploaded_at
                FROM completed_uploads
                WHERE seq > ?
                ORDER BY seq ASC
                LIMIT ?
                """,
                (int(since_seq), lim),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_recent_uploads(self, *, limit: int = 20) -> list[dict[str, Any]]:
        lim = max(1, min(int(limit), RECENT_UPLOADS_LIMIT))
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT seq, lease_id, relpath, relpath_hash, category,
                       drive_file_id, md5, size, prompt_id, uploaded_at
                FROM completed_uploads
                ORDER BY seq DESC
                LIMIT ?
                """,
                (lim,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_last_sync_at(self) -> float | None:
        with self._lock:
            row = self._conn.execute("SELECT MAX(uploaded_at) AS ts FROM completed_uploads").fetchone()
            if row is not None and row["ts"] is not None:
                return float(row["ts"])
            return None

    # ------------------------------------------------------------------
    # input_backfill_queue
    # ------------------------------------------------------------------

    def replace_backfill_queue(self, items: list[dict[str, Any]]) -> None:
        now = float(self._clock())
        with self._lock:
            self._conn.execute("DELETE FROM input_backfill_queue")
            for idx, item in enumerate(items):
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO input_backfill_queue
                        (relpath, drive_file_id, md5, size, remote_modified_time, state, sort_order, updated_at)
                    VALUES (?, ?, ?, ?, ?, 'pending', ?, ?)
                    """,
                    (
                        normalize_relpath(str(item["relpath"])),
                        str(item["id"]),
                        str(item.get("md5Checksum") or "").lower() or None,
                        int(item.get("size") or 0),
                        item.get("modifiedTime"),
                        idx,
                        now,
                    ),
                )
            self._conn.commit()

    def next_backfill_item(self) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM input_backfill_queue WHERE state = 'pending' ORDER BY sort_order ASC LIMIT 1"
            ).fetchone()
            return dict(row) if row is not None else None

    def mark_backfill_state(self, relpath: str, state: str) -> None:
        now = float(self._clock())
        with self._lock:
            self._conn.execute(
                "UPDATE input_backfill_queue SET state = ?, updated_at = ? WHERE relpath = ?",
                (state, now, normalize_relpath(relpath)),
            )
            self._conn.commit()

    def count_pending_backfill(self) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS cnt FROM input_backfill_queue WHERE state = 'pending'"
            ).fetchone()
            return int(row["cnt"]) if row is not None else 0


# ---------------------------------------------------------------------------
# Sync Daemon Engine
# ---------------------------------------------------------------------------


class _SyncHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], daemon: NativeDriveSyncDaemon) -> None:
        self.sync_daemon = daemon
        super().__init__(server_address, _SyncRequestHandler)


class _SyncRequestHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Suppress default stderr request logs to avoid leaking sensitive query/header details.
        pass

    def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)
        self.close_connection = True

    def _check_auth(self) -> bool:
        daemon: NativeDriveSyncDaemon = self.server.sync_daemon  # type: ignore[attr-defined]
        auth = self.headers.get("Authorization") or ""
        if not auth.startswith("Bearer "):
            self._send_json(401, {"error": "unauthorized"})
            return False
        presented = auth[7:].strip()
        if not presented or not hmac.compare_digest(presented, daemon.sync_token):
            self._send_json(401, {"error": "unauthorized"})
            return False
        return True

    def _read_json_body(self) -> dict[str, Any]:
        raw_len = self.headers.get("Content-Length")
        if not raw_len:
            return {}
        try:
            length = int(raw_len)
        except ValueError:
            raise ValueError("Invalid Content-Length") from None
        if length <= 0:
            return {}
        if length > 1024 * 1024:
            raise ValueError("Request body too large")
        data = self.rfile.read(length)
        if not data:
            return {}
        parsed = json.loads(data.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("JSON body must be an object")
        return parsed

    def do_GET(self) -> None:
        if not self._check_auth():
            return
        daemon: NativeDriveSyncDaemon = self.server.sync_daemon  # type: ignore[attr-defined]
        parsed = urllib.parse.urlsplit(self.path)
        if parsed.path == "/status":
            self._send_json(200, daemon.get_status())
            return
        if parsed.path == "/completions":
            qs = urllib.parse.parse_qs(parsed.query)
            try:
                since_seq = int((qs.get("since_seq") or ["0"])[0])
                limit = int((qs.get("limit") or ["100"])[0])
            except ValueError:
                self._send_json(400, {"error": "invalid_query_parameters"})
                return
            items = daemon.store.get_completions(since_seq=since_seq, limit=limit)
            self._send_json(200, {"completions": items, "lease_id": daemon.lease_id})
            return
        self._send_json(404, {"error": "not_found"})

    def do_POST(self) -> None:
        if not self._check_auth():
            return
        daemon: NativeDriveSyncDaemon = self.server.sync_daemon  # type: ignore[attr-defined]
        parsed = urllib.parse.urlsplit(self.path)
        try:
            body = self._read_json_body()
        except ValueError as exc:
            self._send_json(400, {"error": str(exc)})
            return

        if parsed.path == "/flush":
            relpath = body.get("relpath")
            if relpath is not None and not isinstance(relpath, str):
                self._send_json(400, {"error": "relpath must be a string"})
                return
            try:
                timeout = float(body.get("timeout", 30.0))
            except (TypeError, ValueError):
                self._send_json(400, {"error": "invalid timeout"})
                return
            try:
                result = daemon.flush(relpath=relpath, timeout=max(0.1, min(timeout, 300.0)))
            except (DriveValidationError, DriveSecurityError) as exc:
                self._send_json(400, {"error": str(exc)})
                return
            code = 200 if result.get("flushed") else 503
            self._send_json(code, result)
            return

        if parsed.path == "/drain":
            try:
                timeout = float(body.get("timeout", 120.0))
                wait_open_writes_sec = float(body.get("wait_open_writes_sec", 30.0))
            except (TypeError, ValueError):
                self._send_json(400, {"error": "invalid timeout"})
                return
            result = daemon.drain(
                timeout=max(0.5, min(timeout, 600.0)),
                wait_open_writes_sec=max(0.0, min(wait_open_writes_sec, 120.0)),
            )
            code = 200 if result.get("drained") else 503
            self._send_json(code, result)
            return

        if parsed.path == "/delete":
            category = body.get("category")
            relpath = body.get("relpath")
            subpath = body.get("path")
            if not isinstance(category, str) or not category.strip():
                self._send_json(400, {"error": "category is required"})
                return
            if relpath is None and isinstance(subpath, str):
                relpath = f"{category.strip()}/{subpath}"
            if not isinstance(relpath, str) or not relpath.strip():
                self._send_json(400, {"error": "relpath is required"})
                return
            try:
                result = daemon.explicit_delete(category=category.strip(), relpath=relpath)
            except DriveBoundaryError as exc:
                self._send_json(403, {"error": str(exc)})
                return
            except (DriveSecurityError, DriveValidationError) as exc:
                self._send_json(400, {"error": str(exc)})
                return
            except DriveClientError as exc:
                self._send_json(503, {"error": redact_sensitive_text(str(exc), (daemon.sync_token,))})
                return
            self._send_json(200, result)
            return

        self._send_json(404, {"error": "not_found"})


class NativeDriveSyncDaemon:
    """Crash-safe local SSD <-> Google Drive API v3 incremental sync daemon."""

    def __init__(
        self,
        root: Path | str,
        client: NativeDriveClient,
        *,
        host: str = DEFAULT_SYNC_HOST,
        port: int = DEFAULT_SYNC_PORT,
        sync_token: str | None = None,
        lease_id: str | None = None,
        local_min_free_gb: int = DEFAULT_MIN_FREE_GB,
        input_hydrate_boot_mb: int | None = None,
        input_hydrate_boot_timeout_sec: float | None = None,
        input_hydrate_max_mb: int | None = None,
        scan_interval_sec: float = DEFAULT_SCAN_INTERVAL_SEC,
        file_settle_sec: float = DEFAULT_FILE_SETTLE_SEC,
        media_settle_sec: float = DEFAULT_MEDIA_SETTLE_SEC,
        category_debounce_sec: dict[str, float] | None = None,
        max_job_attempts: int = DEFAULT_MAX_JOB_ATTEMPTS,
        upload_chunk_bytes: int = DEFAULT_UPLOAD_CHUNK_BYTES,
        sqlite_snapshot_max_mb: int = SQLITE_SNAPSHOT_MAX_MB,
        proc_root: Path = Path("/proc"),
        clock: Callable[[], float] = time.time,
        monotonic: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
        disk_usage_fn: Callable[[Path], Any] = shutil.disk_usage,
        encryption_policy: dict[str, Any] | None = None,
        key_store: SyncEncryptionKeyStore | None = None,
    ) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.client = client
        self.subdir = validate_subdir_name(client.native_drive_subdir)
        self.lease_id = str(lease_id if lease_id is not None else client.lease_id or "").strip()

        self.workspace_root = self.root / "workspace"
        self.workspace_subdir = self.workspace_root / self.subdir
        self.snapshots_dir = self.root / ".sync-snapshots"
        self.snapshots_dir.mkdir(mode=0o700, parents=True, exist_ok=True)

        self.host = host
        if host not in {"127.0.0.1", "localhost"}:
            raise DriveSecurityError(f"Sync control server must bind to loopback only, got {host!r}")
        self.port = int(port)
        self.sync_token = sync_token if sync_token is not None else ensure_sync_token(self.root)

        self.input_hydrate_boot_bytes = (
            _env_int("NATIVE_INPUT_HYDRATE_BOOT_MB", DEFAULT_INPUT_HYDRATE_BOOT_MB, minimum=1)
            if input_hydrate_boot_mb is None
            else max(0, int(input_hydrate_boot_mb))
        ) * 1024 * 1024
        self.input_hydrate_boot_timeout_sec = (
            _env_float(
                "NATIVE_INPUT_HYDRATE_BOOT_TIMEOUT_SEC",
                DEFAULT_INPUT_HYDRATE_BOOT_TIMEOUT_SEC,
                minimum=1.0,
            )
            if input_hydrate_boot_timeout_sec is None
            else max(0.1, float(input_hydrate_boot_timeout_sec))
        )
        self.input_hydrate_max_bytes = (
            _env_int("NATIVE_INPUT_HYDRATE_MAX_MB", DEFAULT_INPUT_HYDRATE_MAX_MB, minimum=1)
            if input_hydrate_max_mb is None
            else max(0, int(input_hydrate_max_mb))
        ) * 1024 * 1024
        effective_min_free_gb = max(int(local_min_free_gb), HARD_MIN_FREE_GB)
        self.min_free_bytes = effective_min_free_gb * 1024 * 1024 * 1024

        self.scan_interval_sec = max(0.05, float(scan_interval_sec))
        self.file_settle_sec = max(0.0, float(file_settle_sec))
        self.media_settle_sec = max(self.file_settle_sec, float(media_settle_sec))
        self.category_debounce_sec = dict(DEFAULT_CATEGORY_DEBOUNCE_SEC)
        if category_debounce_sec:
            self.category_debounce_sec.update({k: max(0.0, float(v)) for k, v in category_debounce_sec.items()})
        self.max_job_attempts = max(1, int(max_job_attempts))
        self.upload_chunk_bytes = int(upload_chunk_bytes)
        self.sqlite_snapshot_max_mb = max(1, int(sqlite_snapshot_max_mb))
        self.encryption_policy: dict[str, Any] | None = dict(encryption_policy) if isinstance(encryption_policy, dict) else None
        self.key_store: SyncEncryptionKeyStore | None = key_store
        if isinstance(self.encryption_policy, dict) and self.encryption_policy.get("requires_key_delivery") is True:
            if self.key_store is None or not self.key_store.key_ids:
                raise DriveSecurityError(
                    "Drive encryption policy requires confidential keys via --drive-keys-fd; refusing plaintext fallback"
                )

        self._proc_root = Path(proc_root)
        self._clock = clock
        self._monotonic = monotonic
        self._sleeper = sleeper
        self._disk_usage_fn = disk_usage_fn

        self.store = SyncQueueStore(self.root / "sync-queue.db", clock=clock)

        self._state_lock = threading.RLock()
        self._scan_lock = threading.Lock()
        self._work_lock = threading.Lock()
        self._wake_event = threading.Event()
        self._stop_event = threading.Event()

        # Anti-partial-write tracking: relpath -> (size, mtime_ns, first_seen_mono, samples)
        self._observed: dict[str, tuple[int, int, float, int]] = {}
        # SQLite WAL tracking: relpath -> (stamp, first_seen_mono)
        self._sqlite_observed: dict[str, tuple[tuple[int, int, int, int], float]] = {}
        self._sqlite_synced_stamps: dict[str, tuple[int, int, int, int]] = {}
        # Prevent infinite conflict copy loops: relpath -> (local_mtime_ns, local_md5)
        self._conflict_resolved: dict[str, tuple[int, str]] = {}
        # Optional prompt_id association by relpath
        self._prompt_ids: dict[str, str] = {}

        self._draining = False
        self._drained = False
        self._last_scan_at: float | None = None
        self._last_open_writes: int = 0
        self._conflict_copies: int = 0
        self._active_upload_jobs: set[str] = set()

        self._input_hydrate: dict[str, Any] = {
            "boot_completed": False,
            "total_remote": 0,
            "hydrated_count": 0,
            "hydrated_bytes": 0,
            "pending_backfill": 0,
            "paused_reason": None,
            "max_bytes": self.input_hydrate_max_bytes,
            "min_free_bytes": self.min_free_bytes,
        }
        saved_hydrate = self.store.get_meta("input_hydrate")
        if isinstance(saved_hydrate, dict):
            self._input_hydrate.update(saved_hydrate)
            self._input_hydrate["max_bytes"] = self.input_hydrate_max_bytes
            self._input_hydrate["min_free_bytes"] = self.min_free_bytes
            self._input_hydrate["pending_backfill"] = self.store.count_pending_backfill()

        self._http_server: _SyncHTTPServer | None = None
        self._http_thread: threading.Thread | None = None
        self._worker_thread: threading.Thread | None = None
        self._closed = False
        self.bound_addr: str = f"{self.host}:{self.port}"

    def ensure_local_workspace(self) -> Path:
        for cat in SYNC_CATEGORIES:
            (self.workspace_subdir / cat).mkdir(parents=True, exist_ok=True)
        return self.workspace_subdir

    def register_prompt_id(self, relpath: str, prompt_id: str) -> None:
        norm = normalize_relpath(relpath)
        with self._state_lock:
            self._prompt_ids[norm] = str(prompt_id).strip()

    # ------------------------------------------------------------------
    # Disk Budget Helpers (`input/` dual circuit breaker)
    # ------------------------------------------------------------------

    def _current_input_dir_bytes(self) -> int:
        input_dir = self.workspace_subdir / "input"
        if not input_dir.is_dir():
            return 0
        total = 0
        for dirpath, dirnames, filenames in os.walk(input_dir, followlinks=False):
            base = Path(dirpath)
            dirnames[:] = [d for d in dirnames if not (base / d).is_symlink()]
            for fname in filenames:
                fp = base / fname
                if fp.is_symlink() or is_ignored_filename(fname):
                    continue
                try:
                    total += fp.stat().st_size
                except OSError:
                    continue
        return total

    def _can_hydrate_input_file(self, file_size: int, *, current_input_bytes: int) -> tuple[bool, str | None]:
        size = max(0, int(file_size))
        if current_input_bytes + size > self.input_hydrate_max_bytes:
            return False, "disk_budget"
        try:
            du = self._disk_usage_fn(self.workspace_subdir)
            free_bytes = int(du.free)
        except OSError:
            return False, "disk_budget"
        if free_bytes < self.min_free_bytes or (free_bytes - size) < self.min_free_bytes:
            return False, "disk_budget"
        return True, None

    # ------------------------------------------------------------------
    # Boot Hydration (`user/`, `warmup/` blocking; `input/` bounded; `output/` empty)
    # ------------------------------------------------------------------

    def _dedup_remote_items(self, raw_items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Deduplicate remote files by relpath (keeping newest modifiedTime) and drop ignored files."""
        by_rel: dict[str, dict[str, Any]] = {}
        for item in raw_items:
            raw_rel = str(item.get("relpath") or "")
            if not raw_rel:
                continue
            try:
                rel = normalize_relpath(raw_rel)
            except DriveClientError:
                continue
            if is_ignored_relpath(rel):
                continue
            prev = by_rel.get(rel)
            if prev is None:
                entry = dict(item)
                entry["relpath"] = rel
                by_rel[rel] = entry
            else:
                prev_key = (str(prev.get("modifiedTime") or ""), str(prev.get("id") or ""))
                cur_key = (str(item.get("modifiedTime") or ""), str(item.get("id") or ""))
                if cur_key > prev_key:
                    entry = dict(item)
                    entry["relpath"] = rel
                    by_rel[rel] = entry
        return list(by_rel.values())

    def _hydrate_single_file(self, category: str, item: dict[str, Any]) -> dict[str, Any]:
        rel = normalize_relpath(str(item["relpath"]))
        fid = validate_file_id(str(item["id"]))
        expected_md5 = str(item.get("md5Checksum") or "").lower() or None
        expected_size = int(item["size"]) if item.get("size") is not None else None
        target = _resolve_safe_local_path(self.workspace_subdir, rel)

        if target.is_file() and expected_md5:
            cur_md5, cur_size = compute_file_md5_and_size(target)
            if cur_md5 == expected_md5 and (expected_size is None or cur_size == expected_size):
                st = target.stat()
                self.store.upsert_baseline(
                    relpath=rel,
                    category=category,
                    drive_file_id=fid,
                    md5=cur_md5,
                    size=cur_size,
                    remote_modified_time=item.get("modifiedTime"),
                    local_mtime_ns=st.st_mtime_ns,
                )
                if is_sqlite_file(target):
                    stamp = _sqlite_change_stamp(target)
                    if stamp is not None:
                        with self._state_lock:
                            self._sqlite_synced_stamps[rel] = stamp
                return {"relpath": rel, "size": cur_size, "skipped": True}

        dl = self.client.download_file(
            fid,
            target,
            expected_md5=expected_md5,
            expected_size=expected_size,
        )
        st = target.stat()
        self.store.upsert_baseline(
            relpath=rel,
            category=category,
            drive_file_id=fid,
            md5=str(dl["md5"]),
            size=int(dl["size"]),
            remote_modified_time=item.get("modifiedTime"),
            local_mtime_ns=st.st_mtime_ns,
        )
        if is_sqlite_file(target):
            stamp = _sqlite_change_stamp(target)
            if stamp is not None:
                with self._state_lock:
                    self._sqlite_synced_stamps[rel] = stamp
        return {"relpath": rel, "size": int(dl["size"]), "skipped": False}

    def hydrate(self, *, concurrency: int = HYDRATE_CONCURRENCY) -> dict[str, Any]:
        """Run boot-time hydration before ComfyUI starts.

        1. ``user/`` & ``warmup/``: blocking full restore (excluding logs/WAL/temp).
        2. ``input/``: newest-first bounded restore within boot byte/time budget and dual disk cap;
           remaining files queued for low-priority background backfill.
        3. ``output/``: empty directory only (never downloads historical output bytes).
        """
        self.ensure_local_workspace()
        summary: dict[str, Any] = {
            "user_count": 0,
            "warmup_count": 0,
            "input_hydrated_count": 0,
            "input_hydrated_bytes": 0,
            "input_pending_backfill": 0,
            "input_paused_reason": None,
        }

        # 1. Blocking restore of user/ and warmup/
        blocking_tasks: list[tuple[str, dict[str, Any]]] = []
        for cat in ("user", "warmup"):
            remote_items = self._dedup_remote_items(self.client.list_folder(cat, recursive=True))
            for item in remote_items:
                blocking_tasks.append((cat, item))

        if blocking_tasks:
            workers = max(1, min(int(concurrency), len(blocking_tasks)))
            if workers == 1:
                for cat, item in blocking_tasks:
                    self._hydrate_single_file(cat, item)
                    summary[f"{cat}_count"] += 1
            else:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    fut_map = {
                        pool.submit(self._hydrate_single_file, cat, item): cat
                        for cat, item in blocking_tasks
                    }
                    for fut in as_completed(fut_map):
                        cat = fut_map[fut]
                        fut.result()
                        summary[f"{cat}_count"] += 1

        # 2. Bounded newest-first hydrate of input/
        remote_inputs = self._dedup_remote_items(self.client.list_folder("input", recursive=True))
        remote_inputs.sort(
            key=lambda m: (str(m.get("modifiedTime") or ""), str(m.get("id") or "")),
            reverse=True,
        )

        boot_deadline = self._monotonic() + self.input_hydrate_boot_timeout_sec
        boot_bytes_downloaded = 0
        current_input_bytes = self._current_input_dir_bytes()
        hydrated_count = 0
        paused_reason: str | None = None
        remaining_for_backfill: list[dict[str, Any]] = []

        for idx, item in enumerate(remote_inputs):
            size = int(item.get("size") or 0)
            allowed, disk_reason = self._can_hydrate_input_file(size, current_input_bytes=current_input_bytes)
            if not allowed:
                paused_reason = disk_reason
                remaining_for_backfill.extend(remote_inputs[idx:])
                break
            if self._monotonic() >= boot_deadline:
                remaining_for_backfill.extend(remote_inputs[idx:])
                break
            if hydrated_count > 0 and (boot_bytes_downloaded + size) > self.input_hydrate_boot_bytes:
                remaining_for_backfill.extend(remote_inputs[idx:])
                break
            if size > self.input_hydrate_boot_bytes:
                # Single file exceeds boot budget -> defer to background backfill (still subject to max cap).
                remaining_for_backfill.append(item)
                continue

            res = self._hydrate_single_file("input", item)
            hydrated_count += 1
            if not res["skipped"]:
                boot_bytes_downloaded += int(res["size"])
                current_input_bytes += int(res["size"])

        self.store.replace_backfill_queue(remaining_for_backfill)
        pending_count = len(remaining_for_backfill)
        with self._state_lock:
            self._input_hydrate.update(
                {
                    "boot_completed": True,
                    "total_remote": len(remote_inputs),
                    "hydrated_count": hydrated_count,
                    "hydrated_bytes": current_input_bytes,
                    "pending_backfill": pending_count,
                    "paused_reason": paused_reason,
                    "max_bytes": self.input_hydrate_max_bytes,
                    "min_free_bytes": self.min_free_bytes,
                }
            )
            hydrate_snapshot = dict(self._input_hydrate)
        self.store.set_meta("input_hydrate", hydrate_snapshot)

        summary.update(
            {
                "input_hydrated_count": hydrated_count,
                "input_hydrated_bytes": current_input_bytes,
                "input_pending_backfill": pending_count,
                "input_paused_reason": paused_reason,
            }
        )
        self._publish_status_file()
        return summary

    def backfill_one_input(self) -> bool:
        """Download one pending remote ``input/`` file at low priority under dual disk budget."""
        with self._state_lock:
            if self._draining:
                return False
        counts = self.store.get_counts()
        if counts["uploads_queued"] > 0 or counts["uploads_in_progress"] > 0:
            return False

        item = self.store.next_backfill_item()
        if item is None:
            with self._state_lock:
                self._input_hydrate["pending_backfill"] = 0
                if self._input_hydrate.get("paused_reason") == "disk_budget":
                    self._input_hydrate["paused_reason"] = None
            return False

        rel = str(item["relpath"])
        size = int(item["size"] or 0)
        try:
            target = _resolve_safe_local_path(self.workspace_subdir, rel)
        except DriveSecurityError:
            self.store.mark_backfill_state(rel, "skipped_unsafe")
            return False

        if target.exists():
            # Never clobber a local file created during the active session.
            self.store.mark_backfill_state(rel, "skipped_local")
            with self._state_lock:
                self._input_hydrate["pending_backfill"] = self.store.count_pending_backfill()
            return True

        current_bytes = self._current_input_dir_bytes()
        allowed, reason = self._can_hydrate_input_file(size, current_input_bytes=current_bytes)
        if not allowed:
            with self._state_lock:
                self._input_hydrate["paused_reason"] = reason or "disk_budget"
                self._input_hydrate["hydrated_bytes"] = current_bytes
                self._input_hydrate["pending_backfill"] = self.store.count_pending_backfill()
            self._publish_status_file()
            return False

        dl_item = {
            "relpath": rel,
            "id": item["drive_file_id"],
            "md5Checksum": item["md5"],
            "size": size,
            "modifiedTime": item["remote_modified_time"],
        }
        try:
            res = self._hydrate_single_file("input", dl_item)
        except DriveNotFoundError:
            self.store.mark_backfill_state(rel, "missing_remote")
            return True
        except DriveClientError as exc:
            LOG.warning("Background input backfill failed for %s: %s", rel, redact_sensitive_text(str(exc)))
            return False

        self.store.mark_backfill_state(rel, "completed")
        with self._state_lock:
            self._input_hydrate["paused_reason"] = None
            self._input_hydrate["hydrated_count"] = int(self._input_hydrate.get("hydrated_count") or 0) + 1
            self._input_hydrate["hydrated_bytes"] = current_bytes + int(res["size"])
            self._input_hydrate["pending_backfill"] = self.store.count_pending_backfill()
            hydrate_snapshot = dict(self._input_hydrate)
        self.store.set_meta("input_hydrate", hydrate_snapshot)
        self._publish_status_file()
        return True

    # ------------------------------------------------------------------
    # Crash Recovery (Spec 4.3)
    # ------------------------------------------------------------------

    def _meta_matches_job(self, meta: dict[str, Any] | None, job: dict[str, Any]) -> bool:
        if not isinstance(meta, dict) or meta.get("trashed") is True or not meta.get("id"):
            return False
        if not meta.get("md5Checksum"):
            try:
                refreshed = self.client.get_file_metadata(str(meta["id"]))
                if isinstance(refreshed, dict):
                    meta = refreshed
            except DriveClientError:
                return False
        if meta.get("trashed") is True:
            return False
        remote_md5 = str(meta.get("md5Checksum") or "").lower()
        if not remote_md5 or remote_md5 != str(job["local_md5"]).lower():
            return False
        if meta.get("size") is not None:
            try:
                if int(meta["size"]) != int(job["local_size"]):
                    return False
            except (TypeError, ValueError):
                return False
        return True

    def _complete_recovered_meta(self, job: dict[str, Any], meta: dict[str, Any]) -> None:
        job_id = str(job["job_id"])
        relpath = str(job["relpath"])
        parent_rel, expected_name = posixpath.split(relpath)
        remote_name = str(meta.get("name") or "")
        baseline_rel = relpath
        if remote_name and remote_name != expected_name and ".conflict-" in remote_name:
            baseline_rel = f"{parent_rel}/{remote_name}" if parent_rel else remote_name
            with self._state_lock:
                self._conflict_resolved[relpath] = (int(job["local_mtime_ns"]), str(job["local_md5"]).lower())
        self.store.mark_job_completed(
            job_id,
            drive_file_id=str(meta["id"]),
            md5=str(job["local_md5"]),
            size=int(job["local_size"]),
            remote_modified_time=meta.get("modifiedTime"),
            local_mtime_ns=int(job["local_mtime_ns"]),
            lease_id=self.lease_id,
            baseline_relpath=baseline_rel,
        )
        self._cleanup_snapshot(job.get("snapshot_path"))

    def _cleanup_snapshot(self, snapshot_path: str | None) -> None:
        if not snapshot_path:
            return
        try:
            Path(snapshot_path).unlink(missing_ok=True)
        except OSError:
            pass

    def _cleanup_orphan_snapshots(self) -> None:
        if not self.snapshots_dir.is_dir():
            return
        referenced = self.store.list_referenced_snapshots()
        for entry in self.snapshots_dir.iterdir():
            if entry.is_file() and str(entry) not in referenced:
                try:
                    entry.unlink(missing_ok=True)
                except OSError:
                    pass

    def recover_incomplete_jobs(self) -> dict[str, int]:
        """Reconcile interrupted jobs (`id_allocated`, `uploading`, `verifying`) before uploading.

        Guarantees zero duplicate uploads after a crash between remote commit and local SQLite commit.
        """
        stats = {"checked": 0, "already_completed": 0, "resumed": 0, "reset_expired": 0}
        for job in self.store.list_incomplete_jobs():
            stats["checked"] += 1
            job_id = str(job["job_id"])
            op = str(job["op"])
            session_uri = job.get("upload_session_uri")
            pregen_id = job.get("pregen_file_id")
            expected_id = job.get("expected_file_id")
            local_size = int(job["local_size"])

            if op == "delete_explicit":
                if expected_id:
                    meta = self.client.get_file_metadata(str(expected_id))
                    if meta is None or meta.get("trashed") is True:
                        self.store.delete_baseline(str(job["relpath"]))
                        self.store.mark_job_completed(
                            job_id,
                            drive_file_id=str(expected_id),
                            md5=str(job["local_md5"]),
                            size=local_size,
                            remote_modified_time=None,
                            local_mtime_ns=int(job["local_mtime_ns"]),
                            lease_id=self.lease_id,
                            update_baseline=False,
                            record_completion=False,
                        )
                        stats["already_completed"] += 1
                continue

            # 1. If a resumable session URI was persisted, probe server progress via 308/Range.
            if session_uri:
                try:
                    probe = self.client.probe_resumable_session(str(session_uri), local_size)
                except DriveClientError:
                    # Leave intact for normal worker retry
                    continue
                if probe.status == "completed" and self._meta_matches_job(probe.file_meta, job):
                    assert probe.file_meta is not None
                    self._complete_recovered_meta(job, probe.file_meta)
                    stats["already_completed"] += 1
                    continue
                if probe.status == "incomplete":
                    self.store.update_job_offset(job_id, probe.confirmed_offset)
                    stats["resumed"] += 1
                    continue
                if probe.status == "expired":
                    self.store.reset_job_session(job_id, new_state="id_allocated" if pregen_id else "pending")
                    stats["reset_expired"] += 1
                    # Fall through to check if pregen_file_id or expected_file_id already landed.

            # 2. Check pregen_file_id directly on Drive (prevents duplicate files after post-upload crash).
            if pregen_id:
                try:
                    meta = self.client.get_file_metadata(str(pregen_id))
                except DriveClientError:
                    continue
                if self._meta_matches_job(meta, job):
                    assert meta is not None
                    self._complete_recovered_meta(job, meta)
                    stats["already_completed"] += 1
                    continue

            # 3. For upsert, also check if expected_file_id already received our exact MD5/size.
            if op == "upsert" and expected_id:
                try:
                    meta = self.client.get_file_metadata(str(expected_id))
                except DriveClientError:
                    continue
                if self._meta_matches_job(meta, job):
                    assert meta is not None
                    self._complete_recovered_meta(job, meta)
                    stats["already_completed"] += 1
                    continue

        self._cleanup_orphan_snapshots()
        self._publish_status_file()
        return stats

    # ------------------------------------------------------------------
    # Workspace Scanner (Anti-Partial-Write + SQLite Snapshot)
    # ------------------------------------------------------------------

    def scan_once(
        self,
        *,
        bypass_debounce: bool = False,
        target_relpath: str | None = None,
    ) -> int:
        """Scan local SSD workspace and enqueue stable, changed files into SQLite.

        Never enqueues remote deletes for missing local files.
        """
        with self._scan_lock:
            self.ensure_local_workspace()
            now_mono = float(self._monotonic())
            open_writes = scan_open_writes(self.workspace_subdir, proc_root=self._proc_root, include_sqlite=False)
            with self._state_lock:
                self._last_open_writes = len(open_writes)
                self._last_scan_at = float(self._clock())

            target_norm = normalize_relpath(target_relpath) if target_relpath is not None else None
            seen_regular: set[str] = set()
            seen_sqlite: set[str] = set()
            enqueued = 0

            for category in SYNC_CATEGORIES:
                cat_dir = self.workspace_subdir / category
                if not cat_dir.is_dir() or cat_dir.is_symlink():
                    continue
                if target_norm is not None and category_of_relpath(target_norm) != category:
                    continue

                for dirpath, dirnames, filenames in os.walk(cat_dir, followlinks=False):
                    base = Path(dirpath)
                    dirnames[:] = sorted(
                        d
                        for d in dirnames
                        if not (base / d).is_symlink() and d != "__pycache__" and not d.startswith(".sync-snap-")
                    )
                    for fname in sorted(filenames):
                        if is_ignored_filename(fname):
                            continue
                        fpath = base / fname
                        if fpath.is_symlink() or not fpath.is_file():
                            continue
                        try:
                            rel = normalize_relpath(fpath.relative_to(self.workspace_subdir).as_posix())
                        except (ValueError, DriveClientError):
                            continue
                        if is_ignored_relpath(rel):
                            continue
                        if target_norm is not None and rel != target_norm:
                            continue

                        if is_sqlite_file(fpath):
                            seen_sqlite.add(rel)
                            enqueued += self._scan_sqlite_candidate(
                                fpath,
                                rel,
                                category,
                                now_mono=now_mono,
                                bypass_debounce=bypass_debounce,
                            )
                        else:
                            seen_regular.add(rel)
                            enqueued += self._scan_regular_candidate(
                                fpath,
                                rel,
                                category,
                                open_writes=open_writes,
                                now_mono=now_mono,
                                bypass_debounce=bypass_debounce,
                            )

            # Prune observation cache for files that disappeared (never triggers cloud delete).
            if target_norm is None:
                with self._state_lock:
                    for stale in list(self._observed.keys()):
                        if stale not in seen_regular:
                            self._observed.pop(stale, None)
                    for stale in list(self._sqlite_observed.keys()):
                        if stale not in seen_sqlite:
                            self._sqlite_observed.pop(stale, None)

            if enqueued > 0:
                self._wake_event.set()
            return enqueued

    def _scan_regular_candidate(
        self,
        fpath: Path,
        rel: str,
        category: str,
        *,
        open_writes: set[str],
        now_mono: float,
        bypass_debounce: bool,
    ) -> int:
        try:
            st = fpath.stat()
        except OSError:
            return 0
        size = int(st.st_size)
        mtime_ns = int(st.st_mtime_ns)

        baseline = self.store.get_baseline(rel)
        if baseline is not None and int(baseline["local_mtime_ns"]) == mtime_ns and int(baseline["size"]) == size:
            with self._state_lock:
                self._observed.pop(rel, None)
            return 0

        if rel in open_writes:
            # File is still held open for writing; reset stability window.
            with self._state_lock:
                self._observed[rel] = (size, mtime_ns, now_mono, 0)
            return 0

        settle_sec = self.media_settle_sec if is_media_file(fpath, size) else self.file_settle_sec
        debounce_sec = 0.0 if bypass_debounce else self.category_debounce_sec.get(category, 0.0)
        required_wait = settle_sec + debounce_sec

        with self._state_lock:
            prev = self._observed.get(rel)
            if prev is None or prev[0] != size or prev[1] != mtime_ns:
                self._observed[rel] = (size, mtime_ns, now_mono, 1)
                if required_wait > 0.0:
                    return 0
            else:
                first_seen = prev[2]
                samples = prev[3] + 1
                self._observed[rel] = (size, mtime_ns, first_seen, samples)
                if samples < 2 or (now_mono - first_seen) < required_wait:
                    return 0

        # Final open-write check & hash with post-hash stat verification.
        if rel in scan_open_writes(self.workspace_subdir, proc_root=self._proc_root, include_sqlite=False):
            with self._state_lock:
                self._observed[rel] = (size, mtime_ns, now_mono, 0)
            return 0

        try:
            local_md5, hashed_size = compute_file_md5_and_size(fpath)
            st_after = fpath.stat()
        except OSError:
            return 0

        if st_after.st_size != size or st_after.st_mtime_ns != mtime_ns or hashed_size != size:
            with self._state_lock:
                self._observed[rel] = (int(st_after.st_size), int(st_after.st_mtime_ns), now_mono, 1)
            return 0

        with self._state_lock:
            resolved_conflict = self._conflict_resolved.get(rel)
            if resolved_conflict == (mtime_ns, local_md5):
                self._observed.pop(rel, None)
                return 0

        if baseline is not None and str(baseline["md5"]).lower() == local_md5 and int(baseline["size"]) == size:
            self.store.touch_baseline_mtime(rel, mtime_ns)
            with self._state_lock:
                self._observed.pop(rel, None)
            return 0

        op = "upload_new" if category == "output" else "upsert"
        expected_file_id = str(baseline["drive_file_id"]) if (op == "upsert" and baseline is not None) else None
        expected_md5 = str(baseline["md5"]) if (op == "upsert" and baseline is not None) else None
        prompt_id = None
        app_props = None
        if category == "output":
            with self._state_lock:
                prompt_id = self._prompt_ids.get(rel)
            app_props = build_output_app_properties(
                lease_id=self.lease_id,
                relpath=rel,
                prompt_id=prompt_id,
                uploaded_at=self._clock(),
            )

        _, changed, obsolete = self.store.enqueue_job(
            relpath=rel,
            category=category,
            op=op,
            local_mtime_ns=mtime_ns,
            local_size=size,
            local_md5=local_md5,
            expected_file_id=expected_file_id,
            expected_md5=expected_md5,
            app_props=app_props,
            prompt_id=prompt_id,
        )
        for snap in obsolete:
            self._cleanup_snapshot(snap)
        with self._state_lock:
            self._observed.pop(rel, None)
        return 1 if changed else 0

    def _scan_sqlite_candidate(
        self,
        fpath: Path,
        rel: str,
        category: str,
        *,
        now_mono: float,
        bypass_debounce: bool,
    ) -> int:
        stamp = _sqlite_change_stamp(fpath)
        if stamp is None:
            return 0

        baseline = self.store.get_baseline(rel)
        with self._state_lock:
            if self._sqlite_synced_stamps.get(rel) == stamp:
                self._sqlite_observed.pop(rel, None)
                return 0

        # If unmodified since boot hydrate (and no WAL bytes exist), skip snapshotting.
        if (
            baseline is not None
            and int(baseline["local_mtime_ns"]) == stamp[0]
            and int(baseline["size"]) == stamp[1]
            and stamp[3] == 0
        ):
            with self._state_lock:
                self._sqlite_synced_stamps[rel] = stamp
                self._sqlite_observed.pop(rel, None)
            return 0

        debounce_sec = 0.0 if bypass_debounce else self.category_debounce_sec.get(category, 2.0)
        with self._state_lock:
            prev = self._sqlite_observed.get(rel)
            if prev is None or prev[0] != stamp:
                self._sqlite_observed[rel] = (stamp, now_mono)
                if debounce_sec > 0.0:
                    return 0
            else:
                if (now_mono - prev[1]) < debounce_sec:
                    return 0

        # Never read raw live SQLite bytes directly: always create a consistent backup snapshot.
        snap_path = self.snapshots_dir / f"snap-{uuid.uuid4().hex}.sqlite"
        try:
            snap_md5, snap_size = create_sqlite_snapshot(
                fpath,
                snap_path,
                max_mb=self.sqlite_snapshot_max_mb,
            )
        except SqliteSnapshotError as exc:
            LOG.warning("Deferring SQLite upload for %s: %s", rel, exc)
            self._cleanup_snapshot(str(snap_path))
            return 0

        with self._state_lock:
            if self._conflict_resolved.get(rel) == (stamp[0], snap_md5):
                self._cleanup_snapshot(str(snap_path))
                self._sqlite_synced_stamps[rel] = stamp
                self._sqlite_observed.pop(rel, None)
                return 0

        if baseline is not None and str(baseline["md5"]).lower() == snap_md5 and int(baseline["size"]) == snap_size:
            self._cleanup_snapshot(str(snap_path))
            self.store.touch_baseline_mtime(rel, stamp[0])
            with self._state_lock:
                self._sqlite_synced_stamps[rel] = stamp
                self._sqlite_observed.pop(rel, None)
            return 0

        op = "upload_new" if category == "output" else "upsert"
        expected_file_id = str(baseline["drive_file_id"]) if (op == "upsert" and baseline is not None) else None
        expected_md5 = str(baseline["md5"]) if (op == "upsert" and baseline is not None) else None
        app_props = None
        if category == "output":
            app_props = build_output_app_properties(
                lease_id=self.lease_id,
                relpath=rel,
                uploaded_at=self._clock(),
            )

        _, changed, obsolete = self.store.enqueue_job(
            relpath=rel,
            category=category,
            op=op,
            local_mtime_ns=stamp[0],
            local_size=snap_size,
            local_md5=snap_md5,
            expected_file_id=expected_file_id,
            expected_md5=expected_md5,
            app_props=app_props,
            snapshot_path=str(snap_path),
        )
        for old in obsolete:
            self._cleanup_snapshot(old)
        with self._state_lock:
            self._sqlite_synced_stamps[rel] = stamp
            self._sqlite_observed.pop(rel, None)
        return 1 if changed else 0

    # ------------------------------------------------------------------
    # Upload / Delete Job Execution
    # ------------------------------------------------------------------

    def _retry_backoff_sec(self, attempts_after: int) -> float:
        return min(2.0 * (2 ** max(0, attempts_after - 1)), 60.0)

    def process_one_job(
        self,
        *,
        ignore_backoff: bool = False,
        include_failed_for_retry: bool = False,
        target_relpath: str | None = None,
    ) -> bool:
        """Execute one due job from ``upload_jobs``. Returns True if a job was processed."""
        with self._work_lock:
            now = float(self._clock())
            due = self.store.list_due_jobs(
                now,
                ignore_backoff=ignore_backoff,
                include_failed_for_retry=include_failed_for_retry,
                target_relpath=target_relpath,
            )
            if not due:
                return False
            job = due[0]
            job_id = str(job["job_id"])
            with self._state_lock:
                self._active_upload_jobs.add(job_id)
            try:
                self._execute_job(job)
            finally:
                with self._state_lock:
                    self._active_upload_jobs.discard(job_id)
                self._publish_status_file()
            return True

    def _execute_job(self, job: dict[str, Any]) -> None:
        job_id = str(job["job_id"])
        relpath = str(job["relpath"])
        op = str(job["op"])
        snapshot_path = job.get("snapshot_path")

        try:
            if op == "delete_explicit":
                self._execute_delete_job(job)
                return

            # Determine local source file (snapshot for SQLite, else workspace file).
            if snapshot_path:
                src_path = Path(str(snapshot_path))
                if not src_path.is_file():
                    raise FileNotFoundError(f"Staging snapshot missing for {relpath}")
            else:
                src_path = _resolve_safe_local_path(self.workspace_subdir, relpath)
                if not src_path.is_file():
                    # Before failing due to local disappearance, check if pregen_id already landed.
                    if job.get("pregen_file_id"):
                        meta = self.client.get_file_metadata(str(job["pregen_file_id"]))
                        if self._meta_matches_job(meta, job):
                            assert meta is not None
                            self.store.mark_job_completed(
                                job_id,
                                drive_file_id=str(meta["id"]),
                                md5=str(job["local_md5"]),
                                size=int(job["local_size"]),
                                remote_modified_time=meta.get("modifiedTime"),
                                local_mtime_ns=int(job["local_mtime_ns"]),
                                lease_id=self.lease_id,
                            )
                            return
                    raise DriveValidationError(f"Local file vanished before upload completed: {relpath}")

            # 1. Allocate & persist pregen_file_id in SQLite BEFORE any upload network request.
            pregen_id = self.store.allocate_pregen_id_for_job(job_id, self.client.generate_ids)
            refreshed = self.store.get_job(job_id) or job
            session_uri = refreshed.get("upload_session_uri")
            confirmed_offset = int(refreshed.get("confirmed_offset") or 0)

            app_props = json.loads(refreshed["app_props_json"]) if refreshed.get("app_props_json") else None

            def _on_session(uri: str) -> None:
                self.store.mark_job_uploading(job_id, uri, confirmed_offset=0)

            def _on_chunk(offset: int) -> None:
                self.store.update_job_offset(job_id, offset)

            if op == "upload_new":
                result = self.client.upload_new_immutable(
                    relpath,
                    src_path,
                    pregen_id=pregen_id,
                    app_props=app_props,
                    session_uri=session_uri,
                    offset=confirmed_offset,
                    chunk_size=self.upload_chunk_bytes,
                    on_session_created=_on_session,
                    on_chunk_confirmed=_on_chunk,
                )
                self.store.mark_job_verifying(job_id)
                self.store.mark_job_completed(
                    job_id,
                    drive_file_id=str(result["id"]),
                    md5=str(result.get("md5Checksum") or job["local_md5"]),
                    size=int(result.get("size") or job["local_size"]),
                    remote_modified_time=result.get("modifiedTime"),
                    local_mtime_ns=int(job["local_mtime_ns"]),
                    lease_id=self.lease_id,
                )
                self._cleanup_snapshot(snapshot_path)
                return

            if op == "upsert":
                result = self.client.upsert_by_file_id(
                    relpath,
                    src_path,
                    expected_file_id=refreshed.get("expected_file_id"),
                    expected_md5=refreshed.get("expected_md5"),
                    pregen_id=pregen_id,
                    app_props=app_props,
                    session_uri=session_uri,
                    offset=confirmed_offset,
                    chunk_size=self.upload_chunk_bytes,
                    on_session_created=_on_session,
                    on_chunk_confirmed=_on_chunk,
                )
                self.store.mark_job_verifying(job_id)
                is_conflict = bool(result.get("_conflict"))
                if is_conflict:
                    c_rel = str(result.get("_conflict_relpath") or relpath)
                    with self._state_lock:
                        self._conflict_copies += 1
                        self._conflict_resolved[relpath] = (int(job["local_mtime_ns"]), str(job["local_md5"]).lower())
                    self.store.mark_job_completed(
                        job_id,
                        drive_file_id=str(result["id"]),
                        md5=str(result.get("md5Checksum") or job["local_md5"]),
                        size=int(result.get("size") or job["local_size"]),
                        remote_modified_time=result.get("modifiedTime"),
                        local_mtime_ns=int(job["local_mtime_ns"]),
                        lease_id=self.lease_id,
                        update_baseline=True,
                        baseline_relpath=c_rel,
                    )
                else:
                    self.store.mark_job_completed(
                        job_id,
                        drive_file_id=str(result["id"]),
                        md5=str(result.get("md5Checksum") or job["local_md5"]),
                        size=int(result.get("size") or job["local_size"]),
                        remote_modified_time=result.get("modifiedTime"),
                        local_mtime_ns=int(job["local_mtime_ns"]),
                        lease_id=self.lease_id,
                    )
                self._cleanup_snapshot(snapshot_path)
                return

            raise DriveValidationError(f"Unsupported upload job op: {op!r}")

        except (DriveSecurityError, DriveBoundaryError, DriveValidationError) as exc:
            self.store.mark_job_retry_or_failed(
                job_id,
                error_msg=str(exc),
                next_retry_at=0.0,
                permanent=True,
            )
            self._cleanup_snapshot(snapshot_path)
        except (DriveAuthError, DriveChecksumError, DriveConflictError, DriveUploadError, DriveClientError, OSError) as exc:
            attempts_after = int(job["attempts"]) + 1
            permanent = isinstance(exc, DriveAuthError) or attempts_after >= self.max_job_attempts
            reset_session = isinstance(exc, (DriveChecksumError, DriveConflictError))
            next_retry = 0.0 if permanent else float(self._clock()) + self._retry_backoff_sec(attempts_after)
            self.store.mark_job_retry_or_failed(
                job_id,
                error_msg=str(exc),
                next_retry_at=next_retry,
                permanent=permanent,
                reset_session=reset_session,
            )
            if permanent:
                self._cleanup_snapshot(snapshot_path)

    def _execute_delete_job(self, job: dict[str, Any]) -> None:
        job_id = str(job["job_id"])
        relpath = str(job["relpath"])
        category = str(job["category"])
        if category not in EXPLICIT_DELETE_ALLOWED_CATEGORIES:
            raise DriveBoundaryError(f"Explicit delete is not permitted for category {category!r}")
        trashed_ids: list[str] = []
        candidate_ids: list[str] = []
        if job.get("expected_file_id"):
            candidate_ids.append(str(job["expected_file_id"]))
        for item in self.client.find_files(relpath):
            fid = str(item.get("id") or "")
            if fid and fid not in candidate_ids:
                candidate_ids.append(fid)
        for fid in candidate_ids:
            try:
                self.client.trash_by_file_id(fid, verify_boundary=True)
                trashed_ids.append(fid)
            except DriveNotFoundError:
                continue
        self.store.delete_baseline(relpath)
        self.store.mark_job_completed(
            job_id,
            drive_file_id=trashed_ids[0] if trashed_ids else None,
            md5="",
            size=0,
            remote_modified_time=None,
            local_mtime_ns=0,
            lease_id=self.lease_id,
            update_baseline=False,
            record_completion=False,
        )

    # ------------------------------------------------------------------
    # Control Plane Operations (`/status`, `/flush`, `/drain`, `/delete`)
    # ------------------------------------------------------------------

    def explicit_delete(self, *, category: str, relpath: str) -> dict[str, Any]:
        """Controlled soft-delete strictly restricted to ``warmup/``."""
        cat = str(category or "").strip()
        if cat not in EXPLICIT_DELETE_ALLOWED_CATEGORIES:
            raise DriveBoundaryError(f"Remote delete is forbidden for category {cat!r}; only warmup/ is allowed")
        norm = normalize_relpath(relpath)
        if not norm.startswith(f"{cat}/") or norm == cat:
            raise DriveSecurityError(f"Delete path {relpath!r} must reside strictly inside {cat}/")
        # Validate against symlinks / directory traversal on disk.
        local_target = _resolve_safe_local_path(self.workspace_subdir, norm)
        baseline = self.store.get_baseline(norm)

        # Find all matching Drive file IDs (baseline + current Drive listing) and soft-trash them.
        candidate_ids: list[str] = []
        if baseline and baseline.get("drive_file_id"):
            candidate_ids.append(str(baseline["drive_file_id"]))
        for item in self.client.find_files(norm):
            fid = str(item.get("id") or "")
            if fid and fid not in candidate_ids:
                candidate_ids.append(fid)

        job_id, _, obsolete = self.store.enqueue_job(
            relpath=norm,
            category=cat,
            op="delete_explicit",
            local_mtime_ns=0,
            local_size=0,
            local_md5="",
            expected_file_id=candidate_ids[0] if candidate_ids else None,
        )
        for snap in obsolete:
            self._cleanup_snapshot(snap)

        trashed_ids: list[str] = []
        try:
            for fid in candidate_ids:
                try:
                    self.client.trash_by_file_id(fid, verify_boundary=True)
                    trashed_ids.append(fid)
                except DriveNotFoundError:
                    continue
        except DriveClientError as exc:
            self.store.mark_job_retry_or_failed(job_id, error_msg=str(exc), next_retry_at=0.0, permanent=True)
            self._publish_status_file()
            raise

        self.store.delete_baseline(norm)
        self.store.mark_job_completed(
            job_id,
            drive_file_id=trashed_ids[0] if trashed_ids else None,
            md5="",
            size=0,
            remote_modified_time=None,
            local_mtime_ns=0,
            lease_id=self.lease_id,
            update_baseline=False,
            record_completion=False,
        )
        try:
            if local_target.is_file() and not local_target.is_symlink():
                local_target.unlink(missing_ok=True)
        except OSError:
            pass
        with self._state_lock:
            self._observed.pop(norm, None)
            self._sqlite_observed.pop(norm, None)
            self._sqlite_synced_stamps.pop(norm, None)
        self._publish_status_file()
        return {"deleted": True, "category": cat, "relpath": norm, "trashed_file_ids": trashed_ids}

    def flush(self, *, relpath: str | None = None, timeout: float = 30.0) -> dict[str, Any]:
        """Force immediate scan (bypassing debounce) and upload of ``relpath`` or all pending files."""
        target = normalize_relpath(relpath) if relpath is not None else None
        if target is not None:
            _resolve_safe_local_path(self.workspace_subdir, target)
        deadline = self._monotonic() + max(0.1, float(timeout))
        poll_sleep = min(0.05, max(0.01, self.file_settle_sec / 4.0)) if self.file_settle_sec > 0 else 0.01

        while True:
            self.scan_once(bypass_debounce=True, target_relpath=target)
            # Drain due jobs (ignoring retry backoff so flush actively retries transient hiccups).
            while self.process_one_job(ignore_backoff=True, target_relpath=target):
                if self._monotonic() >= deadline:
                    break

            counts = self.store.get_counts(relpath=target)
            with self._state_lock:
                pending_observation = (
                    (target in self._observed or target in self._sqlite_observed)
                    if target is not None
                    else bool(self._observed or self._sqlite_observed)
                )
            if (
                counts["uploads_queued"] == 0
                and counts["uploads_in_progress"] == 0
                and not pending_observation
            ):
                ok = counts["errored_files"] == 0
                return {"flushed": ok, "timed_out": False, "status": self.get_status()}
            if self._monotonic() >= deadline:
                return {"flushed": False, "timed_out": True, "status": self.get_status()}
            self._sleeper(poll_sleep)

    def drain(self, *, timeout: float = 120.0, wait_open_writes_sec: float = 30.0) -> dict[str, Any]:
        """Stop background backfill, wait for open writes, and flush all local changes before shutdown.

        Fail-closed: returns ``drained=True`` only when ``open_writes == 0``,
        ``uploads_queued == 0``, ``uploads_in_progress == 0``, and ``errored_files == 0``.
        """
        with self._state_lock:
            self._draining = True
            self._drained = False
        self._publish_status_file()

        start_mono = self._monotonic()
        deadline = start_mono + max(0.5, float(timeout))
        open_deadline = min(deadline, start_mono + max(0.0, float(wait_open_writes_sec)))
        poll_sleep = min(0.05, max(0.01, self.file_settle_sec / 4.0)) if self.file_settle_sec > 0 else 0.01

        # 1. Wait for active open write handles to close.
        while True:
            open_writes = scan_open_writes(self.workspace_subdir, proc_root=self._proc_root, include_sqlite=False)
            with self._state_lock:
                self._last_open_writes = len(open_writes)
            if not open_writes:
                break
            if self._monotonic() >= open_deadline:
                status = self.get_status()
                self._publish_status_file()
                return {"drained": False, "reason": "open_writes_timeout", "status": status}
            self._sleeper(poll_sleep)

        # A file can be created and closed while an earlier upload is in flight.
        # Require a second quiet scan after the queue empties, including when
        # the background worker consumed the job instead of this thread.
        quiet_completed = None
        while True:
            enqueued = self.scan_once(bypass_debounce=True)
            while self.process_one_job(ignore_backoff=True):
                if self._monotonic() >= deadline:
                    break

            open_writes = scan_open_writes(self.workspace_subdir, proc_root=self._proc_root, include_sqlite=False)
            counts = self.store.get_counts()
            with self._state_lock:
                self._last_open_writes = len(open_writes)
                pending_observation = bool(self._observed or self._sqlite_observed or self._active_upload_jobs)

            if (
                not open_writes
                and not pending_observation
                and counts["uploads_queued"] == 0
                and counts["uploads_in_progress"] == 0
            ):
                if counts["errored_files"] > 0:
                    status = self.get_status()
                    self._publish_status_file()
                    return {"drained": False, "reason": "errored_files", "status": status}
                if not enqueued and quiet_completed == counts["completed_count"]:
                    with self._state_lock:
                        self._drained = True
                    status = self.get_status()
                    self._publish_status_file()
                    return {"drained": True, "reason": None, "status": status}
                quiet_completed = counts["completed_count"]
            else:
                quiet_completed = None

            if self._monotonic() >= deadline:
                reason = "open_writes_timeout" if open_writes else "drain_timeout"
                status = self.get_status()
                self._publish_status_file()
                return {"drained": False, "reason": reason, "status": status}
            self._sleeper(poll_sleep)

    def get_status(self) -> dict[str, Any]:
        """Return strictly redacted sync metrics (never exposes credentials or session URIs)."""
        counts = self.store.get_counts()
        last_err = self.store.get_last_error()
        last_sync_at = self.store.get_last_sync_at()
        recent = self.store.get_recent_uploads(limit=20)
        pending_bf = self.store.count_pending_backfill()

        with self._state_lock:
            in_prog = max(counts["uploads_in_progress"], len(self._active_upload_jobs))
            input_hydrate = dict(self._input_hydrate)
            input_hydrate["pending_backfill"] = pending_bf
            payload: dict[str, Any] = {
                "ok": counts["errored_files"] == 0,
                "pid": os.getpid(),
                "subdir": self.subdir,
                "lease_id": self.lease_id,
                "draining": self._draining,
                "drained": self._drained,
                "open_writes": self._last_open_writes,
                "uploads_queued": counts["uploads_queued"],
                "uploads_in_progress": in_prog,
                "errored_files": counts["errored_files"],
                "completed_count": counts["completed_count"],
                "conflict_copies": self._conflict_copies,
                "last_sync_at": last_sync_at,
                "last_scan_at": self._last_scan_at,
                "last_error": redact_sensitive_text(last_err, (self.sync_token,)) if last_err else None,
                "input_hydrate": input_hydrate,
                "recent_uploads": recent,
            }
        return payload

    def _publish_status_file(self) -> None:
        try:
            atomic_write_json(self.root / "sync-status.json", self.get_status(), mode=0o600)
        except OSError:
            pass

    def _publish_state_file(self, args: list[str] | None = None) -> None:
        pid = os.getpid()
        argv = list(args) if args is not None else list(sys.argv)
        if argv and str(argv[0]).endswith(".py") and sys.executable:
            resolved_args = [sys.executable, *argv]
        else:
            resolved_args = argv
        payload = {
            "sync_pid": pid,
            "sync_start_id": proc_start_id(pid, proc_root=self._proc_root),
            "sync_args": resolved_args,
            "sync_addr": self.bound_addr,
            "subdir": self.subdir,
            "updated_at": float(self._clock()),
        }
        try:
            atomic_write_json(self.root / "sync-state.json", payload, mode=0o600)
        except OSError:
            pass

    # ------------------------------------------------------------------
    # Background Loop & HTTP Server Lifecycle
    # ------------------------------------------------------------------

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.scan_once()
                did_work = False
                while not self._stop_event.is_set() and self.process_one_job():
                    did_work = True
                if not did_work and not self._stop_event.is_set():
                    self.backfill_one_input()
                self._publish_status_file()
            except Exception as exc:
                LOG.warning(
                    "Sync worker loop error: %s",
                    redact_sensitive_text(str(exc), (self.sync_token,)),
                )
            self._wake_event.wait(timeout=self.scan_interval_sec)
            self._wake_event.clear()

    def start(self, *, run_recovery: bool = True, start_worker: bool = True, args: list[str] | None = None) -> str:
        """Start HTTP control server and background sync loop. Returns bound ``host:port``."""
        self.ensure_local_workspace()
        if run_recovery:
            self.recover_incomplete_jobs()

        self._stop_event.clear()
        self._http_server = _SyncHTTPServer((self.host, self.port), self)
        bound_host, bound_port = self._http_server.server_address[:2]
        self.bound_addr = f"{bound_host}:{bound_port}"
        self._publish_state_file(args=args)
        self._publish_status_file()

        self._http_thread = threading.Thread(
            target=self._http_server.serve_forever,
            kwargs={"poll_interval": 0.2},
            name="native-drive-sync-http",
            daemon=True,
        )
        self._http_thread.start()

        if start_worker:
            self._worker_thread = threading.Thread(
                target=self._worker_loop,
                name="native-drive-sync-worker",
                daemon=True,
            )
            self._worker_thread.start()
        return self.bound_addr

    def stop(self) -> None:
        """Gracefully stop background loop, HTTP server, and SQLite connection (idempotent)."""
        if self._closed:
            return
        self._stop_event.set()
        self._wake_event.set()
        if self._worker_thread is not None:
            self._worker_thread.join(timeout=5.0)
            self._worker_thread = None
        if self._http_server is not None:
            try:
                self._http_server.shutdown()
                self._http_server.server_close()
            except Exception:
                pass
            self._http_server = None
        if self._http_thread is not None:
            self._http_thread.join(timeout=5.0)
            self._http_thread = None
        self._publish_status_file()
        self._closed = True
        self.store.close()
        if self.key_store is not None:
            self.key_store.clear()


# ---------------------------------------------------------------------------
# Confidential Key-Pipe Reception & Process Hardening (§4.2, Commit 3b)
# ---------------------------------------------------------------------------

_DRIVE_ENC_PROTOCOL_VERSION = 1
_DRIVE_ENC_BUNDLE_FORMAT = "CGS-SESSION-KEYS-V1"
_DRIVE_ENC_KEY_ID_PREFIX = b"CGSENC/v1/key-id"
_DRIVE_ENC_HEX32 = re.compile(r"^[0-9a-f]{32}$")


def harden_key_holding_process() -> dict[str, Any]:
    """Disable core dumps & Linux ptrace dumpability before reading key material from pipe FD."""
    info: dict[str, Any] = {"platform": sys.platform}
    if sys.platform.startswith("linux"):
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        rc = int(libc.prctl(4, 0, 0, 0, 0))
        if rc != 0:
            raise DriveSecurityError(f"prctl(PR_SET_DUMPABLE, 0) failed errno={ctypes.get_errno()}")
        after = int(libc.prctl(3, 0, 0, 0, 0))
        if after != 0:
            raise DriveSecurityError(f"PR_GET_DUMPABLE remained {after}")
        info["dumpable"] = after
    try:
        import resource

        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        soft, hard = resource.getrlimit(resource.RLIMIT_CORE)
        if soft != 0 or hard != 0:
            raise DriveSecurityError(f"RLIMIT_CORE remained {(soft, hard)}")
        info["rlimit_core"] = [soft, hard]
    except ImportError:
        pass
    return info


class SyncEncryptionKeyStore:
    """In-memory Drive encryption key holder for hydrate/serve processes (redacted repr)."""

    def __init__(self, metadata: dict[str, Any], keys: dict[str, bytes]) -> None:
        self.metadata = dict(metadata)
        self._keys = dict(keys)
        self._cleared = False

    def __repr__(self) -> str:
        return (
            f"SyncEncryptionKeyStore(scope_digest={self.metadata.get('scope_digest')!r}, "
            f"key_count={len(self._keys)}, cleared={self._cleared!r}, keys='<redacted>')"
        )

    __str__ = __repr__

    @property
    def key_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._keys.keys()))

    def get_key(self, key_id: str) -> bytes | None:
        return self._keys.get(key_id)

    def clear(self) -> None:
        self._keys.clear()
        self._cleared = True
        gc.collect()


def load_sync_encryption_policy(root: Path) -> dict[str, Any] | None:
    policy_path = Path(root) / "drive-encryption-policy.json"
    if not policy_path.is_file():
        return None
    try:
        parsed = json.loads(policy_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise DriveSecurityError(f"Invalid drive-encryption-policy.json: {type(exc).__name__}") from exc
    if not isinstance(parsed, dict):
        raise DriveSecurityError("drive-encryption-policy.json must be a JSON object")
    if parsed.get("protocol_version") != _DRIVE_ENC_PROTOCOL_VERSION:
        raise DriveSecurityError(f"Unsupported drive encryption protocol_version: {parsed.get('protocol_version')!r}")
    return parsed


def load_sync_key_store_from_fd(
    fd: int,
    *,
    policy: dict[str, Any] | None = None,
) -> SyncEncryptionKeyStore:
    """Harden process, read & immediately close anonymous pipe FD, and validate key fingerprints."""
    if not isinstance(fd, int) or fd < 3:
        raise DriveSecurityError(f"Invalid --drive-keys-fd: {fd!r}")
    harden_key_holding_process()
    with os.fdopen(fd, "rb") as kf:
        raw = kf.read()
    try:
        bundle = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DriveSecurityError("Malformed key bundle received over --drive-keys-fd") from exc
    finally:
        del raw
    if not isinstance(bundle, dict) or bundle.get("format") != _DRIVE_ENC_BUNDLE_FORMAT:
        raise DriveSecurityError("Unsupported key bundle format received over --drive-keys-fd")
    if bundle.get("protocol_version") != _DRIVE_ENC_PROTOCOL_VERSION:
        raise DriveSecurityError("Unsupported key bundle protocol_version received over --drive-keys-fd")
    raw_keys = bundle.get("keys")
    if not isinstance(raw_keys, dict) or not raw_keys:
        raise DriveSecurityError("Empty key bundle received over --drive-keys-fd")
    parsed_keys: dict[str, bytes] = {}
    for kid, enc in raw_keys.items():
        if not isinstance(kid, str) or not _DRIVE_ENC_HEX32.fullmatch(kid) or not isinstance(enc, str) or "=" in enc:
            raise DriveSecurityError("Invalid key entry in --drive-keys-fd bundle")
        padded = enc + ("=" * ((4 - len(enc) % 4) % 4))
        mk = base64.urlsafe_b64decode(padded.encode("ascii"))
        if len(mk) != 32 or hashlib.sha256(_DRIVE_ENC_KEY_ID_PREFIX + mk).digest()[:16].hex() != kid:
            raise DriveSecurityError("Key fingerprint mismatch in --drive-keys-fd bundle")
        parsed_keys[kid] = mk
    if isinstance(policy, dict):
        for field in ("scope_digest", "owner_id", "drive_account_id", "native_drive_subdir", "lease_id", "policy_version"):
            if field in policy and bundle.get(field) != policy.get(field):
                raise DriveSecurityError(f"Key bundle {field} mismatch against drive-encryption-policy.json")
        active_kid = policy.get("active_key_id")
        if policy.get("enabled") is True and (not isinstance(active_kid, str) or active_kid not in parsed_keys):
            raise DriveSecurityError("Key bundle missing active key required by policy")
        for req_kid in policy.get("required_key_ids") or ():
            if req_kid not in parsed_keys:
                raise DriveSecurityError("Key bundle missing historical decryption key required by policy")
    meta = {k: v for k, v in bundle.items() if k != "keys"}
    return SyncEncryptionKeyStore(meta, parsed_keys)


def _strip_drive_keys_fd_arg(argv: list[str]) -> list[str]:
    """Never persist transient ``--drive-keys-fd`` numbers into ``sync-state.json``."""
    out: list[str] = []
    skip_next = False
    for token in argv:
        if skip_next:
            skip_next = False
            continue
        if token == "--drive-keys-fd":
            skip_next = True
            continue
        if token.startswith("--drive-keys-fd="):
            continue
        out.append(token)
    return out


# ---------------------------------------------------------------------------
# CLI Entrypoint (VM deployment)
# ---------------------------------------------------------------------------


def _configure_logging(root: Path) -> None:
    log_path = root / "sync.log"
    root.mkdir(parents=True, exist_ok=True)
    if not log_path.exists():
        atomic_write_bytes(log_path, b"", mode=0o600)
    else:
        try:
            os.chmod(log_path, 0o600)
        except OSError:
            pass
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[logging.FileHandler(log_path, encoding="utf-8")],
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Native ComfyUI Google Drive API v3 Sync Daemon")
    sub = parser.add_subparsers(dest="command", required=True)

    p_hydrate = sub.add_parser("hydrate", help="Boot-time hydrate user/warmup and bounded input/")
    p_hydrate.add_argument("--root", default="/content/ai-studio/native")
    p_hydrate.add_argument("--auth", default=None)
    p_hydrate.add_argument("--local-min-free-gb", type=int, default=DEFAULT_MIN_FREE_GB)
    p_hydrate.add_argument("--drive-keys-fd", type=int, default=None)

    p_serve = sub.add_parser("serve", help="Run incremental sync daemon + 127.0.0.1:5573 control API")
    p_serve.add_argument("--root", default="/content/ai-studio/native")
    p_serve.add_argument("--auth", default=None)
    p_serve.add_argument("--host", default=DEFAULT_SYNC_HOST)
    p_serve.add_argument("--port", type=int, default=DEFAULT_SYNC_PORT)
    p_serve.add_argument("--hydrate", action="store_true")
    p_serve.add_argument("--local-min-free-gb", type=int, default=DEFAULT_MIN_FREE_GB)
    p_serve.add_argument("--drive-keys-fd", type=int, default=None)

    p_status = sub.add_parser("status", help="Query local sync daemon /status")
    p_status.add_argument("--root", default="/content/ai-studio/native")
    p_status.add_argument("--addr", default=None)

    p_flush = sub.add_parser("flush", help="Trigger authenticated /flush")
    p_flush.add_argument("--root", default="/content/ai-studio/native")
    p_flush.add_argument("--addr", default=None)
    p_flush.add_argument("--relpath", default=None)
    p_flush.add_argument("--timeout", type=float, default=30.0)

    p_drain = sub.add_parser("drain", help="Trigger authenticated /drain")
    p_drain.add_argument("--root", default="/content/ai-studio/native")
    p_drain.add_argument("--addr", default=None)
    p_drain.add_argument("--timeout", type=float, default=120.0)

    p_delete = sub.add_parser("delete", help="Trigger authenticated /delete (warmup/ only)")
    p_delete.add_argument("--root", default="/content/ai-studio/native")
    p_delete.add_argument("--addr", default=None)
    p_delete.add_argument("--category", required=True)
    p_delete.add_argument("--relpath", required=True)

    args = parser.parse_args(argv)
    root = Path(args.root)

    if args.command in {"status", "flush", "drain", "delete"}:
        if args.command == "status":
            code, data = request_sync_control(root, "GET", "/status", sync_addr=args.addr, timeout=10.0)
        elif args.command == "flush":
            body: dict[str, Any] = {"timeout": args.timeout}
            if args.relpath:
                body["relpath"] = args.relpath
            code, data = request_sync_control(
                root, "POST", "/flush", payload=body, sync_addr=args.addr, timeout=args.timeout + 5.0
            )
        elif args.command == "drain":
            code, data = request_sync_control(
                root,
                "POST",
                "/drain",
                payload={"timeout": args.timeout},
                sync_addr=args.addr,
                timeout=args.timeout + 10.0,
            )
        else:
            code, data = request_sync_control(
                root,
                "POST",
                "/delete",
                payload={"category": args.category, "relpath": args.relpath},
                sync_addr=args.addr,
                timeout=30.0,
            )
        print(json.dumps(data, ensure_ascii=False))
        return 0 if 200 <= code < 300 else 1

    _configure_logging(root)
    enc_policy = load_sync_encryption_policy(root)
    key_store: SyncEncryptionKeyStore | None = None
    keys_fd = getattr(args, "drive_keys_fd", None)
    try:
        if keys_fd is not None:
            key_store = load_sync_key_store_from_fd(keys_fd, policy=enc_policy)
            keys_fd = None
        elif isinstance(enc_policy, dict) and enc_policy.get("requires_key_delivery") is True:
            raise DriveSecurityError(
                "drive-encryption-policy.json requires keys over --drive-keys-fd; refusing plaintext fallback"
            )

        auth_path = Path(args.auth) if args.auth else (root / "drive-auth.json")
        client = NativeDriveClient.from_auth_file(auth_path)
        daemon = NativeDriveSyncDaemon(
            root,
            client,
            host=getattr(args, "host", DEFAULT_SYNC_HOST),
            port=getattr(args, "port", DEFAULT_SYNC_PORT),
            local_min_free_gb=int(args.local_min_free_gb),
            encryption_policy=enc_policy,
            key_store=key_store,
        )

        if args.command == "hydrate":
            try:
                result = daemon.hydrate()
                print(json.dumps(result, ensure_ascii=False))
                return 0
            finally:
                daemon.store.close()
                if key_store is not None:
                    key_store.clear()

        # serve
        if args.hydrate:
            daemon.hydrate()
        stop_signal = threading.Event()

        def _handle_signal(_signum: int, _frame: Any) -> None:
            stop_signal.set()

        signal.signal(signal.SIGTERM, _handle_signal)
        signal.signal(signal.SIGINT, _handle_signal)

        clean_args = _strip_drive_keys_fd_arg(list(sys.argv if argv is None else [sys.argv[0], *argv]))
        daemon.start(run_recovery=True, start_worker=True, args=clean_args)
        try:
            while not stop_signal.is_set():
                stop_signal.wait(timeout=0.5)
        finally:
            daemon.stop()
        return 0
    finally:
        if keys_fd is not None:
            with contextlib.suppress(OSError):
                os.close(keys_fd)
        if key_store is not None:
            key_store.clear()


if __name__ == "__main__":
    raise SystemExit(main())
