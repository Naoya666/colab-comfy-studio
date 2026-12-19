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
import mimetypes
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
import unicodedata
import urllib.parse
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing, contextmanager
from datetime import datetime, timezone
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
        _canonical_remote_version,
        build_output_app_properties,
        compute_file_md5_and_size,
        conflict_relpath,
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
        _canonical_remote_version,
        build_output_app_properties,
        compute_file_md5_and_size,
        conflict_relpath,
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

ACTIVE_JOB_STATES: tuple[str, ...] = ("pending", "id_allocated", "staged", "uploading", "verifying")
INCOMPLETE_RECOVERY_STATES: tuple[str, ...] = ("id_allocated", "staged", "uploading", "verifying")

RESERVED_ENC_DIRS: frozenset[str] = frozenset(
    {
        "output/_enc",
        "user/_enc_workflows",
        "workflows-archived/_enc",
        "warmup/_enc",
        "input/_enc",
        "user/_enc",
    }
)
RESERVED_ENC_DIR_TO_CAT: dict[str, str] = {
    "output/_enc": "output",
    "user/_enc_workflows": "workflow",
    "workflows-archived/_enc": "archived",
    "warmup/_enc": "warmup",
    "input/_enc": "input",
    "user/_enc": "user",
}
VALID_INPUT_SYNC_POLICIES: frozenset[str] = frozenset({"encrypted", "ephemeral"})


def _load_drive_crypto() -> Any:
    """Lazily import ``drive_crypto`` so top-level stdlib / ``python -S`` imports stay dependency-free."""
    try:
        from . import drive_crypto as dc

        return dc
    except ImportError:
        import drive_crypto as dc

        return dc


def _compute_file_hashes_and_size(path: Path | str, *, buf_size: int = 1024 * 1024) -> tuple[str, str, int]:
    """Stream-compute ``(md5_hex, sha256_hex, size_bytes)`` in a single pass."""
    p = Path(path)
    md5_h = hashlib.md5()
    sha_h = hashlib.sha256()
    total = 0
    with p.open("rb") as fh:
        while True:
            chunk = fh.read(buf_size)
            if not chunk:
                break
            md5_h.update(chunk)
            sha_h.update(chunk)
            total += len(chunk)
    return md5_h.hexdigest().lower(), sha_h.hexdigest().lower(), total


def _is_in_reserved_enc_dir(relpath: str) -> bool:
    norm = relpath.strip("/")
    return any(norm == ns or norm.startswith(ns + "/") for ns in RESERVED_ENC_DIRS)


def _looks_like_encrypted_item_meta(item: dict[str, Any]) -> bool:
    """Fast stdlib-only check for encrypted candidate metadata (does not require ``cryptography``)."""
    rel = str(item.get("relpath") or "").strip("/")
    name = str(item.get("name") or "")
    props = item.get("appProperties") if isinstance(item.get("appProperties"), dict) else {}
    if _is_in_reserved_enc_dir(rel):
        return True
    if name.lower().endswith(".cgsenc"):
        return True
    if any(k in props for k in ("cgs_enc", "cgs_cat", "cgs_kid")):
        return True
    if any(isinstance(v, str) and "x25519-aes256gcm-v1" in v for v in props.values()):
        return True
    return False


def _canonical_collision_key(relpath: str) -> str:
    return unicodedata.normalize("NFC", relpath).casefold()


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
    local_md5 TEXT,
    local_size INTEGER,
    remote_relpath TEXT,
    remote_md5 TEXT,
    remote_size INTEGER,
    remote_version TEXT,
    remote_modified_time TEXT,
    local_mtime_ns INTEGER NOT NULL,
    encrypted INTEGER NOT NULL DEFAULT 0,
    key_id TEXT,
    supersedes_json TEXT,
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
    expected_remote_version TEXT,
    expected_remote_md5 TEXT,
    pregen_file_id TEXT,
    upload_session_uri TEXT,
    confirmed_offset INTEGER NOT NULL DEFAULT 0,
    app_props_json TEXT,
    snapshot_path TEXT,
    prompt_id TEXT,
    scope TEXT,
    policy_version INTEGER,
    encrypted INTEGER NOT NULL DEFAULT 0,
    key_id TEXT,
    remote_relpath TEXT,
    staged_cipher_path TEXT,
    cipher_md5 TEXT,
    cipher_size INTEGER,
    plain_sha256 TEXT,
    supersedes_json TEXT,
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
    encrypted INTEGER NOT NULL DEFAULT 0,
    key_id TEXT,
    remote_relpath TEXT,
    plain_sha256 TEXT,
    uploaded_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_completed_uploads_relpath ON completed_uploads(relpath, seq);

CREATE TABLE IF NOT EXISTS input_backfill_queue (
    relpath TEXT PRIMARY KEY,
    drive_file_id TEXT NOT NULL,
    md5 TEXT,
    size INTEGER NOT NULL,
    remote_version TEXT,
    remote_relpath TEXT,
    plain_size INTEGER,
    plain_sha256 TEXT,
    remote_size INTEGER,
    remote_modified_time TEXT,
    encrypted INTEGER NOT NULL DEFAULT 0,
    key_id TEXT,
    supersedes_json TEXT,
    state TEXT NOT NULL,
    sort_order INTEGER NOT NULL DEFAULT 0,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS hydrate_records (
    relpath TEXT PRIMARY KEY,
    category TEXT NOT NULL,
    drive_file_id TEXT NOT NULL,
    remote_version TEXT,
    remote_relpath TEXT NOT NULL,
    remote_md5 TEXT,
    remote_size INTEGER,
    remote_modified_time TEXT,
    plain_size INTEGER NOT NULL,
    plain_sha256 TEXT,
    encrypted INTEGER NOT NULL DEFAULT 0,
    key_id TEXT,
    supersedes_json TEXT,
    state TEXT NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS sync_meta (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL,
    updated_at REAL NOT NULL
);
"""

_TABLE_MIGRATION_COLUMNS: dict[str, tuple[tuple[str, str], ...]] = {
    "file_baselines": (
        ("local_md5", "TEXT"),
        ("local_size", "INTEGER"),
        ("remote_relpath", "TEXT"),
        ("remote_md5", "TEXT"),
        ("remote_size", "INTEGER"),
        ("remote_version", "TEXT"),
        ("encrypted", "INTEGER NOT NULL DEFAULT 0"),
        ("key_id", "TEXT"),
        ("supersedes_json", "TEXT"),
    ),
    "upload_jobs": (
        ("expected_remote_version", "TEXT"),
        ("expected_remote_md5", "TEXT"),
        ("scope", "TEXT"),
        ("policy_version", "INTEGER"),
        ("encrypted", "INTEGER NOT NULL DEFAULT 0"),
        ("key_id", "TEXT"),
        ("remote_relpath", "TEXT"),
        ("staged_cipher_path", "TEXT"),
        ("cipher_md5", "TEXT"),
        ("cipher_size", "INTEGER"),
        ("plain_sha256", "TEXT"),
        ("supersedes_json", "TEXT"),
    ),
    "completed_uploads": (
        ("encrypted", "INTEGER NOT NULL DEFAULT 0"),
        ("key_id", "TEXT"),
        ("remote_relpath", "TEXT"),
        ("plain_sha256", "TEXT"),
    ),
    "input_backfill_queue": (
        ("remote_version", "TEXT"),
        ("remote_relpath", "TEXT"),
        ("plain_size", "INTEGER"),
        ("plain_sha256", "TEXT"),
        ("remote_size", "INTEGER"),
        ("encrypted", "INTEGER NOT NULL DEFAULT 0"),
        ("key_id", "TEXT"),
        ("supersedes_json", "TEXT"),
    ),
}


class SyncQueueStore:
    """Thread-safe SQLite WAL persistence for baselines, upload jobs, hydrate records, and completions."""

    def __init__(
        self,
        db_path: Path | str,
        *,
        clock: Callable[[], float] = time.time,
        default_scope: str | None = None,
        default_policy_version: int = 0,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._clock = clock
        self._default_scope = default_scope
        self._default_policy_version = int(default_policy_version)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), timeout=10.0, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA busy_timeout=5000")
            self._conn.executescript(_SCHEMA_SQL)
            self._migrate_schema_locked()
            self._conn.commit()
        self._enforce_permissions()

    def _table_columns_locked(self, table: str) -> set[str]:
        rows = self._conn.execute(f"PRAGMA table_info({table})").fetchall()
        return {str(r["name"]) for r in rows}

    def _migrate_schema_locked(self) -> None:
        """Transactionally upgrade legacy v1 sync-queue.db schemas (§5.3)."""
        now = float(self._clock())
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            added_scope_col = False
            for table, cols in _TABLE_MIGRATION_COLUMNS.items():
                existing = self._table_columns_locked(table)
                for col_name, col_def in cols:
                    if col_name not in existing:
                        self._conn.execute(f"ALTER TABLE {table} ADD COLUMN {col_name} {col_def}")
                        if table == "upload_jobs" and col_name == "scope":
                            added_scope_col = True

            # Backfill split local/remote plaintext baselines on legacy rows.
            self._conn.execute(
                """
                UPDATE file_baselines
                SET local_md5 = COALESCE(local_md5, md5),
                    local_size = COALESCE(local_size, size),
                    remote_relpath = COALESCE(remote_relpath, relpath),
                    remote_md5 = COALESCE(remote_md5, md5),
                    remote_size = COALESCE(remote_size, size),
                    encrypted = COALESCE(encrypted, 0)
                WHERE local_md5 IS NULL
                   OR local_size IS NULL
                   OR remote_relpath IS NULL
                   OR remote_md5 IS NULL
                   OR remote_size IS NULL
                """
            )

            # Backfill extended input_backfill_queue fields on legacy rows.
            self._conn.execute(
                """
                UPDATE input_backfill_queue
                SET remote_relpath = COALESCE(remote_relpath, relpath),
                    plain_size = COALESCE(plain_size, size),
                    remote_size = COALESCE(remote_size, size),
                    encrypted = COALESCE(encrypted, 0)
                WHERE remote_relpath IS NULL
                   OR plain_size IS NULL
                   OR remote_size IS NULL
                """
            )

            # Pause pre-upgrade legacy active jobs whose origin/scope cannot be confirmed (§5.3).
            if added_scope_col:
                placeholders = ",".join("?" for _ in ACTIVE_JOB_STATES)
                self._conn.execute(
                    f"""
                    UPDATE upload_jobs
                    SET state = 'paused_review',
                        last_error = COALESCE(last_error, 'paused_legacy_job_unverified_scope'),
                        updated_at = ?
                    WHERE scope IS NULL AND state IN ({placeholders})
                    """,
                    (now, *ACTIVE_JOB_STATES),
                )
            self._conn.commit()
        except BaseException:
            self._conn.rollback()
            raise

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
        local_md5: str | None = None,
        local_size: int | None = None,
        remote_relpath: str | None = None,
        remote_md5: str | None = None,
        remote_size: int | None = None,
        remote_version: str | None = None,
        encrypted: bool = False,
        key_id: str | None = None,
        supersedes_json: str | None = None,
    ) -> None:
        norm = normalize_relpath(relpath)
        l_md5 = (local_md5 if local_md5 is not None else md5).lower()
        l_size = int(local_size if local_size is not None else size)
        r_rel = normalize_relpath(remote_relpath) if remote_relpath else norm
        r_md5 = (remote_md5 if remote_md5 is not None else l_md5).lower()
        r_size = int(remote_size if remote_size is not None else l_size)
        now = float(self._clock())
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO file_baselines (
                    relpath, category, drive_file_id, md5, size,
                    local_md5, local_size, remote_relpath, remote_md5, remote_size,
                    remote_version, remote_modified_time, local_mtime_ns,
                    encrypted, key_id, supersedes_json, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(relpath) DO UPDATE SET
                    category = excluded.category,
                    drive_file_id = excluded.drive_file_id,
                    md5 = excluded.md5,
                    size = excluded.size,
                    local_md5 = excluded.local_md5,
                    local_size = excluded.local_size,
                    remote_relpath = excluded.remote_relpath,
                    remote_md5 = excluded.remote_md5,
                    remote_size = excluded.remote_size,
                    remote_version = excluded.remote_version,
                    remote_modified_time = excluded.remote_modified_time,
                    local_mtime_ns = excluded.local_mtime_ns,
                    encrypted = excluded.encrypted,
                    key_id = excluded.key_id,
                    supersedes_json = excluded.supersedes_json,
                    updated_at = excluded.updated_at
                """,
                (
                    norm,
                    category,
                    drive_file_id,
                    l_md5,
                    l_size,
                    l_md5,
                    l_size,
                    r_rel,
                    r_md5,
                    r_size,
                    remote_version,
                    remote_modified_time,
                    int(local_mtime_ns),
                    1 if encrypted else 0,
                    key_id,
                    supersedes_json,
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
    # hydrate_records (§5.2 / §5.3 crash-safe hydrate baseline recovery)
    # ------------------------------------------------------------------

    def upsert_hydrate_record(
        self,
        *,
        relpath: str,
        category: str,
        drive_file_id: str,
        remote_version: str | None,
        remote_relpath: str,
        remote_md5: str | None,
        remote_size: int | None,
        remote_modified_time: str | None,
        plain_size: int,
        plain_sha256: str | None,
        encrypted: bool,
        key_id: str | None,
        supersedes_json: str | None,
        state: str = "in_progress",
    ) -> None:
        norm = normalize_relpath(relpath)
        r_rel = normalize_relpath(remote_relpath)
        now = float(self._clock())
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO hydrate_records (
                    relpath, category, drive_file_id, remote_version, remote_relpath,
                    remote_md5, remote_size, remote_modified_time, plain_size, plain_sha256,
                    encrypted, key_id, supersedes_json, state, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(relpath) DO UPDATE SET
                    category = excluded.category,
                    drive_file_id = excluded.drive_file_id,
                    remote_version = excluded.remote_version,
                    remote_relpath = excluded.remote_relpath,
                    remote_md5 = excluded.remote_md5,
                    remote_size = excluded.remote_size,
                    remote_modified_time = excluded.remote_modified_time,
                    plain_size = excluded.plain_size,
                    plain_sha256 = excluded.plain_sha256,
                    encrypted = excluded.encrypted,
                    key_id = excluded.key_id,
                    supersedes_json = excluded.supersedes_json,
                    state = excluded.state,
                    updated_at = excluded.updated_at
                """,
                (
                    norm,
                    category,
                    drive_file_id,
                    remote_version,
                    r_rel,
                    remote_md5.lower() if remote_md5 else None,
                    int(remote_size) if remote_size is not None else None,
                    remote_modified_time,
                    int(plain_size),
                    plain_sha256.lower() if plain_sha256 else None,
                    1 if encrypted else 0,
                    key_id,
                    supersedes_json,
                    state,
                    now,
                ),
            )
            self._conn.commit()

    def commit_hydrate_and_baseline(
        self,
        *,
        relpath: str,
        category: str,
        drive_file_id: str,
        local_md5: str,
        local_size: int,
        local_mtime_ns: int,
        remote_relpath: str,
        remote_md5: str,
        remote_size: int,
        remote_version: str | None,
        remote_modified_time: str | None,
        plain_sha256: str | None,
        encrypted: bool,
        key_id: str | None,
        supersedes_json: str | None,
    ) -> None:
        """Atomically commit both ``file_baselines`` and ``hydrate_records='committed'`` in one transaction."""
        norm = normalize_relpath(relpath)
        r_rel = normalize_relpath(remote_relpath)
        l_md5 = local_md5.lower()
        r_md5 = remote_md5.lower()
        now = float(self._clock())
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO file_baselines (
                    relpath, category, drive_file_id, md5, size,
                    local_md5, local_size, remote_relpath, remote_md5, remote_size,
                    remote_version, remote_modified_time, local_mtime_ns,
                    encrypted, key_id, supersedes_json, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(relpath) DO UPDATE SET
                    category = excluded.category,
                    drive_file_id = excluded.drive_file_id,
                    md5 = excluded.md5,
                    size = excluded.size,
                    local_md5 = excluded.local_md5,
                    local_size = excluded.local_size,
                    remote_relpath = excluded.remote_relpath,
                    remote_md5 = excluded.remote_md5,
                    remote_size = excluded.remote_size,
                    remote_version = excluded.remote_version,
                    remote_modified_time = excluded.remote_modified_time,
                    local_mtime_ns = excluded.local_mtime_ns,
                    encrypted = excluded.encrypted,
                    key_id = excluded.key_id,
                    supersedes_json = excluded.supersedes_json,
                    updated_at = excluded.updated_at
                """,
                (
                    norm,
                    category,
                    drive_file_id,
                    l_md5,
                    int(local_size),
                    l_md5,
                    int(local_size),
                    r_rel,
                    r_md5,
                    int(remote_size),
                    remote_version,
                    remote_modified_time,
                    int(local_mtime_ns),
                    1 if encrypted else 0,
                    key_id,
                    supersedes_json,
                    now,
                ),
            )
            self._conn.execute(
                """
                INSERT INTO hydrate_records (
                    relpath, category, drive_file_id, remote_version, remote_relpath,
                    remote_md5, remote_size, remote_modified_time, plain_size, plain_sha256,
                    encrypted, key_id, supersedes_json, state, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'committed', ?)
                ON CONFLICT(relpath) DO UPDATE SET
                    category = excluded.category,
                    drive_file_id = excluded.drive_file_id,
                    remote_version = excluded.remote_version,
                    remote_relpath = excluded.remote_relpath,
                    remote_md5 = excluded.remote_md5,
                    remote_size = excluded.remote_size,
                    remote_modified_time = excluded.remote_modified_time,
                    plain_size = excluded.plain_size,
                    plain_sha256 = excluded.plain_sha256,
                    encrypted = excluded.encrypted,
                    key_id = excluded.key_id,
                    supersedes_json = excluded.supersedes_json,
                    state = 'committed',
                    updated_at = excluded.updated_at
                """,
                (
                    norm,
                    category,
                    drive_file_id,
                    remote_version,
                    r_rel,
                    r_md5,
                    int(remote_size),
                    remote_modified_time,
                    int(local_size),
                    plain_sha256.lower() if plain_sha256 else None,
                    1 if encrypted else 0,
                    key_id,
                    supersedes_json,
                    now,
                ),
            )
            self._conn.commit()

    def list_incomplete_hydrate_records(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM hydrate_records WHERE state != 'committed' ORDER BY relpath ASC"
            ).fetchall()
            return [dict(r) for r in rows]

    def delete_hydrate_record(self, relpath: str) -> None:
        norm = normalize_relpath(relpath)
        with self._lock:
            self._conn.execute("DELETE FROM hydrate_records WHERE relpath = ?", (norm,))
            self._conn.commit()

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

    def has_pending_or_unconfirmed_job(self, relpath: str) -> bool:
        norm = normalize_relpath(relpath)
        states = (*ACTIVE_JOB_STATES, "failed", "paused_review")
        placeholders = ",".join("?" for _ in states)
        with self._lock:
            row = self._conn.execute(
                f"SELECT 1 FROM upload_jobs WHERE relpath = ? AND state IN ({placeholders}) LIMIT 1",
                (norm, *states),
            ).fetchone()
            return row is not None

    def pause_incompatible_jobs(
        self,
        *,
        expected_scope: str,
        enc_enabled: bool,
        active_key_id: str | None = None,
        policy_version: int = 0,
    ) -> dict[str, int]:
        """Pause unverified, foreign-scope, or policy-incompatible active jobs for manual review (§5.3)."""
        now = float(self._clock())
        placeholders = ",".join("?" for _ in ACTIVE_JOB_STATES)
        stats = {"paused_scope": 0, "paused_policy": 0}
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM upload_jobs WHERE state IN ({placeholders})",
                ACTIVE_JOB_STATES,
            ).fetchall()
            for row in rows:
                job_id = str(row["job_id"])
                op = str(row["op"])
                row_scope = row["scope"]
                if not row_scope or str(row_scope) != expected_scope:
                    self._conn.execute(
                        """
                        UPDATE upload_jobs
                        SET state = 'paused_review',
                            last_error = COALESCE(last_error, 'paused_scope_mismatch'),
                            updated_at = ?
                        WHERE job_id = ?
                        """,
                        (now, job_id),
                    )
                    stats["paused_scope"] += 1
                    continue
                if op == "delete_explicit":
                    continue
                is_enc = bool(row["encrypted"])
                if enc_enabled and not is_enc:
                    self._conn.execute(
                        """
                        UPDATE upload_jobs
                        SET state = 'paused_review',
                            last_error = 'paused_plaintext_job_under_encryption_policy',
                            updated_at = ?
                        WHERE job_id = ?
                        """,
                        (now, job_id),
                    )
                    stats["paused_policy"] += 1
                    continue
                if enc_enabled and is_enc and active_key_id:
                    row_kid = row["key_id"]
                    row_pv = row["policy_version"]
                    if (row_kid and str(row_kid) != active_key_id) or (
                        row_pv is not None and int(row_pv) != int(policy_version)
                    ):
                        self._conn.execute(
                            """
                            UPDATE upload_jobs
                            SET state = 'paused_review',
                                last_error = 'paused_policy_version_or_key_mismatch',
                                updated_at = ?
                            WHERE job_id = ?
                            """,
                            (now, job_id),
                        )
                        stats["paused_policy"] += 1
            self._conn.commit()
        return stats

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
        expected_remote_version: str | None = None,
        expected_remote_md5: str | None = None,
        app_props: dict[str, str] | None = None,
        snapshot_path: str | None = None,
        prompt_id: str | None = None,
        scope: str | None = None,
        policy_version: int | None = None,
        encrypted: bool = False,
        key_id: str | None = None,
        remote_relpath: str | None = None,
        plain_sha256: str | None = None,
        supersedes_json: str | None = None,
    ) -> tuple[str, bool, list[str]]:
        """Atomically enqueue an upload/delete job.

        Returns ``(job_id, created_or_updated, obsolete_staging_paths)``.
        """
        norm = normalize_relpath(relpath)
        validated_props = validate_app_properties(app_props)
        app_props_json = json.dumps(validated_props, separators=(",", ":"), sort_keys=True) if validated_props else None
        norm_md5 = local_md5.lower()
        resolved_scope = scope if scope is not None else self._default_scope
        resolved_pv = int(policy_version) if policy_version is not None else self._default_policy_version
        r_rel = normalize_relpath(remote_relpath) if remote_relpath else (None if encrypted else norm)
        exp_r_md5 = (expected_remote_md5 or expected_md5)
        exp_r_md5_norm = exp_r_md5.lower() if isinstance(exp_r_md5, str) and exp_r_md5 else None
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
                # If an in-flight (id_allocated/staged/uploading/verifying) job already matches exact content, dedup.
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
                    old_staged = target.get("staged_cipher_path")
                    if old_staged:
                        obsolete_snapshots.append(str(old_staged))
                    self._conn.execute(
                        """
                        UPDATE upload_jobs
                        SET local_mtime_ns = ?, local_size = ?, local_md5 = ?,
                            expected_file_id = ?, expected_md5 = ?,
                            expected_remote_version = ?, expected_remote_md5 = ?,
                            app_props_json = ?, snapshot_path = ?, prompt_id = ?,
                            scope = ?, policy_version = ?, encrypted = ?, key_id = ?,
                            remote_relpath = ?, staged_cipher_path = NULL,
                            cipher_md5 = NULL, cipher_size = NULL,
                            plain_sha256 = ?, supersedes_json = ?,
                            attempts = 0, next_retry_at = 0, last_error = NULL, updated_at = ?
                        WHERE job_id = ?
                        """,
                        (
                            int(local_mtime_ns),
                            int(local_size),
                            norm_md5,
                            expected_file_id,
                            expected_md5.lower() if expected_md5 else None,
                            expected_remote_version,
                            exp_r_md5_norm,
                            app_props_json,
                            snapshot_path,
                            prompt_id,
                            resolved_scope,
                            resolved_pv,
                            1 if encrypted else 0,
                            key_id,
                            r_rel,
                            plain_sha256.lower() if plain_sha256 else None,
                            supersedes_json,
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
                        if row.get("staged_cipher_path"):
                            obsolete_snapshots.append(str(row["staged_cipher_path"]))
                        self._conn.execute("DELETE FROM upload_jobs WHERE job_id = ?", (row["job_id"],))

            job_id = uuid.uuid4().hex
            self._conn.execute(
                """
                INSERT INTO upload_jobs (
                    job_id, relpath, category, op, local_mtime_ns, local_size, local_md5,
                    expected_file_id, expected_md5, expected_remote_version, expected_remote_md5,
                    pregen_file_id, upload_session_uri, confirmed_offset,
                    app_props_json, snapshot_path, prompt_id,
                    scope, policy_version, encrypted, key_id, remote_relpath,
                    staged_cipher_path, cipher_md5, cipher_size, plain_sha256, supersedes_json,
                    state, attempts, next_retry_at, last_error, drive_file_id,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, 0, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL, ?, ?, 'pending', 0, 0, NULL, NULL, ?, ?)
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
                    expected_remote_version,
                    exp_r_md5_norm,
                    app_props_json,
                    snapshot_path,
                    prompt_id,
                    resolved_scope,
                    resolved_pv,
                    1 if encrypted else 0,
                    key_id,
                    r_rel,
                    plain_sha256.lower() if plain_sha256 else None,
                    supersedes_json,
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

    def mark_job_staged(
        self,
        job_id: str,
        *,
        staged_cipher_path: str,
        cipher_md5: str,
        cipher_size: int,
        plain_sha256: str,
        remote_relpath: str,
        key_id: str | None = None,
        supersedes_json: str | None = None,
    ) -> None:
        """Persist encrypted staging metadata BEFORE the first network write (§5.3)."""
        now = float(self._clock())
        with self._lock:
            self._conn.execute(
                """
                UPDATE upload_jobs
                SET staged_cipher_path = ?,
                    cipher_md5 = ?,
                    cipher_size = ?,
                    plain_sha256 = ?,
                    remote_relpath = ?,
                    key_id = COALESCE(?, key_id),
                    supersedes_json = COALESCE(?, supersedes_json),
                    state = 'staged',
                    updated_at = ?
                WHERE job_id = ?
                """,
                (
                    str(staged_cipher_path),
                    cipher_md5.lower(),
                    int(cipher_size),
                    plain_sha256.lower(),
                    normalize_relpath(remote_relpath),
                    key_id,
                    supersedes_json,
                    now,
                    job_id,
                ),
            )
            self._conn.commit()

    def reset_job_staging_and_session(self, job_id: str, *, new_state: str = "id_allocated") -> None:
        """Invalidate both resumable session URI/offset and staged ciphertext metadata (§5.3)."""
        now = float(self._clock())
        with self._lock:
            self._conn.execute(
                """
                UPDATE upload_jobs
                SET upload_session_uri = NULL,
                    confirmed_offset = 0,
                    staged_cipher_path = NULL,
                    cipher_md5 = NULL,
                    cipher_size = NULL,
                    state = ?,
                    updated_at = ?
                WHERE job_id = ?
                """,
                (new_state, now, job_id),
            )
            self._conn.commit()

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
        local_md5: str | None = None,
        local_size: int | None = None,
        remote_relpath: str | None = None,
        remote_md5: str | None = None,
        remote_size: int | None = None,
        remote_version: str | None = None,
        encrypted: bool | None = None,
        key_id: str | None = None,
        plain_sha256: str | None = None,
        supersedes_json: str | None = None,
    ) -> None:
        now = float(self._clock())
        with self._lock:
            job = self._conn.execute("SELECT * FROM upload_jobs WHERE job_id = ?", (job_id,)).fetchone()
            if job is None:
                return
            relpath = str(job["relpath"])
            category = str(job["category"])
            prompt_id = job["prompt_id"]
            is_enc = bool(job["encrypted"]) if encrypted is None else bool(encrypted)
            resolved_kid = key_id if key_id is not None else job["key_id"]
            resolved_plain_sha = plain_sha256 if plain_sha256 is not None else job["plain_sha256"]
            resolved_sup = supersedes_json if supersedes_json is not None else job["supersedes_json"]
            l_md5 = (local_md5 if local_md5 is not None else md5).lower()
            l_size = int(local_size if local_size is not None else size)
            r_md5 = (remote_md5 if remote_md5 is not None else (job["cipher_md5"] if is_enc and job["cipher_md5"] else l_md5)).lower()
            r_size = int(
                remote_size
                if remote_size is not None
                else (job["cipher_size"] if is_enc and job["cipher_size"] is not None else l_size)
            )
            target_rel = normalize_relpath(baseline_relpath or relpath)
            r_rel = normalize_relpath(
                remote_relpath or (str(job["remote_relpath"]) if job["remote_relpath"] else target_rel)
            )
            self._conn.execute(
                """
                UPDATE upload_jobs
                SET state = 'completed', drive_file_id = ?, upload_session_uri = NULL,
                    staged_cipher_path = NULL, last_error = NULL, next_retry_at = 0, updated_at = ?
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
                self._conn.execute(
                    """
                    INSERT INTO file_baselines (
                        relpath, category, drive_file_id, md5, size,
                        local_md5, local_size, remote_relpath, remote_md5, remote_size,
                        remote_version, remote_modified_time, local_mtime_ns,
                        encrypted, key_id, supersedes_json, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(relpath) DO UPDATE SET
                        category = excluded.category,
                        drive_file_id = excluded.drive_file_id,
                        md5 = excluded.md5,
                        size = excluded.size,
                        local_md5 = excluded.local_md5,
                        local_size = excluded.local_size,
                        remote_relpath = excluded.remote_relpath,
                        remote_md5 = excluded.remote_md5,
                        remote_size = excluded.remote_size,
                        remote_version = excluded.remote_version,
                        remote_modified_time = excluded.remote_modified_time,
                        local_mtime_ns = excluded.local_mtime_ns,
                        encrypted = excluded.encrypted,
                        key_id = excluded.key_id,
                        supersedes_json = excluded.supersedes_json,
                        updated_at = excluded.updated_at
                    """,
                    (
                        target_rel,
                        category,
                        drive_file_id,
                        l_md5,
                        l_size,
                        l_md5,
                        l_size,
                        r_rel,
                        r_md5,
                        r_size,
                        remote_version,
                        remote_modified_time,
                        int(local_mtime_ns),
                        1 if is_enc else 0,
                        resolved_kid,
                        resolved_sup,
                        now,
                    ),
                )
            if record_completion and drive_file_id:
                comp_rel = target_rel
                self._conn.execute(
                    """
                    INSERT OR IGNORE INTO completed_uploads (
                        job_id, lease_id, relpath, relpath_hash, category,
                        drive_file_id, md5, size, prompt_id,
                        encrypted, key_id, remote_relpath, plain_sha256, uploaded_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        job_id,
                        str(lease_id or ""),
                        comp_rel,
                        relpath_short_hash(comp_rel),
                        category,
                        drive_file_id,
                        l_md5,
                        l_size,
                        prompt_id,
                        1 if is_enc else 0,
                        resolved_kid,
                        r_rel,
                        resolved_plain_sha,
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
                    new_state = (
                        "staged"
                        if row["staged_cipher_path"]
                        else ("id_allocated" if row["pregen_file_id"] else "pending")
                    )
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

    def list_incomplete_jobs(self, *, skip_categories: tuple[str, ...] = ()) -> list[dict[str, Any]]:
        placeholders = ",".join("?" for _ in INCOMPLETE_RECOVERY_STATES)
        params: list[Any] = list(INCOMPLETE_RECOVERY_STATES)
        clauses = [f"state IN ({placeholders})"]
        if skip_categories:
            cat_ph = ",".join("?" for _ in skip_categories)
            clauses.append(f"category NOT IN ({cat_ph})")
            params.extend(skip_categories)
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM upload_jobs WHERE {' AND '.join(clauses)} ORDER BY created_at ASC",
                params,
            ).fetchall()
            return [dict(r) for r in rows]

    def list_due_jobs(
        self,
        now: float,
        *,
        ignore_backoff: bool = False,
        include_failed_for_retry: bool = False,
        target_relpath: str | None = None,
        skip_categories: tuple[str, ...] = (),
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
        if skip_categories:
            cat_ph = ",".join("?" for _ in skip_categories)
            clauses.append(f"category NOT IN ({cat_ph})")
            params.extend(skip_categories)
        sql = f"SELECT * FROM upload_jobs WHERE {' AND '.join(clauses)} ORDER BY created_at ASC"
        with self._lock:
            rows = [dict(r) for r in self._conn.execute(sql, params).fetchall()]
        rows.sort(key=lambda r: (CATEGORY_PRIORITY.get(str(r["category"]), 99), float(r["created_at"])))
        return rows

    def list_referenced_snapshots(self) -> set[str]:
        states = (*ACTIVE_JOB_STATES, "failed", "paused_review")
        placeholders = ",".join("?" for _ in states)
        with self._lock:
            rows = self._conn.execute(
                f"SELECT snapshot_path FROM upload_jobs WHERE snapshot_path IS NOT NULL AND state IN ({placeholders})",
                states,
            ).fetchall()
            return {str(r["snapshot_path"]) for r in rows if r["snapshot_path"]}

    def list_referenced_staged_ciphers(self) -> set[str]:
        states = (*ACTIVE_JOB_STATES, "failed", "paused_review")
        placeholders = ",".join("?" for _ in states)
        with self._lock:
            rows = self._conn.execute(
                f"SELECT staged_cipher_path FROM upload_jobs WHERE staged_cipher_path IS NOT NULL AND state IN ({placeholders})",
                states,
            ).fetchall()
            return {str(r["staged_cipher_path"]) for r in rows if r["staged_cipher_path"]}

    def get_counts(
        self,
        *,
        relpath: str | None = None,
        skip_categories: tuple[str, ...] = (),
    ) -> dict[str, int]:
        clauses: list[str] = []
        params: list[Any] = []
        if relpath is not None:
            clauses.append("relpath = ?")
            params.append(normalize_relpath(relpath))
        if skip_categories:
            cat_ph = ",".join("?" for _ in skip_categories)
            clauses.append(f"category NOT IN ({cat_ph})")
            params.extend(skip_categories)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock:
            rows = self._conn.execute(
                f"SELECT state, COUNT(*) AS cnt FROM upload_jobs{where} GROUP BY state",
                params,
            ).fetchall()
        by_state = {str(r["state"]): int(r["cnt"]) for r in rows}
        return {
            "uploads_queued": by_state.get("pending", 0) + by_state.get("id_allocated", 0) + by_state.get("staged", 0),
            "uploads_in_progress": by_state.get("uploading", 0) + by_state.get("verifying", 0),
            "errored_files": by_state.get("failed", 0),
            "paused_review": by_state.get("paused_review", 0),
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
                       drive_file_id, md5, size, prompt_id,
                       encrypted, key_id, remote_relpath, plain_sha256, uploaded_at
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
                       drive_file_id, md5, size, prompt_id,
                       encrypted, key_id, remote_relpath, plain_sha256, uploaded_at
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
                rel = normalize_relpath(str(item["relpath"]))
                r_rel = normalize_relpath(str(item.get("remote_relpath") or rel))
                is_enc = bool(item.get("encrypted"))
                p_size = int(item["plain_size"]) if item.get("plain_size") is not None else int(item.get("size") or 0)
                r_size = int(item["remote_size"]) if item.get("remote_size") is not None else int(item.get("size") or p_size)
                sup_raw = item.get("supersedes_json")
                if sup_raw is None and isinstance(item.get("supersedes"), dict):
                    sup_raw = json.dumps(item["supersedes"], separators=(",", ":"), sort_keys=True)
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO input_backfill_queue (
                        relpath, drive_file_id, md5, size,
                        remote_version, remote_relpath, plain_size, plain_sha256,
                        remote_size, remote_modified_time, encrypted, key_id,
                        supersedes_json, state, sort_order, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?)
                    """,
                    (
                        rel,
                        str(item["id"]),
                        str(item.get("md5Checksum") or item.get("remote_md5") or "").lower() or None,
                        p_size,
                        item.get("remote_version") or _canonical_remote_version(item),
                        r_rel,
                        p_size,
                        str(item.get("plain_sha256") or "").lower() or None,
                        r_size,
                        item.get("modifiedTime") or item.get("remote_modified_time"),
                        1 if is_enc else 0,
                        item.get("key_id"),
                        sup_raw,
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
            trash_legacy = bool(body.get("trash_legacy", False))
            try:
                result = daemon.explicit_delete(
                    category=category.strip(),
                    relpath=relpath,
                    trash_legacy=trash_legacy,
                )
            except DriveConflictError as exc:
                self._send_json(409, {"error": str(exc)})
                return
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
        self.enc_staging_dir = self.root / "enc-staging"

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
        self.encryption_policy: dict[str, Any] | None = (
            dict(encryption_policy) if isinstance(encryption_policy, dict) else None
        )
        self.key_store: SyncEncryptionKeyStore | None = key_store
        self._validate_encryption_policy_init()

        self._proc_root = Path(proc_root)
        self._clock = clock
        self._monotonic = monotonic
        self._sleeper = sleeper
        self._disk_usage_fn = disk_usage_fn

        self.store = SyncQueueStore(
            self.root / "sync-queue.db",
            clock=clock,
            default_scope=self._scope_id,
            default_policy_version=self._policy_version,
        )
        self._verify_and_record_queue_scope()
        self.store.pause_incompatible_jobs(
            expected_scope=self._scope_id,
            enc_enabled=self._enc_enabled,
            active_key_id=self._active_key_id,
            policy_version=self._policy_version,
        )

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
        saved_hydrate_state = self.store.get_meta("hydrate_state")
        if isinstance(saved_hydrate_state, dict) and "completed" in saved_hydrate_state:
            self._hydrate_completed: bool | None = bool(saved_hydrate_state.get("completed"))
        else:
            self._hydrate_completed = None
        self._hydrate_issues: list[dict[str, Any]] = []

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

    # ------------------------------------------------------------------
    # Encryption Policy, Scope & Key Helpers (§2.2, §4.2, §5.2 - §5.4)
    # ------------------------------------------------------------------

    def _validate_encryption_policy_init(self) -> None:
        pol = self.encryption_policy
        if pol is None:
            return
        proto = pol.get("protocol_version")
        if proto is not None and proto != _DRIVE_ENC_PROTOCOL_VERSION:
            raise DriveSecurityError(f"Unsupported drive encryption protocol_version: {proto!r}")
        if pol.get("native_drive_subdir") and str(pol["native_drive_subdir"]) != self.subdir:
            raise DriveSecurityError(
                f"Drive encryption policy subdir mismatch: policy={pol['native_drive_subdir']!r}, client={self.subdir!r}"
            )
        if pol.get("enabled") is True:
            in_pol = pol.get("input_sync_policy")
            if not isinstance(in_pol, str) or in_pol not in VALID_INPUT_SYNC_POLICIES:
                raise DriveSecurityError(
                    f"Unknown or missing input_sync_policy under enabled encryption: {in_pol!r}"
                )
            active_kid = pol.get("active_key_id")
            if not isinstance(active_kid, str) or not _DRIVE_ENC_HEX32.fullmatch(active_kid):
                raise DriveSecurityError("Enabled encryption policy missing valid active_key_id")
            if self.key_store is None or self.key_store.get_key(active_kid) is None:
                raise DriveSecurityError(
                    "Drive encryption policy requires active master key via --drive-keys-fd; refusing plaintext fallback"
                )
        if pol.get("requires_key_delivery") is True:
            if self.key_store is None or not self.key_store.key_ids:
                raise DriveSecurityError(
                    "Drive encryption policy requires confidential keys via --drive-keys-fd; refusing plaintext fallback"
                )
            for req_kid in pol.get("required_key_ids") or ():
                if self.key_store.get_key(str(req_kid)) is None:
                    raise DriveSecurityError(
                        f"Missing required decryption key {req_kid} in --drive-keys-fd bundle; refusing plaintext fallback"
                    )

    @property
    def _enc_enabled(self) -> bool:
        return bool(self.encryption_policy and self.encryption_policy.get("enabled") is True)

    @property
    def _enc_ever_enabled(self) -> bool:
        return bool(
            self.encryption_policy
            and (
                self.encryption_policy.get("enabled") is True
                or self.encryption_policy.get("ever_enabled") is True
                or self.encryption_policy.get("requires_key_delivery") is True
            )
        )

    @property
    def _input_sync_policy(self) -> str:
        if self._enc_enabled:
            assert self.encryption_policy is not None
            return str(self.encryption_policy["input_sync_policy"])
        return "plaintext"

    @property
    def _is_ephemeral_input(self) -> bool:
        return self._enc_enabled and self._input_sync_policy == "ephemeral"

    @property
    def _skip_categories(self) -> tuple[str, ...]:
        return ("input",) if self._is_ephemeral_input else ()

    @property
    def _scope_digest(self) -> str | None:
        if self.encryption_policy and isinstance(self.encryption_policy.get("scope_digest"), str):
            val = self.encryption_policy["scope_digest"].strip()
            if val:
                return val
        return None

    @property
    def _scope_id(self) -> str:
        if self._scope_digest:
            return self._scope_digest
        return f"plain:{self.client.owner_folder_id}:{self.subdir}"

    @property
    def _policy_version(self) -> int:
        if self.encryption_policy and self.encryption_policy.get("policy_version") is not None:
            return int(self.encryption_policy["policy_version"])
        return 0

    @property
    def _active_key_id(self) -> str | None:
        if self.encryption_policy and isinstance(self.encryption_policy.get("active_key_id"), str):
            kid = self.encryption_policy["active_key_id"].strip()
            if _DRIVE_ENC_HEX32.fullmatch(kid):
                return kid
        return None

    def _active_key_pair(self) -> tuple[str, bytes]:
        kid = self._active_key_id
        if not kid or self.key_store is None:
            raise DriveSecurityError("Active encryption key unavailable in key_store; refusing plaintext fallback")
        mk = self.key_store.get_key(kid)
        if mk is None:
            raise DriveSecurityError(f"Active encryption key {kid} missing from key_store; refusing plaintext fallback")
        return kid, mk

    def _keyring_map(self) -> dict[str, bytes]:
        if self.key_store is None:
            return {}
        out: dict[str, bytes] = {}
        for kid in self.key_store.key_ids:
            mk = self.key_store.get_key(kid)
            if mk is not None:
                out[kid] = mk
        return out

    def _ensure_enc_staging_dir(self) -> Path:
        if self.enc_staging_dir.is_symlink():
            raise DriveSecurityError("Encrypted staging directory must not be a symlink")
        self.enc_staging_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        try:
            os.chmod(self.enc_staging_dir, 0o700)
        except OSError:
            pass
        return self.enc_staging_dir

    def _verify_and_record_queue_scope(self) -> None:
        """Fail-closed check ensuring sync-queue.db belongs to the active Drive scope (§5.2)."""
        current = {
            "owner_folder_id": self.client.owner_folder_id,
            "subdir": self.subdir,
            "scope_digest": self._scope_digest,
        }
        saved = self.store.get_meta("queue_scope")
        if isinstance(saved, dict):
            if saved.get("owner_folder_id") and saved.get("owner_folder_id") != current["owner_folder_id"]:
                raise DriveSecurityError("sync-queue.db belongs to a different Drive owner_folder_id")
            if saved.get("subdir") and saved.get("subdir") != current["subdir"]:
                raise DriveSecurityError("sync-queue.db belongs to a different native_drive_subdir")
            if saved.get("scope_digest") and current["scope_digest"] and saved["scope_digest"] != current["scope_digest"]:
                raise DriveSecurityError("sync-queue.db belongs to a different encryption scope_digest")
            # Upgrade stored scope_digest if transitioning from plaintext to encryption on same owner+subdir.
            if current["scope_digest"] and not saved.get("scope_digest"):
                self.store.set_meta("queue_scope", current)
        else:
            self.store.set_meta("queue_scope", current)

    def _should_encrypt_upload(self, baseline: dict[str, Any] | None) -> bool:
        """Determine whether an upload must be encrypted per §2.2 & §5.4."""
        if self._enc_enabled:
            return True
        # Encryption disabled after previously enabled: existing encrypted objects stay encrypted!
        if baseline is not None and bool(baseline.get("encrypted")):
            return True
        return False

    def _build_remote_enc_relpath(self, container_cat: str) -> str:
        dc = _load_drive_crypto()
        enc_dir = dc.CATEGORY_ENC_DIRS[container_cat]
        fname = dc.generate_encrypted_filename()
        if container_cat == "output":
            month = datetime.fromtimestamp(float(self._clock()), tz=timezone.utc).strftime("%Y-%m")
            return f"{enc_dir}/{month}/{fname}"
        return f"{enc_dir}/{fname}"

    def _build_supersedes_dict(
        self,
        *,
        container_cat: str,
        cat_relpath: str,
        plain_meta: dict[str, Any],
        plain_sha256: str | None = None,
    ) -> dict[str, Any]:
        rec: dict[str, Any] = {
            "category": container_cat,
            "relpath": cat_relpath,
            "file_id": str(plain_meta["id"]),
            "remote_version": _canonical_remote_version(plain_meta),
            "size": int(plain_meta.get("size") or 0),
        }
        if self._scope_digest:
            rec["scope_digest"] = self._scope_digest
        if plain_meta.get("version") not in (None, ""):
            rec["version"] = str(plain_meta["version"]).strip()
        if plain_meta.get("md5Checksum"):
            rec["md5"] = str(plain_meta["md5Checksum"]).strip().lower()
        if plain_meta.get("modifiedTime"):
            rec["modified_time"] = str(plain_meta["modifiedTime"]).strip()
        if plain_sha256:
            rec["plain_sha256"] = plain_sha256.lower()
        return rec

    def _verify_supersedes_proof(
        self,
        enc: dict[str, Any],
        plain: dict[str, Any],
        plain_bytes_cache: dict[str, bytes],
    ) -> bool:
        """Strictly verify §5.4 supersedes proof (scope, category, relpath, ID, version/md5/size/hash)."""
        sup = enc.get("supersedes")
        if not isinstance(sup, dict):
            return False
        if sup.get("file_id") != str(plain.get("id") or ""):
            return False
        if sup.get("relpath") != enc.get("cat_relpath"):
            return False
        if sup.get("scope_digest") is not None and self._scope_digest is not None:
            if str(sup["scope_digest"]) != self._scope_digest:
                return False
        if sup.get("category") is not None and str(sup["category"]) != str(enc.get("container_cat") or ""):
            return False

        has_anchor = False
        if sup.get("version") is not None:
            has_anchor = True
            p_ver = plain.get("version")
            if p_ver in (None, "") or str(p_ver).strip() != str(sup["version"]).strip():
                return False
        if sup.get("md5") is not None:
            has_anchor = True
            p_md5 = str(plain.get("md5Checksum") or "").strip().lower()
            if not p_md5 or p_md5 != str(sup["md5"]).strip().lower():
                return False
        if sup.get("remote_version") is not None and str(sup["remote_version"]) != "unversioned":
            has_anchor = True
            if _canonical_remote_version(plain) != str(sup["remote_version"]):
                return False
        if sup.get("size") is not None:
            try:
                expected_sz = int(sup["size"])
                plain_sz = int(plain.get("size") or 0)
            except (TypeError, ValueError):
                return False
            if plain_sz != expected_sz:
                return False
        if sup.get("modified_time") is not None:
            has_anchor = True
            if str(plain.get("modifiedTime") or "").strip() != str(sup["modified_time"]).strip():
                return False

        if not has_anchor:
            sup_sha = sup.get("plain_sha256")
            if isinstance(sup_sha, str) and len(sup_sha) == 64:
                fid = str(plain["id"])
                raw = plain_bytes_cache.get(fid)
                if raw is None:
                    try:
                        raw = self.client.download_bytes(fid)
                    except DriveClientError:
                        return False
                    plain_bytes_cache[fid] = raw
                return hmac.compare_digest(hashlib.sha256(raw).hexdigest(), sup_sha.lower())
            return False

        return True

    def _read_encrypted_candidate_header(self, top_cat: str, item: dict[str, Any]) -> dict[str, Any]:
        """Fetch Range header, authenticate W/M/T, and validate category & appProperties (§2.3, §3.4)."""
        dc = _load_drive_crypto()
        fid = validate_file_id(str(item["id"]))
        phys_rel = normalize_relpath(str(item["relpath"]))
        parent_rel = posixpath.dirname(phys_rel)
        name = str(item.get("name") or posixpath.basename(phys_rel))
        props = item.get("appProperties") if isinstance(item.get("appProperties"), dict) else {}
        remote_size = int(item["size"]) if item.get("size") not in (None, "") else None

        prefix, range_total = self.client.download_range(fid, 0, dc.INITIAL_HEADER_READ_BYTES - 1)
        if remote_size is None and range_total is not None:
            remote_size = range_total
        elif remote_size is not None and range_total is not None and range_total != remote_size:
            raise DriveSecurityError(f"Encrypted object {fid} size mismatch between metadata and Range header")

        insp = dc.inspect_drive_candidate(
            name=name,
            parent_relpath=parent_rel,
            app_properties=props,
            prefix_bytes=prefix,
        )
        if insp.status != "v1_candidate" or insp.header is None:
            raise DriveSecurityError(
                f"Isolated encrypted candidate {fid} ({insp.status}): {insp.reason or 'invalid container'}"
            )
        header = insp.header
        if header.data_offset > len(prefix):
            extra, extra_total = self.client.download_range(fid, len(prefix), header.data_offset - 1)
            if remote_size is not None and extra_total is not None and extra_total != remote_size:
                raise DriveSecurityError(f"Encrypted object {fid} changed during header read")
            prefix = prefix + extra

        keyring = self._keyring_map()
        try:
            opened = dc.open_header(prefix, keyring, total_file_size=remote_size)
            dc.verify_app_properties(opened, props)
        except dc.DriveCryptoError as exc:
            raise DriveSecurityError(f"Encrypted header verification failed for {fid}: {exc}") from exc

        # Validate category matches physical managed directory / top-level root.
        expected_dir_cat: str | None = None
        for ns, mapped_cat in RESERVED_ENC_DIR_TO_CAT.items():
            if parent_rel == ns or parent_rel.startswith(ns + "/"):
                expected_dir_cat = mapped_cat
                break
        if expected_dir_cat is not None and opened.metadata.cat != expected_dir_cat:
            raise DriveSecurityError(
                f"Encrypted object {fid} category {opened.metadata.cat!r} mismatches managed dir {parent_rel!r}"
            )
        logical_rel = opened.metadata.workspace_relpath
        if category_of_relpath(logical_rel) != top_cat:
            raise DriveSecurityError(
                f"Encrypted object {fid} logical path {logical_rel!r} escapes top-level category {top_cat!r}"
            )

        raw_sup = opened.metadata.raw.get("supersedes")
        sup_dict = dict(raw_sup) if isinstance(raw_sup, dict) else None
        return {
            "id": fid,
            "relpath": logical_rel,
            "cat_relpath": opened.metadata.relpath,
            "container_cat": opened.metadata.cat,
            "remote_relpath": phys_rel,
            "name": name,
            "md5Checksum": str(item.get("md5Checksum") or "").lower() or None,
            "remote_md5": str(item.get("md5Checksum") or "").lower() or None,
            "size": opened.metadata.plain_size,
            "plain_size": opened.metadata.plain_size,
            "plain_sha256": opened.metadata.plain_sha256,
            "remote_size": remote_size if remote_size is not None else opened.expected_file_length,
            "version": item.get("version"),
            "remote_version": _canonical_remote_version(item),
            "modifiedTime": item.get("modifiedTime"),
            "appProperties": dict(props),
            "encrypted": True,
            "key_id": opened.header.key_id_hex,
            "supersedes": sup_dict,
            "supersedes_json": json.dumps(sup_dict, separators=(",", ":"), sort_keys=True) if sup_dict else None,
        }

    def _resolve_remote_category_items(
        self,
        top_cat: str,
        raw_items: list[dict[str, Any]],
        *,
        concurrency: int = HYDRATE_CONCURRENCY,
    ) -> list[dict[str, Any]]:
        """Discover plaintext & encrypted objects, authenticate headers, and merge per §5.4."""
        enc_raw: list[dict[str, Any]] = []
        plain_raw: list[dict[str, Any]] = []
        for item in raw_items:
            raw_rel = str(item.get("relpath") or "")
            if not raw_rel:
                continue
            try:
                phys_rel = normalize_relpath(raw_rel)
            except DriveClientError:
                continue
            item_copy = dict(item)
            item_copy["relpath"] = phys_rel
            if _looks_like_encrypted_item_meta(item_copy):
                # Reserved dir collision check: a file directly named `_enc` / `_enc_workflows`!
                if phys_rel in RESERVED_ENC_DIRS:
                    raise DriveConflictError(
                        f"Reserved managed directory name conflict with file at {phys_rel!r}",
                        status_code=409,
                    )
                enc_raw.append(item_copy)
            else:
                if is_ignored_relpath(phys_rel):
                    continue
                plain_raw.append(item_copy)

        # Pure plaintext fast path (zero cryptography dependency when no encrypted objects exist).
        if not enc_raw:
            deduped = self._dedup_remote_items(plain_raw)
            for d in deduped:
                d["remote_relpath"] = d["relpath"]
                d["remote_md5"] = str(d.get("md5Checksum") or "").lower() or None
                sz = int(d.get("size") or 0)
                d["plain_size"] = sz
                d["remote_size"] = sz
                d["remote_version"] = _canonical_remote_version(d)
                d["encrypted"] = False
                d["key_id"] = None
                d["supersedes"] = None
                d["supersedes_json"] = None
            return deduped

        if self.key_store is None or not self.key_store.key_ids:
            raise DriveSecurityError(
                f"Encrypted objects detected under {top_cat}/ without decryption keys; refusing plaintext fallback"
            )

        # Authenticate all encrypted container headers concurrently (bounded to <=4).
        enc_candidates: list[dict[str, Any]] = []
        workers = max(1, min(int(concurrency), HYDRATE_CONCURRENCY, len(enc_raw)))
        if workers == 1:
            for item in enc_raw:
                enc_candidates.append(self._read_encrypted_candidate_header(top_cat, item))
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = [pool.submit(self._read_encrypted_candidate_header, top_cat, item) for item in enc_raw]
                for fut in as_completed(futs):
                    enc_candidates.append(fut.result())

        # Group encrypted and plaintext candidates by logical workspace relpath.
        enc_by_rel: dict[str, list[dict[str, Any]]] = {}
        for ec in enc_candidates:
            enc_by_rel.setdefault(str(ec["relpath"]), []).append(ec)

        plain_by_rel: dict[str, list[dict[str, Any]]] = {}
        for pc in plain_raw:
            plain_by_rel.setdefault(str(pc["relpath"]), []).append(pc)

        all_logical_paths = sorted(set(enc_by_rel.keys()) | set(plain_by_rel.keys()))

        # Detect case / Unicode (NFC/NFD) logical path collisions (§3.3, §5.4).
        seen_canonical: dict[str, str] = {}
        for logical_rel in all_logical_paths:
            ckey = _canonical_collision_key(logical_rel)
            prev_rel = seen_canonical.get(ckey)
            if prev_rel is not None and prev_rel != logical_rel:
                raise DriveConflictError(
                    f"Case/Unicode logical path collision between {prev_rel!r} and {logical_rel!r}",
                    status_code=409,
                )
            seen_canonical[ckey] = logical_rel

        resolved: list[dict[str, Any]] = []
        plain_bytes_cache: dict[str, bytes] = {}
        for logical_rel in all_logical_paths:
            encs = enc_by_rel.get(logical_rel, [])
            plains = plain_by_rel.get(logical_rel, [])

            if not encs:
                plains.sort(key=lambda m: (str(m.get("modifiedTime") or ""), str(m.get("id") or "")), reverse=True)
                chosen = dict(plains[0])
                sz = int(chosen.get("size") or 0)
                chosen["remote_relpath"] = logical_rel
                chosen["remote_md5"] = str(chosen.get("md5Checksum") or "").lower() or None
                chosen["plain_size"] = sz
                chosen["remote_size"] = sz
                chosen["remote_version"] = _canonical_remote_version(chosen)
                chosen["encrypted"] = False
                chosen["key_id"] = None
                chosen["supersedes"] = None
                chosen["supersedes_json"] = None
                resolved.append(chosen)
                continue

            # Multiple encrypted objects claiming same logical path: only auto-merge if identical plaintext!
            if len(encs) > 1:
                digests = {(e["plain_sha256"], e["plain_size"]) for e in encs}
                if len(digests) > 1:
                    raise DriveConflictError(
                        f"Multiple conflicting encrypted objects for logical path {logical_rel!r}",
                        status_code=409,
                    )
                encs.sort(key=lambda m: (str(m.get("modifiedTime") or ""), str(m.get("id") or "")), reverse=True)
            chosen_enc = encs[0]

            if not plains:
                resolved.append(chosen_enc)
                continue

            # Both plaintext and encrypted exist at same logical path (§5.4 coexistence merge).
            if len(plains) > 1:
                raise DriveConflictError(
                    f"Multiple plaintext candidates coexist with ciphertext for {logical_rel!r}",
                    status_code=409,
                )
            plain = plains[0]
            sup_ok = self._verify_supersedes_proof(chosen_enc, plain, plain_bytes_cache)
            if not sup_ok:
                # Check byte-for-byte content equality.
                plain_sz = int(plain.get("size") or -1) if plain.get("size") not in (None, "") else -1
                content_equal = False
                if plain_sz == int(chosen_enc["plain_size"]):
                    fid = str(plain["id"])
                    raw_plain = plain_bytes_cache.get(fid)
                    if raw_plain is None:
                        raw_plain = self.client.download_bytes(fid)
                        plain_bytes_cache[fid] = raw_plain
                    if hmac.compare_digest(hashlib.sha256(raw_plain).hexdigest(), str(chosen_enc["plain_sha256"])):
                        content_equal = True
                if not content_equal:
                    raise DriveConflictError(
                        f"Unresolved plaintext/ciphertext coexistence conflict for {logical_rel!r}",
                        status_code=409,
                    )
            resolved.append(chosen_enc)

        return resolved

    def _reconcile_hydrate_records(self) -> int:
        """Complete baselines for files written before a mid-hydrate crash (§5.2, §5.3)."""
        reconciled = 0
        for rec in self.store.list_incomplete_hydrate_records():
            rel = str(rec["relpath"])
            try:
                target = _resolve_safe_local_path(self.workspace_subdir, rel)
            except DriveSecurityError:
                self.store.delete_hydrate_record(rel)
                continue
            if not target.is_file():
                self.store.delete_hydrate_record(rel)
                continue
            try:
                cur_md5, cur_sha, cur_size = _compute_file_hashes_and_size(target)
                st = target.stat()
            except OSError:
                self.store.delete_hydrate_record(rel)
                continue

            is_enc = bool(rec.get("encrypted"))
            expected_plain_size = int(rec.get("plain_size") or 0)
            expected_sha = str(rec.get("plain_sha256") or "").lower() or None
            expected_md5 = str(rec.get("remote_md5") or "").lower() or None
            matched = False
            if is_enc:
                if cur_size == expected_plain_size and expected_sha and hmac.compare_digest(cur_sha, expected_sha):
                    matched = True
            else:
                if cur_size == expected_plain_size and expected_md5 and hmac.compare_digest(cur_md5, expected_md5):
                    matched = True

            if matched:
                self.store.commit_hydrate_and_baseline(
                    relpath=rel,
                    category=str(rec["category"]),
                    drive_file_id=str(rec["drive_file_id"]),
                    local_md5=cur_md5,
                    local_size=cur_size,
                    local_mtime_ns=st.st_mtime_ns,
                    remote_relpath=str(rec["remote_relpath"]),
                    remote_md5=expected_md5 or cur_md5,
                    remote_size=int(rec["remote_size"]) if rec.get("remote_size") is not None else cur_size,
                    remote_version=rec.get("remote_version"),
                    remote_modified_time=rec.get("remote_modified_time"),
                    plain_sha256=cur_sha,
                    encrypted=is_enc,
                    key_id=rec.get("key_id"),
                    supersedes_json=rec.get("supersedes_json"),
                )
                if is_sqlite_file(target):
                    stamp = _sqlite_change_stamp(target)
                    if stamp is not None:
                        with self._state_lock:
                            self._sqlite_synced_stamps[rel] = stamp
                reconciled += 1
            else:
                self.store.delete_hydrate_record(rel)
        return reconciled

    def cleanup_ephemeral_inputs(self) -> dict[str, Any]:
        """Remove all local ``input/`` files for ephemeral sessions and verify directory is empty (§2.2)."""
        input_dir = self.workspace_subdir / "input"
        removed = 0
        if input_dir.is_symlink():
            raise DriveSecurityError("Workspace input directory must not be a symlink")
        if input_dir.is_dir():
            for entry in list(input_dir.iterdir()):
                if entry.is_symlink() or entry.is_file():
                    entry.unlink(missing_ok=True)
                    removed += 1
                elif entry.is_dir():
                    shutil.rmtree(entry)
                    removed += 1
        remaining = list(input_dir.iterdir()) if input_dir.is_dir() else []
        verified_empty = len(remaining) == 0
        if not verified_empty:
            raise DriveSecurityError(f"Failed to verify ephemeral input cleanup: {len(remaining)} entries remain")
        return {"cleaned": True, "removed": removed, "verified_empty": True}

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

    def _can_hydrate_input_file(
        self,
        file_size: int,
        *,
        current_input_bytes: int,
        temp_bytes: int = 0,
    ) -> tuple[bool, str | None]:
        size = max(0, int(file_size))
        temp_need = max(0, int(temp_bytes))
        if current_input_bytes + size > self.input_hydrate_max_bytes:
            return False, "disk_budget"
        try:
            du = self._disk_usage_fn(self.workspace_subdir)
            free_bytes = int(du.free)
        except OSError:
            return False, "disk_budget"
        if free_bytes < self.min_free_bytes or (free_bytes - size - temp_need) < self.min_free_bytes:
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
        is_enc = bool(item.get("encrypted"))
        remote_rel = normalize_relpath(str(item.get("remote_relpath") or rel))
        remote_md5 = str(item.get("remote_md5") or item.get("md5Checksum") or "").lower() or None
        remote_size = (
            int(item["remote_size"])
            if item.get("remote_size") is not None
            else (int(item["size"]) if item.get("size") is not None else None)
        )
        plain_size = (
            int(item["plain_size"])
            if item.get("plain_size") is not None
            else (int(item["size"]) if item.get("size") is not None else 0)
        )
        expected_plain_sha = str(item.get("plain_sha256") or "").lower() or None
        remote_version = item.get("remote_version") or _canonical_remote_version(item)
        key_id = item.get("key_id")
        sup_json = item.get("supersedes_json")
        if sup_json is None and isinstance(item.get("supersedes"), dict):
            sup_json = json.dumps(item["supersedes"], separators=(",", ":"), sort_keys=True)

        target = _resolve_safe_local_path(self.workspace_subdir, rel)

        # Never overwrite files with pending/unconfirmed local upload jobs (§5.2).
        if self.store.has_pending_or_unconfirmed_job(rel):
            return {"relpath": rel, "size": 0, "skipped": True, "reason": "pending_upload"}

        existing_baseline = self.store.get_baseline(rel)
        if target.is_file():
            cur_md5, cur_sha, cur_size = _compute_file_hashes_and_size(target)
            already_matches = False
            if is_enc:
                if expected_plain_sha and cur_size == plain_size and hmac.compare_digest(cur_sha, expected_plain_sha):
                    already_matches = True
            else:
                if remote_md5 and cur_md5 == remote_md5 and (remote_size is None or cur_size == remote_size):
                    already_matches = True

            if already_matches:
                st = target.stat()
                self.store.commit_hydrate_and_baseline(
                    relpath=rel,
                    category=category,
                    drive_file_id=fid,
                    local_md5=cur_md5,
                    local_size=cur_size,
                    local_mtime_ns=st.st_mtime_ns,
                    remote_relpath=remote_rel,
                    remote_md5=remote_md5 or cur_md5,
                    remote_size=remote_size if remote_size is not None else cur_size,
                    remote_version=remote_version,
                    remote_modified_time=item.get("modifiedTime"),
                    plain_sha256=cur_sha,
                    encrypted=is_enc,
                    key_id=key_id,
                    supersedes_json=sup_json,
                )
                if is_sqlite_file(target):
                    stamp = _sqlite_change_stamp(target)
                    if stamp is not None:
                        with self._state_lock:
                            self._sqlite_synced_stamps[rel] = stamp
                return {"relpath": rel, "size": cur_size, "skipped": True}

            # Protect locally modified files relative to their last committed baseline (§5.2).
            if existing_baseline is not None:
                base_l_md5 = str(existing_baseline.get("local_md5") or existing_baseline.get("md5") or "").lower()
                base_l_size = int(
                    existing_baseline["local_size"]
                    if existing_baseline.get("local_size") is not None
                    else existing_baseline["size"]
                )
                if base_l_md5 and (cur_md5 != base_l_md5 or cur_size != base_l_size):
                    return {"relpath": rel, "size": 0, "skipped": True, "reason": "local_modified"}

        # Persist hydrate record BEFORE writing target so crash between disk write & SQLite commit can reconcile (§5.2).
        self.store.upsert_hydrate_record(
            relpath=rel,
            category=category,
            drive_file_id=fid,
            remote_version=remote_version,
            remote_relpath=remote_rel,
            remote_md5=remote_md5,
            remote_size=remote_size,
            remote_modified_time=item.get("modifiedTime"),
            plain_size=plain_size,
            plain_sha256=expected_plain_sha,
            encrypted=is_enc,
            key_id=key_id,
            supersedes_json=sup_json,
            state="in_progress",
        )

        if is_enc:
            dc = _load_drive_crypto()
            keyring = self._keyring_map()
            if not keyring:
                raise DriveSecurityError(f"Missing decryption keys while hydrating encrypted file {fid}")
            staging_dir = self._ensure_enc_staging_dir()
            tmp_cipher = staging_dir / f"hydrate-{uuid.uuid4().hex}.cgsenc"
            try:
                dl = self.client.download_file(
                    fid,
                    tmp_cipher,
                    expected_md5=remote_md5,
                    expected_size=remote_size,
                )
                try:
                    os.chmod(tmp_cipher, 0o600)
                except OSError:
                    pass
                try:
                    opened = dc.decrypt_file(tmp_cipher, keyring, dst_path=target, allow_overwrite=True)
                except dc.DriveCryptoError as exc:
                    raise DriveSecurityError(f"Failed decrypting hydrated file {fid}: {exc}") from exc
                if opened.metadata.workspace_relpath != rel:
                    raise DriveSecurityError(
                        f"Hydrated container path mismatch for {fid}: expected {rel!r}, got {opened.metadata.workspace_relpath!r}"
                    )
                if key_id and opened.header.key_id_hex != key_id:
                    raise DriveSecurityError(
                        f"Hydrated container key_id mismatch for {fid}: expected {key_id}, got {opened.header.key_id_hex}"
                    )
                final_remote_md5 = str(dl["md5"]).lower()
                final_remote_size = int(dl["size"])
                final_key_id = opened.header.key_id_hex
                raw_sup = opened.metadata.raw.get("supersedes")
                final_sup_json = (
                    json.dumps(raw_sup, separators=(",", ":"), sort_keys=True)
                    if isinstance(raw_sup, dict)
                    else sup_json
                )
            finally:
                try:
                    tmp_cipher.unlink(missing_ok=True)
                except OSError:
                    pass

            local_md5, local_sha, local_size = _compute_file_hashes_and_size(target)
            st = target.stat()
            self.store.commit_hydrate_and_baseline(
                relpath=rel,
                category=category,
                drive_file_id=fid,
                local_md5=local_md5,
                local_size=local_size,
                local_mtime_ns=st.st_mtime_ns,
                remote_relpath=remote_rel,
                remote_md5=final_remote_md5,
                remote_size=final_remote_size,
                remote_version=remote_version,
                remote_modified_time=item.get("modifiedTime"),
                plain_sha256=local_sha,
                encrypted=True,
                key_id=final_key_id,
                supersedes_json=final_sup_json,
            )
            if is_sqlite_file(target):
                stamp = _sqlite_change_stamp(target)
                if stamp is not None:
                    with self._state_lock:
                        self._sqlite_synced_stamps[rel] = stamp
            return {"relpath": rel, "size": local_size, "skipped": False}

        dl = self.client.download_file(
            fid,
            target,
            expected_md5=remote_md5,
            expected_size=remote_size,
        )
        st = target.stat()
        dl_md5 = str(dl["md5"]).lower()
        dl_size = int(dl["size"])
        self.store.commit_hydrate_and_baseline(
            relpath=rel,
            category=category,
            drive_file_id=fid,
            local_md5=dl_md5,
            local_size=dl_size,
            local_mtime_ns=st.st_mtime_ns,
            remote_relpath=remote_rel,
            remote_md5=dl_md5,
            remote_size=dl_size,
            remote_version=remote_version,
            remote_modified_time=item.get("modifiedTime"),
            plain_sha256=None,
            encrypted=False,
            key_id=None,
            supersedes_json=None,
        )
        if is_sqlite_file(target):
            stamp = _sqlite_change_stamp(target)
            if stamp is not None:
                with self._state_lock:
                    self._sqlite_synced_stamps[rel] = stamp
        return {"relpath": rel, "size": dl_size, "skipped": False}

    def hydrate(self, *, concurrency: int = HYDRATE_CONCURRENCY) -> dict[str, Any]:
        """Run boot-time hydration before ComfyUI starts.

        1. Reconcile any interrupted hydrate records & incomplete upload jobs first (§5.2).
        2. ``user/`` & ``warmup/``: blocking full restore (encrypted + plaintext merge, excluding logs/WAL/temp).
        3. ``input/``: skipped completely under ``input_sync_policy=ephemeral``; otherwise newest-first
           bounded restore within plaintext boot byte/time budget and dual disk cap (including temp space);
           remaining files queued for low-priority background backfill.
        4. ``output/``: empty directory only (never downloads historical output bytes).
        """
        self.ensure_local_workspace()
        self._reconcile_hydrate_records()
        self.recover_incomplete_jobs()

        with self._state_lock:
            self._hydrate_completed = False
        self.store.set_meta(
            "hydrate_state",
            {
                "completed": False,
                "scope": self._scope_id,
                "policy_version": self._policy_version,
                "started_at": float(self._clock()),
            },
        )

        summary: dict[str, Any] = {
            "user_count": 0,
            "warmup_count": 0,
            "input_hydrated_count": 0,
            "input_hydrated_bytes": 0,
            "input_pending_backfill": 0,
            "input_paused_reason": None,
            "input_ephemeral": self._is_ephemeral_input,
        }

        # 1. Blocking restore of user/ and warmup/
        blocking_tasks: list[tuple[str, dict[str, Any]]] = []
        for cat in ("user", "warmup"):
            remote_items = self._resolve_remote_category_items(
                cat,
                self.client.list_folder(cat, recursive=True),
                concurrency=concurrency,
            )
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

        # 2. Bounded newest-first hydrate of input/ (skipped completely when ephemeral!)
        if self._is_ephemeral_input:
            self.store.replace_backfill_queue([])
            with self._state_lock:
                self._input_hydrate.update(
                    {
                        "boot_completed": True,
                        "ephemeral": True,
                        "total_remote": 0,
                        "hydrated_count": 0,
                        "hydrated_bytes": 0,
                        "pending_backfill": 0,
                        "paused_reason": "ephemeral",
                        "max_bytes": self.input_hydrate_max_bytes,
                        "min_free_bytes": self.min_free_bytes,
                    }
                )
                hydrate_snapshot = dict(self._input_hydrate)
            self.store.set_meta("input_hydrate", hydrate_snapshot)
            summary.update(
                {
                    "input_hydrated_count": 0,
                    "input_hydrated_bytes": 0,
                    "input_pending_backfill": 0,
                    "input_paused_reason": "ephemeral",
                }
            )
        else:
            remote_inputs = self._resolve_remote_category_items(
                "input",
                self.client.list_folder("input", recursive=True),
                concurrency=concurrency,
            )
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
                plain_sz = int(item.get("plain_size") if item.get("plain_size") is not None else (item.get("size") or 0))
                temp_sz = int(item.get("remote_size") or 0) if item.get("encrypted") else 0
                allowed, disk_reason = self._can_hydrate_input_file(
                    plain_sz,
                    current_input_bytes=current_input_bytes,
                    temp_bytes=temp_sz,
                )
                if not allowed:
                    paused_reason = disk_reason
                    remaining_for_backfill.extend(remote_inputs[idx:])
                    break
                if self._monotonic() >= boot_deadline:
                    remaining_for_backfill.extend(remote_inputs[idx:])
                    break
                if hydrated_count > 0 and (boot_bytes_downloaded + plain_sz) > self.input_hydrate_boot_bytes:
                    remaining_for_backfill.extend(remote_inputs[idx:])
                    break
                if plain_sz > self.input_hydrate_boot_bytes:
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
                        "ephemeral": False,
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

        with self._state_lock:
            self._hydrate_completed = True
        self.store.set_meta(
            "hydrate_state",
            {
                "completed": True,
                "scope": self._scope_id,
                "policy_version": self._policy_version,
                "completed_at": float(self._clock()),
            },
        )
        self._publish_status_file()
        return summary

    def backfill_one_input(self) -> bool:
        """Download one pending remote ``input/`` file at low priority under dual disk budget."""
        if self._is_ephemeral_input:
            return False
        with self._state_lock:
            if self._draining:
                return False
        counts = self.store.get_counts(skip_categories=self._skip_categories)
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
        is_enc = bool(item.get("encrypted"))
        plain_size = int(item["plain_size"] if item.get("plain_size") is not None else (item["size"] or 0))
        remote_size = int(item["remote_size"] if item.get("remote_size") is not None else plain_size)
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
        allowed, reason = self._can_hydrate_input_file(
            plain_size,
            current_input_bytes=current_bytes,
            temp_bytes=remote_size if is_enc else 0,
        )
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
            "remote_md5": item["md5"],
            "size": plain_size,
            "plain_size": plain_size,
            "remote_size": remote_size,
            "plain_sha256": item.get("plain_sha256"),
            "remote_relpath": item.get("remote_relpath") or rel,
            "remote_version": item.get("remote_version"),
            "modifiedTime": item["remote_modified_time"],
            "encrypted": is_enc,
            "key_id": item.get("key_id"),
            "supersedes_json": item.get("supersedes_json"),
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
        is_enc = bool(job.get("encrypted"))
        if is_enc:
            expected_md5 = str(job.get("cipher_md5") or "").lower()
            expected_size = int(job["cipher_size"]) if job.get("cipher_size") is not None else None
            if not expected_md5 or expected_size is None:
                return False
        else:
            expected_md5 = str(job["local_md5"]).lower()
            expected_size = int(job["local_size"])
        remote_md5 = str(meta.get("md5Checksum") or "").lower()
        if not remote_md5 or remote_md5 != expected_md5:
            return False
        if meta.get("size") is not None:
            try:
                if int(meta["size"]) != expected_size:
                    return False
            except (TypeError, ValueError):
                return False
        return True

    def _staged_cipher_intact(self, job: dict[str, Any]) -> bool:
        staged = job.get("staged_cipher_path")
        cipher_md5 = str(job.get("cipher_md5") or "").lower()
        cipher_size = job.get("cipher_size")
        if not staged or not cipher_md5 or cipher_size is None:
            return False
        p = Path(str(staged))
        if p.is_symlink() or not p.is_file():
            return False
        try:
            actual_md5, actual_size = compute_file_md5_and_size(p)
        except OSError:
            return False
        return actual_md5 == cipher_md5 and actual_size == int(cipher_size)

    def _complete_recovered_meta(self, job: dict[str, Any], meta: dict[str, Any]) -> None:
        job_id = str(job["job_id"])
        relpath = str(job["relpath"])
        is_enc = bool(job.get("encrypted"))
        parent_rel, expected_name = posixpath.split(relpath)
        remote_name = str(meta.get("name") or "")
        baseline_rel = relpath
        if not is_enc and remote_name and remote_name != expected_name and ".conflict-" in remote_name:
            baseline_rel = f"{parent_rel}/{remote_name}" if parent_rel else remote_name
            with self._state_lock:
                self._conflict_resolved[relpath] = (int(job["local_mtime_ns"]), str(job["local_md5"]).lower())
        remote_rel = str(job.get("remote_relpath") or baseline_rel)
        remote_md5 = str(meta.get("md5Checksum") or (job.get("cipher_md5") if is_enc else job["local_md5"]) or "")
        remote_size = int(
            meta.get("size")
            if meta.get("size") is not None
            else (job.get("cipher_size") if is_enc and job.get("cipher_size") is not None else job["local_size"])
        )
        self.store.mark_job_completed(
            job_id,
            drive_file_id=str(meta["id"]),
            md5=str(job["local_md5"]),
            size=int(job["local_size"]),
            remote_modified_time=meta.get("modifiedTime"),
            local_mtime_ns=int(job["local_mtime_ns"]),
            lease_id=self.lease_id,
            baseline_relpath=baseline_rel,
            local_md5=str(job["local_md5"]),
            local_size=int(job["local_size"]),
            remote_relpath=remote_rel,
            remote_md5=remote_md5,
            remote_size=remote_size,
            remote_version=_canonical_remote_version(meta),
            encrypted=is_enc,
            key_id=job.get("key_id"),
            plain_sha256=job.get("plain_sha256"),
            supersedes_json=job.get("supersedes_json"),
        )
        self._cleanup_snapshot(job.get("snapshot_path"))
        self._cleanup_snapshot(job.get("staged_cipher_path"))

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

    def _cleanup_orphan_staged_ciphers(self) -> None:
        if not self.enc_staging_dir.is_dir() or self.enc_staging_dir.is_symlink():
            return
        referenced = self.store.list_referenced_staged_ciphers()
        for entry in self.enc_staging_dir.iterdir():
            if entry.is_file() and not entry.is_symlink() and str(entry) not in referenced:
                try:
                    entry.unlink(missing_ok=True)
                except OSError:
                    pass

    def recover_incomplete_jobs(self) -> dict[str, int]:
        """Reconcile interrupted jobs (`id_allocated`, `staged`, `uploading`, `verifying`) before uploading.

        Guarantees zero duplicate uploads after a crash between remote commit and local SQLite commit,
        and safely invalidates stale upload sessions if encrypted staging files were lost (§5.3).
        """
        self.store.pause_incompatible_jobs(
            expected_scope=self._scope_id,
            enc_enabled=self._enc_enabled,
            active_key_id=self._active_key_id,
            policy_version=self._policy_version,
        )
        stats = {
            "checked": 0,
            "already_completed": 0,
            "resumed": 0,
            "reset_expired": 0,
            "reset_lost_staging": 0,
        }
        for job in self.store.list_incomplete_jobs(skip_categories=self._skip_categories):
            stats["checked"] += 1
            job_id = str(job["job_id"])
            op = str(job["op"])
            is_enc = bool(job.get("encrypted"))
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

            # For encrypted jobs, check staged ciphertext integrity BEFORE resuming any session (§5.3).
            if is_enc:
                staged_ok = self._staged_cipher_intact(job)
                if not staged_ok:
                    # Staging lost or corrupt: first check Drive by target ID in case upload already landed!
                    landed_meta: dict[str, Any] | None = None
                    if job.get("cipher_md5") and job.get("cipher_size") is not None:
                        for target_id in (expected_id if op == "upsert" else None, pregen_id):
                            if not target_id:
                                continue
                            try:
                                cand = self.client.get_file_metadata(str(target_id))
                            except DriveClientError:
                                cand = None
                            if self._meta_matches_job(cand, job):
                                landed_meta = cand
                                break
                    if landed_meta is not None:
                        self._complete_recovered_meta(job, landed_meta)
                        stats["already_completed"] += 1
                        continue
                    # Not landed: invalidate old session URI, offset, and staging so next run re-seals from 0!
                    if job.get("staged_cipher_path") or session_uri or int(job.get("confirmed_offset") or 0) > 0:
                        self._cleanup_snapshot(job.get("staged_cipher_path"))
                        self.store.reset_job_staging_and_session(
                            job_id,
                            new_state="id_allocated" if pregen_id else "pending",
                        )
                        stats["reset_lost_staging"] += 1
                    continue
                probe_total_size = int(job["cipher_size"])
            else:
                probe_total_size = local_size

            # 1. If a resumable session URI was persisted, probe server progress via 308/Range.
            if session_uri:
                try:
                    probe = self.client.probe_resumable_session(str(session_uri), probe_total_size)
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
                    self.store.reset_job_session(
                        job_id,
                        new_state="staged" if (is_enc and job.get("staged_cipher_path")) else ("id_allocated" if pregen_id else "pending"),
                    )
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
        self._cleanup_orphan_staged_ciphers()
        self._publish_status_file()
        return stats

    # ------------------------------------------------------------------
    # Workspace Scanner (Anti-Partial-Write + SQLite Snapshot)
    # ------------------------------------------------------------------

    def _prepare_enqueue_params(
        self,
        *,
        category: str,
        rel: str,
        op: str,
        baseline: dict[str, Any] | None,
        prompt_id: str | None = None,
    ) -> dict[str, Any]:
        """Compute encryption-aware job parameters (remote_relpath, appProperties, supersedes, expected version)."""
        encrypt_this = self._should_encrypt_upload(baseline)
        if not encrypt_this:
            expected_file_id = str(baseline["drive_file_id"]) if (op == "upsert" and baseline is not None) else None
            expected_md5 = (
                str(baseline.get("remote_md5") or baseline.get("md5") or "")
                if (op == "upsert" and baseline is not None)
                else None
            )
            expected_remote_version = (
                baseline.get("remote_version") if (op == "upsert" and baseline is not None) else None
            )
            app_props = None
            if category == "output":
                app_props = build_output_app_properties(
                    lease_id=self.lease_id,
                    relpath=rel,
                    prompt_id=prompt_id,
                    uploaded_at=self._clock(),
                )
            return {
                "encrypted": False,
                "key_id": None,
                "remote_relpath": rel,
                "expected_file_id": expected_file_id,
                "expected_md5": expected_md5,
                "expected_remote_md5": expected_md5,
                "expected_remote_version": expected_remote_version,
                "app_props": app_props,
                "supersedes_json": None,
            }

        dc = _load_drive_crypto()
        try:
            container_cat, cat_relpath = dc.classify_workspace_path(rel)
        except dc.FormatError as exc:
            raise DriveValidationError(f"Unsafe or reserved workspace path for encrypted upload: {exc}") from exc
        active_kid, _ = self._active_key_pair()
        app_props = dc.build_drive_app_properties(container_cat, active_kid)

        expected_file_id = None
        expected_remote_md5 = None
        expected_remote_version = None
        supersedes_json: str | None = None

        if op == "upload_new":
            remote_relpath = self._build_remote_enc_relpath(container_cat)
        elif baseline is not None and bool(baseline.get("encrypted")):
            # In-place PATCH of existing encrypted file; preserve supersedes across edits (§5.4).
            expected_file_id = str(baseline["drive_file_id"])
            expected_remote_md5 = str(baseline.get("remote_md5") or "").lower() or None
            expected_remote_version = baseline.get("remote_version")
            remote_relpath = str(baseline.get("remote_relpath") or "") or self._build_remote_enc_relpath(container_cat)
            supersedes_json = baseline.get("supersedes_json")
        elif baseline is not None and not bool(baseline.get("encrypted")):
            # Online first modification of a legacy plaintext file (§5.4):
            # Create a NEW encrypted object and record superseded legacy plaintext metadata.
            remote_relpath = self._build_remote_enc_relpath(container_cat)
            sup_meta = {
                "id": str(baseline["drive_file_id"]),
                "size": int(
                    baseline["remote_size"] if baseline.get("remote_size") is not None else baseline["size"]
                ),
                "md5Checksum": str(baseline.get("remote_md5") or baseline.get("md5") or "").lower() or None,
                "modifiedTime": baseline.get("remote_modified_time"),
            }
            rv = baseline.get("remote_version")
            if isinstance(rv, str) and rv.startswith("v="):
                raw_v = rv.split("|", 1)[0][2:]
                if raw_v:
                    sup_meta["version"] = raw_v
            sup_dict = self._build_supersedes_dict(
                container_cat=container_cat,
                cat_relpath=cat_relpath,
                plain_meta=sup_meta,
            )
            supersedes_json = json.dumps(sup_dict, separators=(",", ":"), sort_keys=True)
        else:
            remote_relpath = self._build_remote_enc_relpath(container_cat)

        return {
            "encrypted": True,
            "key_id": active_kid,
            "remote_relpath": remote_relpath,
            "expected_file_id": expected_file_id,
            "expected_md5": expected_remote_md5,
            "expected_remote_md5": expected_remote_md5,
            "expected_remote_version": expected_remote_version,
            "app_props": app_props,
            "supersedes_json": supersedes_json,
        }

    def scan_once(
        self,
        *,
        bypass_debounce: bool = False,
        target_relpath: str | None = None,
    ) -> int:
        """Scan local SSD workspace and enqueue stable, changed files into SQLite.

        Never enqueues remote deletes for missing local files.
        Blocks scanning while a boot hydrate is still incomplete (§5.2).
        """
        with self._scan_lock:
            with self._state_lock:
                if self._hydrate_completed is False:
                    return 0
            self.ensure_local_workspace()
            now_mono = float(self._monotonic())
            open_writes = scan_open_writes(self.workspace_subdir, proc_root=self._proc_root, include_sqlite=False)
            with self._state_lock:
                self._last_open_writes = len(open_writes)
                self._last_scan_at = float(self._clock())

            target_norm = normalize_relpath(target_relpath) if target_relpath is not None else None
            if target_norm is not None and self._is_ephemeral_input and category_of_relpath(target_norm) == "input":
                return 0
            seen_regular: set[str] = set()
            seen_sqlite: set[str] = set()
            enqueued = 0

            for category in SYNC_CATEGORIES:
                if category == "input" and self._is_ephemeral_input:
                    continue
                cat_dir = self.workspace_subdir / category
                if not cat_dir.is_dir() or cat_dir.is_symlink():
                    continue
                if target_norm is not None and category_of_relpath(target_norm) != category:
                    continue

                for dirpath, dirnames, filenames in os.walk(cat_dir, followlinks=False):
                    base = Path(dirpath)
                    kept_dirs: list[str] = []
                    for d in sorted(dirnames):
                        if (base / d).is_symlink() or d == "__pycache__" or d.startswith(".sync-snap-"):
                            continue
                        # Never scan reserved managed encrypted directories if accidentally created locally (§2.3).
                        try:
                            d_rel = (base / d).relative_to(self.workspace_subdir).as_posix()
                        except ValueError:
                            continue
                        if _is_in_reserved_enc_dir(d_rel):
                            continue
                        kept_dirs.append(d)
                    dirnames[:] = kept_dirs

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
                        if is_ignored_relpath(rel) or _is_in_reserved_enc_dir(rel):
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
        if baseline is not None:
            base_l_size = int(
                baseline["local_size"] if baseline.get("local_size") is not None else baseline["size"]
            )
            if int(baseline["local_mtime_ns"]) == mtime_ns and base_l_size == size:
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

        if baseline is not None:
            base_l_md5 = str(baseline.get("local_md5") or baseline.get("md5") or "").lower()
            base_l_size = int(
                baseline["local_size"] if baseline.get("local_size") is not None else baseline["size"]
            )
            if base_l_md5 == local_md5 and base_l_size == size:
                self.store.touch_baseline_mtime(rel, mtime_ns)
                with self._state_lock:
                    self._observed.pop(rel, None)
                return 0

        op = "upload_new" if category == "output" else "upsert"
        prompt_id = None
        if category == "output":
            with self._state_lock:
                prompt_id = self._prompt_ids.get(rel)

        params = self._prepare_enqueue_params(
            category=category,
            rel=rel,
            op=op,
            baseline=baseline,
            prompt_id=prompt_id,
        )

        _, changed, obsolete = self.store.enqueue_job(
            relpath=rel,
            category=category,
            op=op,
            local_mtime_ns=mtime_ns,
            local_size=size,
            local_md5=local_md5,
            expected_file_id=params["expected_file_id"],
            expected_md5=params["expected_md5"],
            expected_remote_version=params["expected_remote_version"],
            expected_remote_md5=params["expected_remote_md5"],
            app_props=params["app_props"],
            prompt_id=prompt_id,
            scope=self._scope_id,
            policy_version=self._policy_version,
            encrypted=params["encrypted"],
            key_id=params["key_id"],
            remote_relpath=params["remote_relpath"],
            supersedes_json=params["supersedes_json"],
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
        if baseline is not None:
            base_l_size = int(
                baseline["local_size"] if baseline.get("local_size") is not None else baseline["size"]
            )
            if int(baseline["local_mtime_ns"]) == stamp[0] and base_l_size == stamp[1] and stamp[3] == 0:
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

        if baseline is not None:
            base_l_md5 = str(baseline.get("local_md5") or baseline.get("md5") or "").lower()
            base_l_size = int(
                baseline["local_size"] if baseline.get("local_size") is not None else baseline["size"]
            )
            if base_l_md5 == snap_md5 and base_l_size == snap_size:
                self._cleanup_snapshot(str(snap_path))
                self.store.touch_baseline_mtime(rel, stamp[0])
                with self._state_lock:
                    self._sqlite_synced_stamps[rel] = stamp
                    self._sqlite_observed.pop(rel, None)
                return 0

        op = "upload_new" if category == "output" else "upsert"
        params = self._prepare_enqueue_params(
            category=category,
            rel=rel,
            op=op,
            baseline=baseline,
            prompt_id=None,
        )

        _, changed, obsolete = self.store.enqueue_job(
            relpath=rel,
            category=category,
            op=op,
            local_mtime_ns=stamp[0],
            local_size=snap_size,
            local_md5=snap_md5,
            expected_file_id=params["expected_file_id"],
            expected_md5=params["expected_md5"],
            expected_remote_version=params["expected_remote_version"],
            expected_remote_md5=params["expected_remote_md5"],
            app_props=params["app_props"],
            snapshot_path=str(snap_path),
            scope=self._scope_id,
            policy_version=self._policy_version,
            encrypted=params["encrypted"],
            key_id=params["key_id"],
            remote_relpath=params["remote_relpath"],
            supersedes_json=params["supersedes_json"],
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

    def _seal_local_file(
        self,
        src_path: Path,
        *,
        container_cat: str,
        cat_relpath: str,
        mk: bytes,
        supersedes: dict[str, Any] | None = None,
        job_prefix: str = "stage",
    ) -> tuple[Path, Any]:
        """Seal ``src_path`` into a mode-0600 temporary ciphertext under ``enc-staging/``."""
        dc = _load_drive_crypto()
        staging_dir = self._ensure_enc_staging_dir()
        staged_path = staging_dir / f"{job_prefix}-{uuid.uuid4().hex}.cgsenc"
        mime_type, _ = mimetypes.guess_type(cat_relpath)
        mime = mime_type or "application/octet-stream"
        auto_thumb = container_cat in {"output", "input"} and mime.startswith("image/")
        extra_meta: dict[str, Any] = {
            "created_at": datetime.fromtimestamp(float(self._clock()), tz=timezone.utc).strftime(
                "%Y-%m-%dT%H:%M:%SZ"
            )
        }
        if supersedes is not None:
            extra_meta["supersedes"] = dict(supersedes)
        sealed = dc.encrypt_file(
            src_path,
            staged_path,
            mk=mk,
            cat=container_cat,
            relpath=cat_relpath,
            mime=mime,
            auto_thumbnail=auto_thumb,
            extra_meta=extra_meta,
        )
        try:
            os.chmod(staged_path, 0o600)
        except OSError:
            pass
        return staged_path, sealed

    def _execute_encrypted_job(self, job: dict[str, Any], src_path: Path) -> None:
        """Stage ciphertext outside workspace, upload/PATCH with scope & version checks, handle conflicts (§5.3, §5.4)."""
        dc = _load_drive_crypto()
        job_id = str(job["job_id"])
        relpath = str(job["relpath"])
        op = str(job["op"])
        snapshot_path = job.get("snapshot_path")

        container_cat, cat_relpath = dc.classify_workspace_path(relpath)
        enc_dir = dc.CATEGORY_ENC_DIRS[container_cat]

        target_kid = str(job.get("key_id") or self._active_key_id or "")
        if not target_kid or self.key_store is None:
            raise DriveSecurityError("Missing encryption key in key_store; refusing plaintext fallback")
        mk = self.key_store.get_key(target_kid)
        if mk is None:
            raise DriveSecurityError(f"Encryption key {target_kid} unavailable in key_store; refusing plaintext fallback")

        enc_app_props = dc.build_drive_app_properties(container_cat, target_kid)

        # 1. Allocate & persist pregen_file_id BEFORE any network write.
        pregen_id = self.store.allocate_pregen_id_for_job(job_id, self.client.generate_ids)
        refreshed = self.store.get_job(job_id) or job
        expected_file_id = refreshed.get("expected_file_id")
        expected_remote_md5 = refreshed.get("expected_remote_md5") or refreshed.get("expected_md5")
        expected_remote_version = refreshed.get("expected_remote_version")
        remote_relpath = str(refreshed.get("remote_relpath") or "") or self._build_remote_enc_relpath(container_cat)

        # Parse supersedes if present (and validate live legacy plaintext before first superseding creation!).
        supersedes_dict: dict[str, Any] | None = None
        if refreshed.get("supersedes_json"):
            try:
                parsed_sup = json.loads(str(refreshed["supersedes_json"]))
                if isinstance(parsed_sup, dict):
                    supersedes_dict = parsed_sup
            except ValueError:
                supersedes_dict = None

        # 2. Check existing staged ciphertext or handle lost staging before any network upload (§5.3).
        staged_path_str = refreshed.get("staged_cipher_path")
        session_uri = refreshed.get("upload_session_uri")
        confirmed_offset = int(refreshed.get("confirmed_offset") or 0)
        cipher_md5 = str(refreshed.get("cipher_md5") or "").lower()
        cipher_size = int(refreshed["cipher_size"]) if refreshed.get("cipher_size") is not None else None
        plain_sha256 = str(refreshed.get("plain_sha256") or "").lower() or None

        staged_valid = self._staged_cipher_intact(refreshed)
        if not staged_valid and (staged_path_str or session_uri or confirmed_offset > 0):
            # Staging was lost after a previous stage/upload!
            # First check Drive by target ID in case the previous upload already landed (§5.3).
            if cipher_md5 and cipher_size is not None:
                for check_id in (expected_file_id if op == "upsert" else None, pregen_id):
                    if not check_id:
                        continue
                    cand = self.client.get_file_metadata(str(check_id))
                    if self._meta_matches_job(cand, refreshed):
                        assert cand is not None
                        self._complete_recovered_meta(refreshed, cand)
                        return
            # Not landed on Drive -> invalidate old session + offset + staging and re-seal from 0!
            self._cleanup_snapshot(staged_path_str)
            self.store.reset_job_staging_and_session(job_id, new_state="id_allocated")
            refreshed = self.store.get_job(job_id) or refreshed
            staged_path_str = None
            session_uri = None
            confirmed_offset = 0
            cipher_md5 = ""
            cipher_size = None

        force_conflict_copy = False
        if not staged_valid:
            # If first encrypted modification of a legacy plaintext, verify legacy plaintext hasn't drifted remotely.
            if op == "upsert" and not expected_file_id and isinstance(supersedes_dict, dict) and supersedes_dict.get("file_id"):
                live_plain = self.client.get_file_metadata(str(supersedes_dict["file_id"]))
                if live_plain is not None and live_plain.get("trashed") is not True:
                    exp_p_md5 = str(supersedes_dict.get("md5") or "").lower()
                    live_p_md5 = str(live_plain.get("md5Checksum") or "").lower()
                    exp_p_ver = supersedes_dict.get("version")
                    live_p_ver = live_plain.get("version")
                    if (exp_p_md5 and live_p_md5 and live_p_md5 != exp_p_md5) or (
                        exp_p_ver is not None and live_p_ver not in (None, "") and str(live_p_ver).strip() != str(exp_p_ver).strip()
                    ):
                        # Legacy plaintext was modified externally before we superseded it -> create protected conflict copy!
                        force_conflict_copy = True
                    else:
                        # Refresh supersedes record with live Drive version/metadata.
                        supersedes_dict = self._build_supersedes_dict(
                            container_cat=container_cat,
                            cat_relpath=cat_relpath,
                            plain_meta=live_plain,
                        )
                else:
                    supersedes_dict = None

            if not force_conflict_copy:
                sup_json_now = (
                    json.dumps(supersedes_dict, separators=(",", ":"), sort_keys=True)
                    if supersedes_dict is not None
                    else None
                )
                try:
                    staged_file, sealed = self._seal_local_file(
                        src_path,
                        container_cat=container_cat,
                        cat_relpath=cat_relpath,
                        mk=mk,
                        supersedes=supersedes_dict,
                        job_prefix=f"stage-{job_id[:8]}",
                    )
                except dc.SourceChangedError as exc:
                    raise DriveUploadError(f"Local source changed during encryption sealing: {exc}") from exc

                staged_path_str = str(staged_file)
                cipher_md5 = sealed.cipher_md5.lower()
                cipher_size = int(sealed.cipher_size)
                plain_sha256 = sealed.metadata.plain_sha256.lower()
                self.store.mark_job_staged(
                    job_id,
                    staged_cipher_path=staged_path_str,
                    cipher_md5=cipher_md5,
                    cipher_size=cipher_size,
                    plain_sha256=plain_sha256,
                    remote_relpath=remote_relpath,
                    key_id=target_kid,
                    supersedes_json=sup_json_now,
                )
                refreshed = self.store.get_job(job_id) or refreshed

        def _on_session(uri: str) -> None:
            self.store.mark_job_uploading(job_id, uri, confirmed_offset=0)

        def _on_chunk(offset: int) -> None:
            self.store.update_job_offset(job_id, offset)

        def _upload_protected_conflict_copy() -> None:
            c_logical_rel = conflict_relpath(relpath)
            c_cat, c_cat_rel = dc.classify_workspace_path(c_logical_rel)
            c_remote_rel = self._build_remote_enc_relpath(c_cat)
            c_props = dc.build_drive_app_properties(c_cat, target_kid)
            c_staged: Path | None = None
            try:
                c_staged, c_sealed = self._seal_local_file(
                    src_path,
                    container_cat=c_cat,
                    cat_relpath=c_cat_rel,
                    mk=mk,
                    supersedes=None,
                    job_prefix=f"conflict-{job_id[:8]}",
                )
                created = self.client.upload_new_immutable(
                    c_remote_rel,
                    c_staged,
                    pregen_id=pregen_id,
                    app_props=c_props,
                    chunk_size=self.upload_chunk_bytes,
                    mime_type=dc.DRIVE_ENCRYPTED_MIME,
                )
                self.store.mark_job_verifying(job_id)
                with self._state_lock:
                    self._conflict_copies += 1
                    self._conflict_resolved[relpath] = (int(job["local_mtime_ns"]), str(job["local_md5"]).lower())
                self.store.mark_job_completed(
                    job_id,
                    drive_file_id=str(created["id"]),
                    md5=str(job["local_md5"]),
                    size=int(job["local_size"]),
                    remote_modified_time=created.get("modifiedTime"),
                    local_mtime_ns=int(job["local_mtime_ns"]),
                    lease_id=self.lease_id,
                    update_baseline=True,
                    baseline_relpath=c_logical_rel,
                    local_md5=str(job["local_md5"]),
                    local_size=int(job["local_size"]),
                    remote_relpath=c_remote_rel,
                    remote_md5=str(created.get("md5Checksum") or c_sealed.cipher_md5).lower(),
                    remote_size=int(created.get("size") or c_sealed.cipher_size),
                    remote_version=_canonical_remote_version(created),
                    encrypted=True,
                    key_id=target_kid,
                    plain_sha256=c_sealed.metadata.plain_sha256.lower(),
                    supersedes_json=None,
                )
            finally:
                if c_staged is not None:
                    self._cleanup_snapshot(str(c_staged))
                self._cleanup_snapshot(staged_path_str)
                self._cleanup_snapshot(snapshot_path)

        if force_conflict_copy:
            _upload_protected_conflict_copy()
            return

        assert staged_path_str is not None and cipher_size is not None
        staged_path = Path(staged_path_str)

        # 3. Network upload: POST new or scope/version-verified PATCH.
        if op == "upload_new" or not expected_file_id:
            result = self.client.upload_new_immutable(
                remote_relpath,
                staged_path,
                pregen_id=pregen_id,
                app_props=enc_app_props,
                session_uri=session_uri,
                offset=confirmed_offset,
                chunk_size=self.upload_chunk_bytes,
                mime_type=dc.DRIVE_ENCRYPTED_MIME,
                on_session_created=_on_session,
                on_chunk_confirmed=_on_chunk,
            )
        elif op == "upsert":
            try:
                result = self.client.patch_existing_file(
                    str(expected_file_id),
                    remote_relpath,
                    staged_path,
                    expected_md5=expected_remote_md5,
                    expected_version=expected_remote_version,
                    verify_boundary=True,
                    verify_parent_relpath=enc_dir,
                    app_props=enc_app_props,
                    session_uri=session_uri,
                    offset=confirmed_offset,
                    chunk_size=self.upload_chunk_bytes,
                    mime_type=dc.DRIVE_ENCRYPTED_MIME,
                    on_session_created=_on_session,
                    on_chunk_confirmed=_on_chunk,
                )
            except DriveConflictError:
                _upload_protected_conflict_copy()
                return
            except DriveNotFoundError:
                # Target encrypted object vanished remotely -> recreate cleanly under new <uuid>.cgsenc.
                remote_relpath = self._build_remote_enc_relpath(container_cat)
                result = self.client.upload_new_immutable(
                    remote_relpath,
                    staged_path,
                    pregen_id=pregen_id,
                    app_props=enc_app_props,
                    chunk_size=self.upload_chunk_bytes,
                    mime_type=dc.DRIVE_ENCRYPTED_MIME,
                    on_session_created=_on_session,
                    on_chunk_confirmed=_on_chunk,
                )
        else:
            raise DriveValidationError(f"Unsupported encrypted upload job op: {op!r}")

        # 4. Verify uploaded ciphertext digest & size, then commit atomically.
        self.store.mark_job_verifying(job_id)
        remote_md5 = str(result.get("md5Checksum") or "").lower()
        remote_size = int(result.get("size") if result.get("size") is not None else -1)
        if remote_md5 != cipher_md5 or remote_size != cipher_size:
            raise DriveChecksumError(
                f"Uploaded ciphertext mismatch for {relpath!r}: expected {cipher_md5}/{cipher_size}, got {remote_md5}/{remote_size}"
            )

        self.store.mark_job_completed(
            job_id,
            drive_file_id=str(result["id"]),
            md5=str(job["local_md5"]),
            size=int(job["local_size"]),
            remote_modified_time=result.get("modifiedTime"),
            local_mtime_ns=int(job["local_mtime_ns"]),
            lease_id=self.lease_id,
            local_md5=str(job["local_md5"]),
            local_size=int(job["local_size"]),
            remote_relpath=remote_relpath,
            remote_md5=remote_md5,
            remote_size=remote_size,
            remote_version=_canonical_remote_version(result),
            encrypted=True,
            key_id=target_kid,
            plain_sha256=plain_sha256,
            supersedes_json=refreshed.get("supersedes_json"),
        )
        self._cleanup_snapshot(staged_path_str)
        self._cleanup_snapshot(snapshot_path)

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
                skip_categories=self._skip_categories,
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

            if self._is_ephemeral_input and str(job.get("category") or "") == "input":
                return

            # Fail-closed guard: never execute a plaintext upload under an enabled encryption policy.
            if self._enc_enabled and not bool(job.get("encrypted")):
                self.store.pause_incompatible_jobs(
                    expected_scope=self._scope_id,
                    enc_enabled=self._enc_enabled,
                    active_key_id=self._active_key_id,
                    policy_version=self._policy_version,
                )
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
                            self._complete_recovered_meta(job, meta)
                            return
                    raise DriveValidationError(f"Local file vanished before upload completed: {relpath}")

            if bool(job.get("encrypted")):
                self._execute_encrypted_job(job, src_path)
                return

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
                r_md5 = str(result.get("md5Checksum") or job["local_md5"])
                r_size = int(result.get("size") or job["local_size"])
                self.store.mark_job_completed(
                    job_id,
                    drive_file_id=str(result["id"]),
                    md5=r_md5,
                    size=r_size,
                    remote_modified_time=result.get("modifiedTime"),
                    local_mtime_ns=int(job["local_mtime_ns"]),
                    lease_id=self.lease_id,
                    remote_relpath=relpath,
                    remote_md5=r_md5,
                    remote_size=r_size,
                    remote_version=_canonical_remote_version(result),
                    encrypted=False,
                )
                self._cleanup_snapshot(snapshot_path)
                return

            if op == "upsert":
                result = self.client.upsert_by_file_id(
                    relpath,
                    src_path,
                    expected_file_id=refreshed.get("expected_file_id"),
                    expected_md5=refreshed.get("expected_md5"),
                    expected_version=refreshed.get("expected_remote_version"),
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
                r_md5 = str(result.get("md5Checksum") or job["local_md5"])
                r_size = int(result.get("size") or job["local_size"])
                if is_conflict:
                    c_rel = str(result.get("_conflict_relpath") or relpath)
                    with self._state_lock:
                        self._conflict_copies += 1
                        self._conflict_resolved[relpath] = (int(job["local_mtime_ns"]), str(job["local_md5"]).lower())
                    self.store.mark_job_completed(
                        job_id,
                        drive_file_id=str(result["id"]),
                        md5=r_md5,
                        size=r_size,
                        remote_modified_time=result.get("modifiedTime"),
                        local_mtime_ns=int(job["local_mtime_ns"]),
                        lease_id=self.lease_id,
                        update_baseline=True,
                        baseline_relpath=c_rel,
                        remote_relpath=c_rel,
                        remote_md5=r_md5,
                        remote_size=r_size,
                        remote_version=_canonical_remote_version(result),
                        encrypted=False,
                    )
                else:
                    self.store.mark_job_completed(
                        job_id,
                        drive_file_id=str(result["id"]),
                        md5=r_md5,
                        size=r_size,
                        remote_modified_time=result.get("modifiedTime"),
                        local_mtime_ns=int(job["local_mtime_ns"]),
                        lease_id=self.lease_id,
                        remote_relpath=relpath,
                        remote_md5=r_md5,
                        remote_size=r_size,
                        remote_version=_canonical_remote_version(result),
                        encrypted=False,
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
            self._cleanup_snapshot((self.store.get_job(job_id) or job).get("staged_cipher_path"))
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
                self._cleanup_snapshot((self.store.get_job(job_id) or job).get("staged_cipher_path"))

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

    def explicit_delete(
        self,
        *,
        category: str,
        relpath: str,
        trash_legacy: bool = False,
    ) -> dict[str, Any]:
        """Controlled soft-delete strictly restricted to ``warmup/`` with legacy-version verification (§5.4)."""
        cat = str(category or "").strip()
        if cat not in EXPLICIT_DELETE_ALLOWED_CATEGORIES:
            raise DriveBoundaryError(f"Remote delete is forbidden for category {cat!r}; only warmup/ is allowed")
        norm = normalize_relpath(relpath)
        if not norm.startswith(f"{cat}/") or norm == cat:
            raise DriveSecurityError(f"Delete path {relpath!r} must reside strictly inside {cat}/")
        # Validate against symlinks / directory traversal on disk.
        local_target = _resolve_safe_local_path(self.workspace_subdir, norm)
        baseline = self.store.get_baseline(norm)

        candidate_ids: list[str] = []
        plain_matches = self.client.find_files(norm)
        is_enc_baseline = bool(baseline and baseline.get("encrypted"))

        if is_enc_baseline:
            assert baseline is not None
            enc_fid = validate_file_id(str(baseline["drive_file_id"]))
            in_scope, _ = self.client.verify_file_scope(
                enc_fid,
                expected_parent_relpath="warmup/_enc",
                allow_trashed=False,
            )
            if not in_scope:
                live_enc = self.client.get_file_metadata(enc_fid)
                if live_enc is not None and live_enc.get("trashed") is not True:
                    raise DriveBoundaryError(f"Refused to trash encrypted warmup file {enc_fid}: outside warmup/_enc")
            else:
                # Verify encrypted container header matches the requested logical path before trashing.
                live_enc = self.client.get_file_metadata(enc_fid)
                if live_enc is not None and live_enc.get("trashed") is not True and self.key_store is not None:
                    live_enc_item = dict(live_enc)
                    live_enc_item["relpath"] = str(baseline.get("remote_relpath") or f"warmup/_enc/{live_enc.get('name')}")
                    hdr = self._read_encrypted_candidate_header("warmup", live_enc_item)
                    if hdr["relpath"] != norm:
                        raise DriveConflictError(
                            f"Encrypted warmup object {enc_fid} logical path {hdr['relpath']!r} != {norm!r}",
                            status_code=409,
                        )
                    candidate_ids.append(enc_fid)
                    # Check same-path legacy plaintext to prevent resurrection on next hydrate (§5.4).
                    if plain_matches:
                        if not trash_legacy:
                            raise DriveConflictError(
                                f"Unresolved legacy plaintext exists at {norm!r}; resolve or confirm trash_legacy before deleting",
                                status_code=409,
                            )
                        if len(plain_matches) != 1:
                            raise DriveConflictError(
                                f"Multiple legacy plaintext files exist at {norm!r}; resolve conflict manually",
                                status_code=409,
                            )
                        legacy_plain = plain_matches[0]
                        p_cache: dict[str, bytes] = {}
                        sup_ok = self._verify_supersedes_proof(hdr, legacy_plain, p_cache)
                        if not sup_ok:
                            # Also accept byte-for-byte identical content.
                            same_content = False
                            p_sz = int(legacy_plain.get("size") or -1) if legacy_plain.get("size") not in (None, "") else -1
                            if p_sz == int(hdr["plain_size"]):
                                raw_p = self.client.download_bytes(str(legacy_plain["id"]))
                                if hmac.compare_digest(hashlib.sha256(raw_p).hexdigest(), str(hdr["plain_sha256"])):
                                    same_content = True
                            if not same_content:
                                raise DriveConflictError(
                                    f"Legacy plaintext at {norm!r} diverged externally; resolve conflict before deleting",
                                    status_code=409,
                                )
                        legacy_fid = str(legacy_plain["id"])
                        if legacy_fid not in candidate_ids:
                            candidate_ids.append(legacy_fid)
                elif live_enc is not None and live_enc.get("trashed") is not True:
                    raise DriveSecurityError("Missing decryption keys to verify encrypted warmup delete target")
        else:
            # Plaintext baseline (or no baseline): if encrypted warmup copies exist for the same logical path,
            # fail-closed with 409 unless verified so we never leave a stale sibling behind.
            if self._enc_ever_enabled and self.key_store is not None:
                enc_siblings = [
                    it
                    for it in self.client.list_folder("warmup/_enc", recursive=False)
                    if _looks_like_encrypted_item_meta(it)
                ]
                for item in enc_siblings:
                    hdr = self._read_encrypted_candidate_header("warmup", item)
                    if hdr["relpath"] == norm:
                        raise DriveConflictError(
                            f"Encrypted warmup object coexists with plaintext at {norm!r}; resolve conflict before deleting",
                            status_code=409,
                        )
            if baseline and baseline.get("drive_file_id"):
                candidate_ids.append(str(baseline["drive_file_id"]))
            for item in plain_matches:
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
            scope=self._scope_id,
            policy_version=self._policy_version,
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
            if self._is_ephemeral_input and category_of_relpath(target) == "input":
                return {
                    "flushed": True,
                    "skipped": True,
                    "reason": "ephemeral_input",
                    "timed_out": False,
                    "status": self.get_status(),
                }
        deadline = self._monotonic() + max(0.1, float(timeout))
        poll_sleep = min(0.05, max(0.01, self.file_settle_sec / 4.0)) if self.file_settle_sec > 0 else 0.01

        while True:
            self.scan_once(bypass_debounce=True, target_relpath=target)
            # Drain due jobs (ignoring retry backoff so flush actively retries transient hiccups).
            while self.process_one_job(ignore_backoff=True, target_relpath=target):
                if self._monotonic() >= deadline:
                    break

            counts = self.store.get_counts(relpath=target, skip_categories=self._skip_categories)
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
                ok = counts["errored_files"] == 0 and counts["paused_review"] == 0
                return {"flushed": ok, "timed_out": False, "status": self.get_status()}
            if self._monotonic() >= deadline:
                return {"flushed": False, "timed_out": True, "status": self.get_status()}
            self._sleeper(poll_sleep)

    def drain(self, *, timeout: float = 120.0, wait_open_writes_sec: float = 30.0) -> dict[str, Any]:
        """Stop background backfill, wait for open writes, and flush all local changes before shutdown.

        Fail-closed: returns ``drained=True`` only when ``open_writes == 0``,
        ``uploads_queued == 0``, ``uploads_in_progress == 0``, ``errored_files == 0``,
        and ``paused_review == 0``.
        """
        with self._state_lock:
            self._draining = True
            self._drained = False
        self._publish_status_file()

        start_mono = self._monotonic()
        deadline = start_mono + max(0.5, float(timeout))
        open_deadline = min(deadline, start_mono + max(0.0, float(wait_open_writes_sec)))
        poll_sleep = min(0.05, max(0.01, self.file_settle_sec / 4.0)) if self.file_settle_sec > 0 else 0.01

        def _relevant_open_writes() -> set[str]:
            found = scan_open_writes(self.workspace_subdir, proc_root=self._proc_root, include_sqlite=False)
            if self._is_ephemeral_input:
                found = {p for p in found if category_of_relpath(p) != "input"}
            return found

        # 1. Wait for active open write handles to close.
        while True:
            open_writes = _relevant_open_writes()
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

            open_writes = _relevant_open_writes()
            counts = self.store.get_counts(skip_categories=self._skip_categories)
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
                if counts["paused_review"] > 0:
                    status = self.get_status()
                    self._publish_status_file()
                    return {"drained": False, "reason": "paused_review_jobs", "status": status}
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
        """Return strictly redacted sync metrics (never exposes credentials, keys, or session URIs)."""
        counts = self.store.get_counts(skip_categories=self._skip_categories)
        last_err = self.store.get_last_error()
        last_sync_at = self.store.get_last_sync_at()
        recent = self.store.get_recent_uploads(limit=20)
        pending_bf = self.store.count_pending_backfill()

        with self._state_lock:
            in_prog = max(counts["uploads_in_progress"], len(self._active_upload_jobs))
            input_hydrate = dict(self._input_hydrate)
            input_hydrate["pending_backfill"] = pending_bf
            payload: dict[str, Any] = {
                "ok": counts["errored_files"] == 0 and counts["paused_review"] == 0,
                "pid": os.getpid(),
                "subdir": self.subdir,
                "lease_id": self.lease_id,
                "draining": self._draining,
                "drained": self._drained,
                "open_writes": self._last_open_writes,
                "uploads_queued": counts["uploads_queued"],
                "uploads_in_progress": in_prog,
                "errored_files": counts["errored_files"],
                "paused_review": counts["paused_review"],
                "completed_count": counts["completed_count"],
                "conflict_copies": self._conflict_copies,
                "last_sync_at": last_sync_at,
                "last_scan_at": self._last_scan_at,
                "last_error": redact_sensitive_text(last_err, (self.sync_token,)) if last_err else None,
                "input_hydrate": input_hydrate,
                "recent_uploads": recent,
                "encryption": {
                    "enabled": self._enc_enabled,
                    "ever_enabled": self._enc_ever_enabled,
                    "input_sync_policy": self._input_sync_policy,
                    "policy_version": self._policy_version,
                    "active_key_id": self._active_key_id,
                    "key_count": len(self.key_store.key_ids) if self.key_store is not None else 0,
                    "hydrate_completed": self._hydrate_completed,
                },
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
        """Gracefully stop background loop, HTTP server, ephemeral inputs, and SQLite connection (idempotent)."""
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
        if self._is_ephemeral_input and self._drained:
            with contextlib.suppress(OSError, DriveSecurityError):
                self.cleanup_ephemeral_inputs()
        self._cleanup_orphan_staged_ciphers()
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
