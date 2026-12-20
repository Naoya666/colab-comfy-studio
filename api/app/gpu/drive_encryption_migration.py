"""Google Drive client-side encryption migration engine (encrypt / rekey / decrypt).

Zero FastAPI dependencies so background workers, watchdogs, CLI tools, and HTTP routes
share the exact same fail-closed preview, quota/disk gates, workspace write-lock
heartbeat, and 8-state crash-recoverable per-file state machine.

Design invariants (§6 / §9):
- Preview enumerates all §2 categories + non-media sidecars directly from Drive (never
  relying on gallery cache) and blocks confirmation on incomplete pagination or unclear scope.
- Never permanently deletes originals; only sets ``trashed=true`` after full verification
  and only within user-confirmed scope.
- Never automatically empties Drive trash; pauses cleanly on insufficient Drive quota or
  VPS local disk budget.
- Stores ``upload_session_ref`` encrypted via ``encrypt_secret`` and NEVER exposes it in
  any serialized job/item output.
- Never persists master keys in DB, previews, logs, or error payloads.
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import mimetypes
import os
import posixpath
import shutil
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote, urlsplit

import httpx
from sqlalchemy import select

from ..db import (
    DriveEncryptionItemRow,
    DriveEncryptionJobRow,
    SettingRow,
    Store,
    utc_isoformat,
    utcnow,
)
from ..errors import APIError
from ..security import decrypt_secret, encrypt_secret
from ..storage import asset_mutation_lock
from . import (
    drive_crypto,
    drive_encrypted_reader,
    drive_encryption_config,
    drive_outputs_governance,
    drive_usage,
    native,
    native_output_attribution,
)
from .drive import FOLDER_MIME, DriveError, DriveStorage, _DriveTransportError
from .drive_encrypted_reader import DriveEncryptedReader, RemoteObjectMeta
from .drive_encryption_jobs_db import (
    ACTIVE_JOB_STATES as ACTIVE_JOB_STATES,
)
from .drive_encryption_jobs_db import (
    ITEM_STATE_CANCELLED,
    ITEM_STATE_CONFLICT,
    ITEM_STATE_DONE,
    ITEM_STATE_FAILED,
    ITEM_STATE_IN_PROGRESS,
    ITEM_STATE_PENDING,
    JOB_STATE_CANCELLED,
    JOB_STATE_COMPLETED,
    JOB_STATE_FAILED,
    JOB_STATE_PARTIAL,
    JOB_STATE_PAUSED,
    JOB_STATE_QUEUED,
    JOB_STATE_RUNNING,
    remove_staging_directory,
    staging_root_dir,
)
from .drive_encryption_jobs_db import (
    ITEM_STATE_SKIPPED as ITEM_STATE_SKIPPED,
)
from .drive_encryption_jobs_db import (
    TERMINAL_ITEM_STATES as TERMINAL_ITEM_STATES,
)
from .drive_encryption_jobs_db import (
    TERMINAL_JOB_STATES as TERMINAL_JOB_STATES,
)
from .drive_encryption_jobs_db import (
    active_staging_job_ids as active_staging_job_ids,
)
from .drive_encryption_jobs_db import (
    compute_migration_progress as _compute_progress,
)
from .drive_encryption_jobs_db import (
    pick_next_queued_migration_job_id as pick_next_queued_migration_job_id,
)
from .drive_encryption_jobs_db import (
    reclaim_stale_migration_jobs as reclaim_stale_migration_jobs,
)
from .drive_vault import DriveVaultError, DriveVaultStore, VaultScope
from .native_drive_client import supersedes_version_matches
from .native_drive_scope import (
    assert_drive_account_matches,
    assert_drive_object_in_scope,
    assert_drive_write_in_native_subdir,
    verify_drive_object_scope,
)
from .repository import Repository

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants & State Definitions
# ---------------------------------------------------------------------------

DIRECTION_ENCRYPT = "encrypt"
DIRECTION_REKEY = "rekey"
DIRECTION_DECRYPT = "decrypt"
VALID_DIRECTIONS = frozenset({DIRECTION_ENCRYPT, DIRECTION_REKEY, DIRECTION_DECRYPT})

ALL_CATEGORIES: tuple[str, ...] = ("output", "workflow", "archived", "warmup", "input", "user")
VALID_CATEGORIES = frozenset(ALL_CATEGORIES)

HISTORY_INPUT_KEEP = "keep"
HISTORY_INPUT_ENCRYPT = "encrypt"
HISTORY_INPUT_TRASH = "trash"
VALID_HISTORY_INPUT_MODES = frozenset({HISTORY_INPUT_KEEP, HISTORY_INPUT_ENCRYPT, HISTORY_INPUT_TRASH})

CHECKPOINTS: tuple[str, ...] = (
    "pending",
    "id_allocated",
    "staged",
    "uploaded",
    "verified",
    "metadata_migrated",
    "source_trashed",
    "done",
)
CHECKPOINT_INDEX: dict[str, int] = {name: idx for idx, name in enumerate(CHECKPOINTS)}

PREVIEW_KEY_PREFIX = "drive-enc-prev:"
PREVIEW_TTL_SECONDS = 30 * 60
MAX_PREVIEW_PAGES_PER_FOLDER = 200
MAX_PREVIEW_TOTAL_FILES = 100_000

DEFAULT_JOB_LEASE_SECONDS = 90.0
DEFAULT_WORKSPACE_LOCK_TTL_SECONDS = 90.0
DEFAULT_VPS_DISK_SAFETY_MARGIN_BYTES = 128 * 1024 * 1024  # 128 MiB
RESUMABLE_CHUNK_GRANULARITY = 256 * 1024
DEFAULT_UPLOAD_CHUNK_BYTES = 4 * RESUMABLE_CHUNK_GRANULARITY  # 1 MiB (multiple of 256 KiB)
STREAM_READ_BYTES = 64 * 1024

_RESERVED_ENC_DIRS = frozenset({"_enc", "_enc_workflows"})
_PROTECTED_TOP_DIRS = frozenset({"output", "user", "workflows-archived", "warmup", "input"})
_EXCLUDED_FILE_NAMES = frozenset({".DS_Store", "Thumbs.db", "desktop.ini"})
_EXCLUDED_FILE_SUFFIXES = (".tmp", ".part", ".partial", "-wal", "-shm", ".lock", ".crdownload")

_DRIVE_FILE_FIELDS = (
    "id,name,mimeType,size,md5Checksum,sha256Checksum,version,headRevisionId,"
    "parents,trashed,explicitlyTrashed,appProperties,createdTime,modifiedTime"
)
_DRIVE_LIST_FIELDS = f"nextPageToken,files({_DRIVE_FILE_FIELDS})"


# ---------------------------------------------------------------------------
# Internal Exceptions
# ---------------------------------------------------------------------------


class _PauseJobSignal(Exception):
    """Non-fatal pause trigger (quota, local disk, lock lost, or user pause/cancel)."""

    def __init__(self, code: str, message: str, *, target_job_state: str = JOB_STATE_PAUSED) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.target_job_state = target_job_state


class _ItemConflictError(Exception):
    """Per-file conflict that preserves originals and lets unrelated items continue."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class _ItemFailedError(Exception):
    """Per-file failure that records sanitized error and lets unrelated items continue."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


# ---------------------------------------------------------------------------
# Staging Paths & Safe Filesystem Helpers
# ---------------------------------------------------------------------------


def _ensure_secure_dir(path: Path) -> Path:
    if path.is_symlink():
        raise _ItemFailedError("STAGING_SYMLINK_REJECTED", "暂存目录拒绝符号链接")
    path.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise _ItemFailedError("STAGING_SYMLINK_REJECTED", "暂存目录拒绝符号链接")
    with contextlib.suppress(OSError):
        os.chmod(path, 0o700)
    return path


def _item_staging_dir(scope: VaultScope, job_id: str, item_id: str) -> Path:
    root = _ensure_secure_dir(staging_root_dir())
    scope_dir = _ensure_secure_dir(root / scope.digest[:24])
    job_dir = _ensure_secure_dir(scope_dir / job_id)
    return _ensure_secure_dir(job_dir / item_id)


def _cleanup_item_staging(staged_path: str | None) -> None:
    if staged_path:
        with contextlib.suppress(OSError):
            remove_staging_directory(Path(staged_path).parent)


def _cleanup_job_staging(scope: VaultScope, job_id: str) -> None:
    with contextlib.suppress(OSError):
        remove_staging_directory(staging_root_dir() / scope.digest[:24] / job_id)


def _hash_file_streaming(path: Path) -> tuple[int, str, str]:
    """Return ``(size_bytes, sha256_hex, md5_hex)`` streaming in 64 KiB chunks."""
    if path.is_symlink():
        raise _ItemFailedError("STAGING_SYMLINK_REJECTED", "拒绝读取符号链接暂存文件")
    h_sha = hashlib.sha256()
    h_md5 = hashlib.md5()
    total = 0
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(STREAM_READ_BYTES)
            if not chunk:
                break
            h_sha.update(chunk)
            h_md5.update(chunk)
            total += len(chunk)
    return total, h_sha.hexdigest(), h_md5.hexdigest()


# ---------------------------------------------------------------------------
# Conservative Cloud & Local Space Estimation (§6.1)
# ---------------------------------------------------------------------------


def _is_media_mime(mime: str | None, relpath: str) -> bool:
    m = (mime or "").lower()
    if m.startswith(("image/", "video/")):
        return True
    guessed, _ = mimetypes.guess_type(relpath)
    return bool(guessed and guessed.startswith(("image/", "video/")))


def estimate_encrypted_container_size_conservative(
    plain_size: int,
    *,
    category: str,
    mime: str | None = None,
    relpath: str = "",
) -> int:
    """Conservative upper bound for a `.cgsenc` v1 file when header/thumb lengths are not yet known (§6.1)."""
    psize = max(0, int(plain_size))
    chunks = drive_crypto.chunk_count_for_size(psize)
    meta_upper = drive_crypto.MAX_ENC_META_LEN
    thumb_upper = (
        drive_crypto.MAX_ENC_THUMB_LEN
        if (category != "workflow" and _is_media_mime(mime, relpath))
        else 0
    )
    return (
        drive_crypto.HEADER_SIZE
        + drive_crypto.WRAPPED_FK_SIZE
        + meta_upper
        + thumb_upper
        + psize
        + chunks * drive_crypto.GCM_TAG_SIZE
    )


def estimate_rekey_container_size_conservative(
    *,
    plain_size: int,
    known_source_cipher_size: int | None,
    category: str,
    mime: str | None = None,
    relpath: str = "",
) -> int:
    """Conservative target container size for rekey (uses known source `L` when available, else upper bound)."""
    upper = estimate_encrypted_container_size_conservative(
        plain_size, category=category, mime=mime, relpath=relpath
    )
    if known_source_cipher_size is not None and known_source_cipher_size > 0:
        # Rekey keeps same plaintext & thumbnail; allow small metadata delta without exceeding upper bound.
        return min(upper, int(known_source_cipher_size) + 2048)
    return upper


def _check_vps_disk_budget(
    target_dir: Path,
    *,
    required_bytes: int,
    safety_margin_bytes: int = DEFAULT_VPS_DISK_SAFETY_MARGIN_BYTES,
    disk_usage_fn: Callable[[Path], Any] | None = None,
) -> tuple[bool, int]:
    fn = disk_usage_fn or shutil.disk_usage
    _ensure_secure_dir(target_dir)
    usage = fn(target_dir)
    free_bytes = int(getattr(usage, "free", 0))
    return free_bytes >= max(0, int(required_bytes)) + max(0, int(safety_margin_bytes)), free_bytes


def _fetch_drive_quota_safe(storage: DriveStorage) -> dict[str, int | None]:
    raw = drive_usage._fetch_quota(storage)
    if not isinstance(raw, dict):
        return {
            "limit": None,
            "usage": None,
            "usage_in_drive": None,
            "usage_in_drive_trash": None,
            "available": None,
        }
    limit = raw.get("limit")
    usage = raw.get("usage")
    available = max(0, int(limit) - int(usage)) if (limit is not None and usage is not None) else None
    return {
        "limit": limit,
        "usage": usage,
        "usage_in_drive": raw.get("usage_in_drive"),
        "usage_in_drive_trash": raw.get("usage_in_drive_trash"),
        "available": available,
    }


# ---------------------------------------------------------------------------
# Drive API Direct Helpers (Pagination, Pre-Gen ID, Streaming Read/Upload)
# ---------------------------------------------------------------------------


def _is_excluded_plaintext_name(name: str) -> bool:
    if not name or name in _EXCLUDED_FILE_NAMES:
        return True
    low = name.lower()
    return any(low.endswith(suf) for suf in _EXCLUDED_FILE_SUFFIXES)


def _find_child_folder_readonly(storage: DriveStorage, parent_id: str, name: str) -> str | None:
    q = (
        f"'{storage._q(parent_id)}' in parents "
        f"and name = '{storage._q(name)}' "
        f"and mimeType = '{FOLDER_MIME}' "
        "and trashed = false"
    )
    resp = storage._request(
        "GET",
        storage.base_url + "/files",
        params={"q": q, "pageSize": "10", "fields": "files(id,name,mimeType,parents,trashed)"},
    )
    payload = storage._ensure_ok(resp, f"查找目录 {name}")
    files = payload.get("files") or []
    return str(files[0]["id"]) if files and isinstance(files[0], dict) and files[0].get("id") else None


def _resolve_scope_root_readonly(
    storage: DriveStorage,
    scope: VaultScope,
) -> tuple[str | None, str | None]:
    """Return ``(owner_folder_id, native_subdir_folder_id)`` without creating folders."""
    owner_fid = drive_usage._find_owner_folder_readonly(storage, scope.owner_id)
    if not owner_fid:
        return None, None
    subdir_fid = _find_child_folder_readonly(storage, owner_fid, scope.native_drive_subdir)
    if not subdir_fid:
        return owner_fid, None
    # Verify subdir_fid genuinely resides under owner_fid.
    ok, parts = verify_drive_object_scope(
        storage,
        item_id=subdir_fid,
        expected_account_id=scope.drive_account_id,
        expected_ancestor_id=owner_fid,
        expected_prefix=(scope.native_drive_subdir,),
        max_depth=2,
        allow_trashed=False,
    )
    if not ok or parts != [scope.native_drive_subdir]:
        raise APIError(
            "DRIVE_SCOPE_MISMATCH",
            f"无法验证目录 {scope.native_drive_subdir}/ 归属当前账号与用户作用域",
            403,
        )
    return owner_fid, subdir_fid


def _ensure_scope_root_writable(
    storage: DriveStorage,
    scope: VaultScope,
) -> tuple[str, str]:
    root_id = storage._folder("AI-Studio", "root")
    owner_fid = storage._folder(scope.owner_id, root_id)
    subdir_fid = storage._folder(scope.native_drive_subdir, owner_fid)
    assert_drive_write_in_native_subdir(
        storage,
        native_subdir_folder_id=subdir_fid,
        target_id=subdir_fid,
        owner_folder_id=owner_fid,
        subdir=scope.native_drive_subdir,
    )
    return owner_fid, subdir_fid


def _ensure_folder_path(
    storage: DriveStorage,
    *,
    owner_fid: str,
    subdir_fid: str,
    subdir_name: str,
    rel_segments: list[str],
) -> str:
    cur = subdir_fid
    for seg in rel_segments:
        cleaned = seg.strip()
        if not cleaned or cleaned in {".", ".."}:
            raise _ItemFailedError("INVALID_TARGET_PATH", f"非法目标目录段：{seg!r}")
        cur = storage._folder(cleaned, cur)
    assert_drive_write_in_native_subdir(
        storage,
        native_subdir_folder_id=subdir_fid,
        target_id=cur,
        owner_folder_id=owner_fid,
        subdir=subdir_name,
    )
    return cur


def _list_folder_children_strict(
    storage: DriveStorage,
    parent_id: str,
    *,
    max_pages: int = MAX_PREVIEW_PAGES_PER_FOLDER,
) -> tuple[list[dict[str, Any]], bool]:
    """List ALL active children of ``parent_id``; returns ``(items, pagination_complete)``."""
    out: list[dict[str, Any]] = []
    page_token: str | None = None
    pages = 0
    while True:
        if pages >= max_pages:
            return out, False
        params: dict[str, str] = {
            "q": f"'{storage._q(parent_id)}' in parents and trashed = false",
            "pageSize": "1000",
            "fields": _DRIVE_LIST_FIELDS,
        }
        if page_token:
            params["pageToken"] = page_token
        resp = storage._request("GET", storage.base_url + "/files", params=params)
        payload = storage._ensure_ok(resp, "列举 Drive 目录内容")
        files = payload.get("files") or []
        if isinstance(files, list):
            for entry in files:
                if isinstance(entry, dict) and entry.get("id"):
                    out.append(entry)
        pages += 1
        next_tok = payload.get("nextPageToken")
        if not next_tok:
            return out, True
        page_token = str(next_tok)


def _fetch_drive_file_meta(
    storage: DriveStorage,
    file_id: str,
) -> tuple[int, dict[str, Any] | None]:
    """Return ``(http_status, meta_dict_or_None)`` for a single Drive file."""
    resp = storage._request(
        "GET",
        f"{storage.base_url}/files/{quote(file_id, safe='')}",
        params={"fields": _DRIVE_FILE_FIELDS},
    )
    if resp.status_code == 404:
        return 404, None
    if 200 <= resp.status_code < 300:
        data = storage._json(resp)
        return resp.status_code, data if isinstance(data, dict) else None
    return resp.status_code, None


def _generate_drive_file_id(storage: DriveStorage) -> str:
    resp = storage._request(
        "GET",
        storage.base_url + "/files/generateIds",
        params={"count": "1", "space": "drive"},
    )
    payload = storage._ensure_ok(resp, "预生成 Drive 文件 ID")
    ids = payload.get("ids") if isinstance(payload, dict) else None
    if isinstance(ids, list) and ids and isinstance(ids[0], str) and ids[0].strip():
        return ids[0].strip()
    raise _ItemFailedError("GENERATE_ID_FAILED", "Drive API 未返回可用的预生成文件 ID")


def _download_drive_file_to_path(
    storage: DriveStorage,
    file_id: str,
    dst_path: Path,
    *,
    expected_size: int | None = None,
) -> tuple[int, str, str]:
    """Stream-download a Drive object to ``dst_path`` (0600) and return ``(size, sha256, md5)``."""
    if dst_path.is_symlink():
        raise _ItemFailedError("STAGING_SYMLINK_REJECTED", "下载目标路径不能为符号链接")
    url = f"{storage.base_url}/files/{quote(file_id, safe='')}"
    token = storage._access_token()
    headers = {"Authorization": f"Bearer {token}", "Accept-Encoding": "identity"}
    recovered = False
    for attempt in range(max(1, storage.max_retries)):
        try:
            with storage.client.stream(
                "GET",
                url,
                params={"alt": "media"},
                headers=headers,
            ) as resp:
                if resp.status_code == 401 and not recovered:
                    recovered = True
                    token = storage._access_token(failed_token=token)
                    headers["Authorization"] = f"Bearer {token}"
                    continue
                if resp.status_code in {429, 500, 502, 503, 504} and attempt + 1 < storage.max_retries:
                    storage.sleeper(min(2**attempt, 4))
                    continue
                if resp.status_code < 200 or resp.status_code >= 300:
                    raise _ItemFailedError(
                        f"DOWNLOAD_HTTP_{resp.status_code}",
                        f"下载 Drive 文件失败（HTTP {resp.status_code}）",
                    )
                h_sha = hashlib.sha256()
                h_md5 = hashlib.md5()
                written = 0
                fd = os.open(dst_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0), 0o600)
                with os.fdopen(fd, "wb") as fh:
                    for chunk in resp.iter_bytes(chunk_size=STREAM_READ_BYTES):
                        if not chunk:
                            continue
                        fh.write(chunk)
                        h_sha.update(chunk)
                        h_md5.update(chunk)
                        written += len(chunk)
                    fh.flush()
                    os.fsync(fh.fileno())
                if expected_size is not None and written != expected_size:
                    with contextlib.suppress(OSError):
                        dst_path.unlink(missing_ok=True)
                    raise _ItemFailedError(
                        "DOWNLOAD_LENGTH_MISMATCH",
                        f"下载长度不匹配：预期 {expected_size} 字节，实收 {written} 字节",
                    )
                return written, h_sha.hexdigest(), h_md5.hexdigest()
        except httpx.HTTPError as exc:
            if attempt + 1 >= storage.max_retries:
                raise _ItemFailedError("DOWNLOAD_TRANSPORT_ERROR", f"下载 Drive 文件网络失败：{exc}") from exc
            storage.sleeper(min(2**attempt, 4))
    raise _ItemFailedError("DOWNLOAD_FAILED", "下载 Drive 文件重试耗尽")


def _stream_hash_remote_file(
    storage: DriveStorage,
    file_id: str,
    *,
    expected_size: int | None = None,
) -> tuple[int, str, str]:
    """Stream-read back a remote Drive object in O(64 KiB) RAM and return ``(size, sha256, md5)``."""
    url = f"{storage.base_url}/files/{quote(file_id, safe='')}"
    token = storage._access_token()
    headers = {"Authorization": f"Bearer {token}", "Accept-Encoding": "identity"}
    recovered = False
    for attempt in range(max(1, storage.max_retries)):
        try:
            with storage.client.stream(
                "GET",
                url,
                params={"alt": "media"},
                headers=headers,
            ) as resp:
                if resp.status_code == 401 and not recovered:
                    recovered = True
                    token = storage._access_token(failed_token=token)
                    headers["Authorization"] = f"Bearer {token}"
                    continue
                if resp.status_code in {429, 500, 502, 503, 504} and attempt + 1 < storage.max_retries:
                    storage.sleeper(min(2**attempt, 4))
                    continue
                if resp.status_code < 200 or resp.status_code >= 300:
                    raise _ItemFailedError(
                        f"READBACK_HTTP_{resp.status_code}",
                        f"回读校验目标文件失败（HTTP {resp.status_code}）",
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
                if expected_size is not None and total != expected_size:
                    raise _ItemFailedError(
                        "READBACK_LENGTH_MISMATCH",
                        f"回读校验长度不匹配：预期 {expected_size} 字节，实收 {total} 字节",
                    )
                return total, h_sha.hexdigest(), h_md5.hexdigest()
        except httpx.HTTPError as exc:
            if attempt + 1 >= storage.max_retries:
                raise _ItemFailedError("READBACK_TRANSPORT_ERROR", f"回读校验网络失败：{exc}") from exc
            storage.sleeper(min(2**attempt, 4))
    raise _ItemFailedError("READBACK_FAILED", "回读校验重试耗尽")


def _validate_upload_session_url(storage: DriveStorage, url: str) -> str:
    parsed = urlsplit(url)
    base_parsed = urlsplit(storage.upload_url)
    allowed_hosts = {"www.googleapis.com", "content.googleapis.com"}
    if base_parsed.hostname:
        allowed_hosts.add(base_parsed.hostname)
    if parsed.scheme != "https" or parsed.hostname not in allowed_hosts:
        raise _ItemFailedError("INVALID_UPLOAD_SESSION", "上传会话地址不在允许的 Google Drive 域名内")
    return url


def _parse_resumable_range_end(range_header: str | None) -> int | None:
    if not range_header:
        return None
    val = range_header.strip().lower()
    if not val.startswith("bytes="):
        return None
    parts = val.removeprefix("bytes=").split("-", 1)
    if len(parts) != 2:
        return None
    try:
        start = int(parts[0])
        end = int(parts[1])
    except ValueError:
        return None
    if start != 0 or end < 0:
        return None
    return end + 1


# ---------------------------------------------------------------------------
# Tree Enumeration & Coexistence Analysis for Preview (§2.1 / §5.4 / §6.1)
# ---------------------------------------------------------------------------


@dataclass
class _ScannedFile:
    category: str
    file_id: str
    name: str
    parent_id: str
    parent_relpath: str  # relative to <subdir>/, e.g. "output/2026-12" or "output/_enc/2026-12"
    relpath: str  # relative to category plaintext root (for plaintext) or physical name (for encrypted)
    is_enc_candidate: bool
    size: int
    md5: str | None
    sha256: str | None
    version: str | None
    mime: str
    app_properties: dict[str, str]
    created_time: str | None
    modified_time: str | None
    raw_meta: dict[str, Any]
    head_revision_id: str | None = None


@dataclass
class _EmptyFolderCandidate:
    category: str
    folder_id: str
    parent_id: str
    relpath: str


def _classify_folder_path(rel_segments: list[str]) -> tuple[str, bool, list[str]] | None:
    """Map path segments under ``<subdir>/`` to ``(category, is_managed_enc_dir, cat_rel_segments)``.

    Returns ``None`` for out-of-scope subtrees (``plugins``, ``env-cache``, etc.).
    """
    if not rel_segments:
        return None
    head = rel_segments[0]
    rest = rel_segments[1:]

    if head == "output":
        if rest and rest[0] == "_enc":
            return "output", True, rest[1:]
        return "output", False, rest

    if head == "workflows-archived":
        if rest and rest[0] == "_enc":
            return "archived", True, rest[1:]
        return "archived", False, rest

    if head == "warmup":
        if rest and rest[0] == "_enc":
            return "warmup", True, rest[1:]
        return "warmup", False, rest

    if head == "input":
        if rest and rest[0] == "_enc":
            return "input", True, rest[1:]
        return "input", False, rest

    if head == "user":
        if rest and rest[0] == "_enc_workflows":
            return "workflow", True, rest[1:]
        if rest and rest[0] == "_enc":
            return "user", True, rest[1:]
        if len(rest) >= 2 and rest[0] == "default" and rest[1] == "workflows":
            return "workflow", False, rest[2:]
        return "user", False, rest

    return None


def _is_reserved_dir_collision(parent_segments: list[str], file_name: str) -> bool:
    """Detect a non-folder user file occupying a reserved managed directory name (§2.3)."""
    if not parent_segments:
        return False
    if len(parent_segments) == 1:
        top = parent_segments[0]
        if top in {"output", "workflows-archived", "warmup", "input"} and file_name == "_enc":
            return True
        if top == "user" and file_name in {"_enc", "_enc_workflows"}:
            return True
    return False


def _enumerate_scope_tree(
    storage: DriveStorage,
    subdir_fid: str,
    *,
    selected_categories: set[str],
    max_pages_per_folder: int = MAX_PREVIEW_PAGES_PER_FOLDER,
    max_total_files: int = MAX_PREVIEW_TOTAL_FILES,
) -> tuple[list[_ScannedFile], list[_EmptyFolderCandidate], list[dict[str, Any]], bool]:
    """Recursively enumerate all in-scope plaintext and encrypted objects directly from Drive API."""
    scanned: list[_ScannedFile] = []
    empty_dirs: list[_EmptyFolderCandidate] = []
    conflicts: list[dict[str, Any]] = []
    pagination_complete = True

    top_children, top_ok = _list_folder_children_strict(storage, subdir_fid, max_pages=max_pages_per_folder)
    if not top_ok:
        pagination_complete = False

    # Map top-level category roots present under <subdir>/
    top_folders: dict[str, dict[str, Any]] = {}
    for entry in top_children:
        name = str(entry.get("name") or "")
        if entry.get("mimeType") == FOLDER_MIME and name in _PROTECTED_TOP_DIRS:
            top_folders[name] = entry

    # Walk each relevant top-level root via DFS to also detect empty plaintext subdirectories.
    def _walk_folder(folder_id: str, parent_id: str, segs: list[str]) -> bool:
        """Return True if subtree contains at least one active non-folder file or non-empty child."""
        nonlocal pagination_complete
        if len(scanned) >= max_total_files:
            pagination_complete = False
            return True

        children, ok = _list_folder_children_strict(storage, folder_id, max_pages=max_pages_per_folder)
        if not ok:
            pagination_complete = False

        cls = _classify_folder_path(segs)
        has_any_content = False

        for entry in children:
            eid = str(entry.get("id") or "")
            ename = str(entry.get("name") or "")
            emime = str(entry.get("mimeType") or "application/octet-stream")
            if not eid or not ename:
                continue

            if emime == FOLDER_MIME:
                child_segs = [*segs, ename]
                child_cls = _classify_folder_path(child_segs)
                if child_cls is None:
                    continue
                child_cat, child_is_enc, _ = child_cls
                # Always recurse into `user/default` so we reach `user/default/workflows` even if `user` isn't selected!
                need_recurse = (
                    child_cat in selected_categories
                    or (child_segs == ["user", "default"] and "workflow" in selected_categories)
                )
                if not need_recurse:
                    has_any_content = True
                    continue
                child_has = _walk_folder(eid, folder_id, child_segs)
                if child_has:
                    has_any_content = True
                elif (
                    not child_is_enc
                    and child_cat in selected_categories
                    and len(child_segs) > 1
                    and child_segs != ["user", "default"]
                    and child_segs != ["user", "default", "workflows"]
                ):
                    empty_dirs.append(
                        _EmptyFolderCandidate(
                            category=child_cat,
                            folder_id=eid,
                            parent_id=folder_id,
                            relpath="/".join(child_segs),
                        )
                    )
                continue

            has_any_content = True
            if _is_reserved_dir_collision(segs, ename):
                conflicts.append(
                    {
                        "reason": "reserved_dir_name_collision",
                        "category": cls[0] if cls else "unknown",
                        "file_id": eid,
                        "relpath": "/".join([*segs, ename]),
                        "message": f"用户文件与受管保留目录重名：{'/'.join([*segs, ename])}",
                    }
                )
                continue

            if cls is None:
                continue
            cat, in_enc_dir, cat_rel_segs = cls
            if cat not in selected_categories:
                continue

            app_props = entry.get("appProperties") if isinstance(entry.get("appProperties"), dict) else {}
            is_enc_cand = in_enc_dir or drive_encrypted_reader.is_encrypted_drive_candidate(
                name=ename,
                parent_relpath="/".join(segs),
                app_properties=app_props,
            )
            if not is_enc_cand and _is_excluded_plaintext_name(ename):
                continue

            relpath = "/".join([*cat_rel_segs, ename]) if cat_rel_segs else ename
            try:
                fsize = max(0, int(entry.get("size") or 0))
            except (TypeError, ValueError):
                fsize = 0

            scanned.append(
                _ScannedFile(
                    category=cat,
                    file_id=eid,
                    name=ename,
                    parent_id=folder_id,
                    parent_relpath="/".join(segs),
                    relpath=relpath,
                    is_enc_candidate=is_enc_cand,
                    size=fsize,
                    md5=str(entry.get("md5Checksum")) if entry.get("md5Checksum") else None,
                    sha256=str(entry.get("sha256Checksum")) if entry.get("sha256Checksum") else None,
                    version=str(entry.get("version")) if entry.get("version") is not None else None,
                    head_revision_id=str(entry.get("headRevisionId")).strip() if entry.get("headRevisionId") else None,
                    mime=emime,
                    app_properties={str(k): str(v) for k, v in app_props.items()},
                    created_time=str(entry.get("createdTime")) if entry.get("createdTime") else None,
                    modified_time=str(entry.get("modifiedTime")) if entry.get("modifiedTime") else None,
                    raw_meta=dict(entry),
                )
            )
            if len(scanned) >= max_total_files:
                pagination_complete = False
                break

        return has_any_content

    needed_tops: list[str] = []
    if "output" in selected_categories:
        needed_tops.append("output")
    if "workflow" in selected_categories or "user" in selected_categories:
        needed_tops.append("user")
    if "archived" in selected_categories:
        needed_tops.append("workflows-archived")
    if "warmup" in selected_categories:
        needed_tops.append("warmup")
    if "input" in selected_categories:
        needed_tops.append("input")

    for top_name in needed_tops:
        top_entry = top_folders.get(top_name)
        if top_entry is not None:
            _walk_folder(str(top_entry["id"]), subdir_fid, [top_name])

    return scanned, empty_dirs, conflicts, pagination_complete


def _supersedes_matches_plaintext(
    sup: Any,
    plain: _ScannedFile,
    *,
    scope: VaultScope,
) -> bool:
    if not isinstance(sup, dict):
        return False
    if str(sup.get("file_id") or "") != plain.file_id:
        return False
    sup_scope = sup.get("scope_digest")
    if sup_scope and str(sup_scope) != scope.digest:
        return False
    sup_cat = sup.get("cat") or sup.get("category")
    if sup_cat and str(sup_cat) != plain.category:
        return False
    sup_rel = sup.get("relpath")
    if sup_rel and str(sup_rel) != plain.relpath:
        return False
    # Verify version / md5 / size proof has not drifted externally!
    sup_ver = sup.get("version") or sup.get("remote_version")
    if not supersedes_version_matches(plain.raw_meta, sup):
        return False
    sup_md5 = sup.get("md5") or sup.get("remote_md5")
    if sup_md5 and str(sup_md5).lower() != (plain.md5 or "").lower():
        return False
    sup_size = sup.get("size")
    if sup_size is not None and int(sup_size) != plain.size:
        return False
    return bool(sup_ver not in (None, "", "unversioned") or sup_md5)


# ---------------------------------------------------------------------------
# Preview Persistence & API (`create_migration_preview`)
# ---------------------------------------------------------------------------


def _preview_setting_id(preview_id: str) -> str:
    return f"{PREVIEW_KEY_PREFIX}{preview_id[:48]}"


def _prune_expired_previews(store: Store, owner_id: str, *, now: datetime) -> None:
    try:
        with store.db_lock(), store.Session.begin() as session:
            store.begin_immediate(session)
            rows = session.scalars(select(SettingRow).where(SettingRow.owner_id == owner_id)).all()
            for r in rows:
                if not str(r.id or "").startswith(PREVIEW_KEY_PREFIX):
                    continue
                data = r.data if isinstance(r.data, dict) else {}
                exp_raw = data.get("expires_at")
                if isinstance(exp_raw, str):
                    try:
                        exp_dt = datetime.fromisoformat(exp_raw.replace("Z", "+00:00"))
                        if exp_dt.tzinfo is None:
                            exp_dt = exp_dt.replace(tzinfo=timezone.utc)
                        if exp_dt <= now:
                            session.delete(r)
                    except ValueError:
                        session.delete(r)
    except Exception:
        pass


def create_migration_preview(
    repo: Repository,
    owner_id: str,
    *,
    direction: str,
    categories: list[str] | None = None,
    history_input_mode: str = HISTORY_INPUT_KEEP,
    account_id: str | None = None,
    subdir: str | None = None,
    drive: DriveStorage | None = None,
    vault: DriveVaultStore | None = None,
    preview_ttl_seconds: int = PREVIEW_TTL_SECONDS,
    max_pages_per_folder: int = MAX_PREVIEW_PAGES_PER_FOLDER,
    disk_usage_fn: Callable[[Path], Any] | None = None,
) -> dict[str, Any]:
    """Enumerate Drive directly and build a signed, time-bounded migration preview (§6.1)."""
    norm_dir = str(direction or "").strip().lower()
    if norm_dir not in VALID_DIRECTIONS:
        raise APIError("VALIDATION_ERROR", f"direction 必须为 {sorted(VALID_DIRECTIONS)} 之一", 422)

    norm_input_mode = str(history_input_mode or HISTORY_INPUT_KEEP).strip().lower()
    if norm_input_mode not in VALID_HISTORY_INPUT_MODES:
        raise APIError(
            "VALIDATION_ERROR",
            f"history_input_mode 必须为 {sorted(VALID_HISTORY_INPUT_MODES)} 之一",
            422,
        )

    if categories is None:
        selected_cats = set(ALL_CATEGORIES)
    else:
        if not isinstance(categories, list) or not categories:
            raise APIError("VALIDATION_ERROR", "categories 必须为非空类别列表", 422)
        selected_cats = {str(c).strip().lower() for c in categories if str(c).strip()}
        invalid_cats = selected_cats - VALID_CATEGORIES
        if invalid_cats:
            raise APIError("VALIDATION_ERROR", f"包含不支持的迁移类别：{sorted(invalid_cats)}", 422)

    scope, alias = drive_encryption_config.resolve_encryption_scope(
        repo,
        owner_id,
        account_id=account_id,
        subdir=subdir,
        require_connected=True,
    )
    assert scope is not None
    cfg = drive_encryption_config.load_encryption_config(repo.store, scope)
    vstore = vault if vault is not None else DriveVaultStore()

    blocking_reasons: list[dict[str, str]] = []
    warnings: list[str] = []
    target_key_id: str | None = None

    # Validate vault & policy preconditions by direction
    try:
        vst = vstore.get_status(scope)
    except (DriveVaultError, drive_crypto.InvalidKeyError) as exc:
        raise drive_encryption_config._translate_vault_error(exc) from exc

    if norm_dir in {DIRECTION_ENCRYPT, DIRECTION_REKEY}:
        if norm_dir == DIRECTION_ENCRYPT and not cfg["enabled"]:
            blocking_reasons.append(
                {
                    "code": "ENCRYPTION_NOT_ENABLED",
                    "message": "请先开启客户端加密开关（让新写入遵循加密策略），再执行存量加密迁移",
                }
            )
        if not vst.vault_present or not vst.active_key_id:
            blocking_reasons.append(
                {
                    "code": "NO_ACTIVE_KEY",
                    "message": "当前作用域尚未激活已确认备份的主密钥",
                }
            )
        else:
            active_info = next((k for k in vst.keys if k.key_id == vst.active_key_id), None)
            if active_info is None or not active_info.backup_confirmed:
                blocking_reasons.append(
                    {
                        "code": "KEY_BACKUP_UNCONFIRMED",
                        "message": "当前活动密钥尚未完成完整备份确认，禁止执行加密或换钥迁移",
                    }
                )
            else:
                target_key_id = vst.active_key_id
    else:  # DIRECTION_DECRYPT
        if not vst.vault_present:
            blocking_reasons.append(
                {
                    "code": "VAULT_MISSING",
                    "message": "缺少密钥环，无法解密回滚历史密文；请先导入备份密钥",
                }
            )
        warnings.append(
            "明文回滚后，受保护作品、工作流与输入的文件名、内容、提示词及预览将重新对 Google Drive 明文可见；请二次确认后再执行。"
        )

    is_idle, idle_code, idle_reason = drive_encryption_config.check_scope_idle(repo, scope)
    if not is_idle:
        blocking_reasons.append(
            {
                "code": idle_code or "ACTIVE_SESSION_CONFLICT",
                "message": idle_reason or "当前存在活跃会话或任务，无法执行迁移",
            }
        )

    owns_drive = drive is None
    storage = drive or DriveStorage(
        {"id": f"enc-preview-{uuid.uuid4().hex[:8]}", "owner_id": owner_id},
        repo,
        account_id=None if scope.drive_account_id == "default" else scope.drive_account_id,
    )
    try:
        assert_drive_account_matches(storage, scope.drive_account_id)
        quota = _fetch_drive_quota_safe(storage)
        _owner_fid, subdir_fid = _resolve_scope_root_readonly(storage, scope)

        if subdir_fid is None:
            scanned: list[_ScannedFile] = []
            empty_dirs: list[_EmptyFolderCandidate] = []
            conflicts: list[dict[str, Any]] = []
            pagination_complete = True
        else:
            scanned, empty_dirs, conflicts, pagination_complete = _enumerate_scope_tree(
                storage,
                subdir_fid,
                selected_categories=selected_cats,
                max_pages_per_folder=max_pages_per_folder,
            )

        if not pagination_complete:
            blocking_reasons.append(
                {
                    "code": "INCOMPLETE_ENUMERATION",
                    "message": "Drive 目录列举分页未完整完成，已禁止确认迁移，请缩小范围或稍后重试",
                }
            )

        # Inspect headers of all encrypted candidates via DriveEncryptedReader (concurrency 4)
        enc_candidates = [sf for sf in scanned if sf.is_enc_candidate]
        plain_files = [sf for sf in scanned if not sf.is_enc_candidate]

        reader = DriveEncryptedReader(vault=vstore)
        header_results = reader.inspect_headers_batch(
            storage,
            scope,
            [
                RemoteObjectMeta.from_drive_dict(sf.raw_meta, parent_relpath=sf.parent_relpath)
                for sf in enc_candidates
            ],
            use_cache=False,
        )

        readable_enc: list[tuple[_ScannedFile, Any]] = []
        missing_keys: list[dict[str, Any]] = []
        unreadable_files: list[dict[str, Any]] = []

        for sf, hres in zip(enc_candidates, header_results, strict=True):
            if hres.readable and hres.metadata is not None:
                readable_enc.append((sf, hres))
            elif hres.status == drive_encrypted_reader.STATUS_MISSING_KEY:
                missing_keys.append(
                    {
                        "file_id": sf.file_id,
                        "category": sf.category,
                        "key_id": hres.key_id,
                        "name": sf.name,
                        "parent_relpath": sf.parent_relpath,
                    }
                )
            else:
                unreadable_files.append(
                    {
                        "file_id": sf.file_id,
                        "category": sf.category,
                        "status": hres.status,
                        "error_code": hres.error_code,
                        "reason": hres.reason,
                        "name": sf.name,
                        "parent_relpath": sf.parent_relpath,
                    }
                )

        if norm_dir == DIRECTION_DECRYPT and (missing_keys or unreadable_files):
            blocking_reasons.append(
                {
                    "code": "DECRYPT_UNREADABLE_SOURCES",
                    "message": (
                        f"解密回滚要求所选范围内全部密文可读：发现 {len(missing_keys)} 个缺钥文件、"
                        f"{len(unreadable_files)} 个不可读/损坏文件，请先导入缺失密钥或排查异常对象"
                    ),
                }
            )

        # Build non-output coexistence maps keyed by (category, canonical_collision_key(relpath))
        plain_by_canon: dict[tuple[str, str], list[_ScannedFile]] = {}
        for pf in plain_files:
            if pf.category == "output":
                continue
            try:
                norm_rel = drive_crypto.validate_relpath(pf.category, pf.relpath)
                ckey = (pf.category, drive_crypto.canonical_collision_key(norm_rel))
                plain_by_canon.setdefault(ckey, []).append(pf)
            except drive_crypto.FormatError as exc:
                conflicts.append(
                    {
                        "reason": "invalid_relpath",
                        "category": pf.category,
                        "file_id": pf.file_id,
                        "relpath": pf.relpath,
                        "message": f"明文路径不合法：{exc}",
                    }
                )

        enc_by_canon: dict[tuple[str, str], list[tuple[_ScannedFile, Any]]] = {}
        for sf, hres in readable_enc:
            if sf.category == "output":
                continue
            ckey = (sf.category, drive_crypto.canonical_collision_key(hres.metadata.relpath))
            enc_by_canon.setdefault(ckey, []).append((sf, hres))

        superseded_plain_ids: set[str] = set()
        coexistence_conflict_ids: set[str] = set()

        for ckey, p_list in plain_by_canon.items():
            if len(p_list) > 1:
                for pf in p_list:
                    coexistence_conflict_ids.add(pf.file_id)
                conflicts.append(
                    {
                        "reason": "plaintext_path_collision",
                        "category": ckey[0],
                        "file_ids": [p.file_id for p in p_list],
                        "relpaths": [p.relpath for p in p_list],
                        "message": f"同逻辑路径存在多个明文文件碰撞（大小写或 Unicode 规范化冲突）：{p_list[0].relpath}",
                    }
                )
            e_list = enc_by_canon.get(ckey) or []
            if not e_list:
                continue
            if len(e_list) > 1:
                for pf in p_list:
                    coexistence_conflict_ids.add(pf.file_id)
                for ef, _ in e_list:
                    coexistence_conflict_ids.add(ef.file_id)
                conflicts.append(
                    {
                        "reason": "multiple_encrypted_candidates",
                        "category": ckey[0],
                        "file_ids": [ef.file_id for ef, _ in e_list],
                        "relpath": e_list[0][1].metadata.relpath,
                        "message": f"同逻辑路径存在多个密文副本，请人工解决冲突：{e_list[0][1].metadata.relpath}",
                    }
                )
                continue
            ef, hres = e_list[0]
            sup = hres.metadata.raw.get("supersedes")
            for pf in p_list:
                if _supersedes_matches_plaintext(sup, pf, scope=scope):
                    superseded_plain_ids.add(pf.file_id)
                    conflicts.append(
                        {
                            "reason": "superseded_legacy_plaintext",
                            "category": pf.category,
                            "file_id": pf.file_id,
                            "superseded_by_file_id": ef.file_id,
                            "relpath": pf.relpath,
                            "message": f"旧明文已被新密文替代（不会覆盖新密文）：{pf.relpath}",
                        }
                    )
                else:
                    coexistence_conflict_ids.add(pf.file_id)
                    coexistence_conflict_ids.add(ef.file_id)
                    conflicts.append(
                        {
                            "reason": "coexistence_conflict",
                            "category": pf.category,
                            "plaintext_file_id": pf.file_id,
                            "encrypted_file_id": ef.file_id,
                            "relpath": pf.relpath,
                            "message": f"同路径明密文共存且替代证明失效或外部已修改：{pf.relpath}",
                        }
                    )

        # Build candidate manifest by direction
        candidates: list[dict[str, Any]] = []
        skipped_history_input_count = 0
        per_category: dict[str, dict[str, int]] = {
            cat: {
                "count": 0,
                "plain_bytes": 0,
                "estimated_extra_cloud_bytes": 0,
                "already_target_count": 0,
            }
            for cat in ALL_CATEGORIES
            if cat in selected_cats
        }

        if norm_dir == DIRECTION_ENCRYPT:
            for pf in plain_files:
                if pf.file_id in superseded_plain_ids or pf.file_id in coexistence_conflict_ids:
                    continue
                try:
                    norm_rel = drive_crypto.validate_relpath(pf.category, pf.relpath)
                except drive_crypto.FormatError:
                    continue

                if pf.category == "input":
                    if norm_input_mode == HISTORY_INPUT_KEEP:
                        skipped_history_input_count += 1
                        continue
                    if norm_input_mode == HISTORY_INPUT_TRASH:
                        candidates.append(
                            {
                                "action": "trash_input",
                                "category": pf.category,
                                "old_file_id": pf.file_id,
                                "source_version": pf.version,
                                "source_head_revision_id": pf.head_revision_id,
                                "source_name": pf.name,
                                "source_parent_id": pf.parent_id,
                                "source_digest": pf.md5,
                                "source_sha256": pf.sha256,
                                "source_size": pf.size,
                                "relpath": norm_rel,
                                "mime": pf.mime,
                                "plain_size": pf.size,
                                "estimated_extra_cloud_bytes": 0,
                                "created_time": pf.created_time,
                                "modified_time": pf.modified_time,
                            }
                        )
                        per_category[pf.category]["count"] += 1
                        per_category[pf.category]["plain_bytes"] += pf.size
                        continue

                extra_bytes = estimate_encrypted_container_size_conservative(
                    pf.size, category=pf.category, mime=pf.mime, relpath=norm_rel
                )
                candidates.append(
                    {
                        "action": "encrypt",
                        "category": pf.category,
                        "old_file_id": pf.file_id,
                        "source_version": pf.version,
                        "source_head_revision_id": pf.head_revision_id,
                        "source_name": pf.name,
                        "source_parent_id": pf.parent_id,
                        "source_digest": pf.md5,
                        "source_sha256": pf.sha256,
                        "source_size": pf.size,
                        "relpath": norm_rel,
                        "mime": pf.mime,
                        "plain_size": pf.size,
                        "estimated_extra_cloud_bytes": extra_bytes,
                        "created_time": pf.created_time,
                        "modified_time": pf.modified_time,
                    }
                )
                per_category[pf.category]["count"] += 1
                per_category[pf.category]["plain_bytes"] += pf.size
                per_category[pf.category]["estimated_extra_cloud_bytes"] += extra_bytes

            for sf, _hres in readable_enc:
                if sf.category in per_category:
                    per_category[sf.category]["already_target_count"] += 1

        elif norm_dir == DIRECTION_REKEY:
            for sf, hres in readable_enc:
                if sf.file_id in coexistence_conflict_ids:
                    continue
                if target_key_id and hres.key_id == target_key_id:
                    per_category[sf.category]["already_target_count"] += 1
                    continue
                extra_bytes = estimate_rekey_container_size_conservative(
                    plain_size=hres.metadata.plain_size,
                    known_source_cipher_size=hres.expected_file_length or sf.size,
                    category=hres.metadata.cat,
                    mime=hres.metadata.mime,
                    relpath=hres.metadata.relpath,
                )
                candidates.append(
                    {
                        "action": "rekey",
                        "category": hres.metadata.cat,
                        "old_file_id": sf.file_id,
                        "source_version": sf.version,
                        "source_head_revision_id": sf.head_revision_id,
                        "source_name": sf.name,
                        "source_parent_id": sf.parent_id,
                        "source_digest": sf.md5,
                        "source_sha256": sf.sha256,
                        "source_size": sf.size,
                        "source_key_id": hres.key_id,
                        "relpath": hres.metadata.relpath,
                        "mime": hres.metadata.mime,
                        "plain_size": hres.metadata.plain_size,
                        "plain_sha256": hres.metadata.plain_sha256,
                        "estimated_extra_cloud_bytes": extra_bytes,
                        "created_time": sf.created_time,
                        "modified_time": sf.modified_time,
                    }
                )
                per_category[sf.category]["count"] += 1
                per_category[sf.category]["plain_bytes"] += hres.metadata.plain_size
                per_category[sf.category]["estimated_extra_cloud_bytes"] += extra_bytes

        elif norm_dir == DIRECTION_DECRYPT:
            # Also check plaintext target collisions for outputs and non-outputs!
            plain_output_paths: set[str] = {
                drive_crypto.canonical_collision_key(pf.relpath)
                for pf in plain_files
                if pf.category == "output"
            }
            seen_decrypt_targets: dict[tuple[str, str], str] = {}
            for sf, hres in readable_enc:
                if sf.file_id in coexistence_conflict_ids:
                    continue
                cat = hres.metadata.cat
                rel = hres.metadata.relpath
                ckey_str = drive_crypto.canonical_collision_key(rel)
                if cat == "output" and ckey_str in plain_output_paths:
                    conflicts.append(
                        {
                            "reason": "decrypt_target_exists",
                            "category": cat,
                            "file_id": sf.file_id,
                            "relpath": rel,
                            "message": f"解密目标路径已存在同名明文文件（禁止覆盖）：output/{rel}",
                        }
                    )
                    continue
                if cat != "output" and (cat, ckey_str) in plain_by_canon:
                    conflicts.append(
                        {
                            "reason": "decrypt_target_exists",
                            "category": cat,
                            "file_id": sf.file_id,
                            "relpath": rel,
                            "message": f"解密目标路径已存在同名明文文件（禁止覆盖）：{cat}/{rel}",
                        }
                    )
                    continue
                if (cat, ckey_str) in seen_decrypt_targets:
                    conflicts.append(
                        {
                            "reason": "decrypt_duplicate_target",
                            "category": cat,
                            "file_ids": [seen_decrypt_targets[(cat, ckey_str)], sf.file_id],
                            "relpath": rel,
                            "message": f"多个密文映射到同一解密路径（禁止覆盖）：{cat}/{rel}",
                        }
                    )
                    continue
                seen_decrypt_targets[(cat, ckey_str)] = sf.file_id

                extra_bytes = max(0, int(hres.metadata.plain_size))
                candidates.append(
                    {
                        "action": "decrypt",
                        "category": cat,
                        "old_file_id": sf.file_id,
                        "source_version": sf.version,
                        "source_head_revision_id": sf.head_revision_id,
                        "source_name": sf.name,
                        "source_parent_id": sf.parent_id,
                        "source_digest": sf.md5,
                        "source_sha256": sf.sha256,
                        "source_size": sf.size,
                        "source_key_id": hres.key_id,
                        "relpath": rel,
                        "mime": hres.metadata.mime,
                        "plain_size": hres.metadata.plain_size,
                        "plain_sha256": hres.metadata.plain_sha256,
                        "estimated_extra_cloud_bytes": extra_bytes,
                        "created_time": sf.created_time,
                        "modified_time": sf.modified_time,
                    }
                )
                per_category[sf.category]["count"] += 1
                per_category[sf.category]["plain_bytes"] += hres.metadata.plain_size
                per_category[sf.category]["estimated_extra_cloud_bytes"] += extra_bytes

        total_files = len(candidates)
        total_plain_bytes = sum(int(c["plain_size"]) for c in candidates)
        total_extra_cloud_bytes = sum(int(c["estimated_extra_cloud_bytes"]) for c in candidates)
        max_single_file_need = max(
            (int(c["source_size"]) + int(c["estimated_extra_cloud_bytes"]) for c in candidates),
            default=0,
        )

        quota_available = quota.get("available")
        quota_sufficient = True if quota_available is None else (quota_available >= total_extra_cloud_bytes)
        if not quota_sufficient:
            warnings.append(
                f"Google Drive 剩余配额（{quota_available} B）小于本次预计额外占用（{total_extra_cloud_bytes} B，含回收站保留原件）；"
                "系统绝不会自动清空回收站，执行过程中配额不足时将自动暂停并支持分批完成。"
            )

        vps_disk_ok, vps_disk_free = _check_vps_disk_budget(
            staging_root_dir(),
            required_bytes=max_single_file_need,
            disk_usage_fn=disk_usage_fn,
        )
        if not vps_disk_ok:
            warnings.append(
                f"VPS 本地可用磁盘空间（{vps_disk_free} B）不足以容纳最大单文件暂存与安全余量；执行到该文件时将暂停。"
            )

        if norm_dir == DIRECTION_ENCRYPT and norm_input_mode == HISTORY_INPUT_TRASH:
            warnings.append(
                "已选择将历史明文 input/ 移入回收站：此操作需要独立显式清理授权（confirm_trash_history_input=true）。"
            )
        if empty_dirs:
            warnings.append(
                f"检测到 {len(empty_dirs)} 个遗留空明文子目录；清理空目录需单独确认，且仅在复核为空后移入回收站。"
            )
        warnings.append(
            "迁移仅会将已验证替换的原件移入 Google Drive 回收站（永不永久删除），回收站内原件仍占云端配额。"
        )

        now = utcnow()
        expires_at = now + timedelta(seconds=max(60, int(preview_ttl_seconds)))
        preview_id = f"mprev_{uuid.uuid4().hex[:24]}"
        confirmable = len(blocking_reasons) == 0 and pagination_complete

        empty_dir_dicts = [
            {
                "category": ed.category,
                "folder_id": ed.folder_id,
                "parent_id": ed.parent_id,
                "relpath": ed.relpath,
            }
            for ed in empty_dirs
        ]

        stored_preview = {
            "kind": "drive_encryption_migration_preview",
            "preview_id": preview_id,
            "scope": scope.to_dict(),
            "scope_digest": scope.digest,
            "drive_account_alias": alias,
            "direction": norm_dir,
            "policy_version": cfg["policy_version"],
            "target_key_id": target_key_id,
            "categories": sorted(selected_cats),
            "history_input_mode": norm_input_mode,
            "pagination_complete": pagination_complete,
            "confirmable": confirmable,
            "blocking_reasons": blocking_reasons,
            "candidates": candidates,
            "empty_dirs": empty_dir_dicts,
            "conflicts": conflicts,
            "missing_keys": missing_keys,
            "unreadable_files": unreadable_files,
            "skipped_history_input_count": skipped_history_input_count,
            "per_category": per_category,
            "total_files": total_files,
            "total_plain_bytes": total_plain_bytes,
            "estimated_extra_cloud_bytes": total_extra_cloud_bytes,
            "quota": {**quota, "sufficient": quota_sufficient},
            "vps_disk": {
                "free_bytes": vps_disk_free,
                "max_single_file_required_bytes": max_single_file_need,
                "safety_margin_bytes": DEFAULT_VPS_DISK_SAFETY_MARGIN_BYTES,
                "sufficient": vps_disk_ok,
            },
            "warnings": warnings,
            "created_at": utc_isoformat(now),
            "expires_at": utc_isoformat(expires_at),
        }

        _prune_expired_previews(repo.store, owner_id, now=now)
        repo.store.create("settings", owner_id, stored_preview, record_id=_preview_setting_id(preview_id))

        return {
            "preview_id": preview_id,
            "scope": {**scope.to_dict(), "drive_account_alias": alias, "scope_digest": scope.digest},
            "direction": norm_dir,
            "policy_version": cfg["policy_version"],
            "target_key_id": target_key_id,
            "categories": sorted(selected_cats),
            "history_input_mode": norm_input_mode,
            "pagination_complete": pagination_complete,
            "confirmable": confirmable,
            "blocking_reasons": blocking_reasons,
            "total_files": total_files,
            "total_plain_bytes": total_plain_bytes,
            "estimated_extra_cloud_bytes": total_extra_cloud_bytes,
            "skipped_history_input_count": skipped_history_input_count,
            "per_category": per_category,
            "conflicts": conflicts,
            "missing_keys": missing_keys,
            "unreadable_files": unreadable_files,
            "empty_dirs": empty_dir_dicts,
            "quota": stored_preview["quota"],
            "vps_disk": stored_preview["vps_disk"],
            "warnings": warnings,
            "created_at": stored_preview["created_at"],
            "expires_at": stored_preview["expires_at"],
        }
    finally:
        if owns_drive and storage._owns_client:
            storage.client.close()


# ---------------------------------------------------------------------------
# Start, Query, and Control Migration Jobs (§6.1 / §9.1 / §9.2)
# ---------------------------------------------------------------------------


def _serialize_item(row: DriveEncryptionItemRow) -> dict[str, Any]:
    """Serialize a single migration item. NEVER exposes ``upload_session_ref`` or secrets."""
    meta = dict(row.meta_json or {})
    meta.pop("upload_session_ref", None)
    return {
        "id": row.id,
        "job_id": row.job_id,
        "category": row.category,
        "action": meta.get("action") or "migrate",
        "old_file_id": row.old_file_id,
        "source_version": row.source_version,
        "source_parent_id": row.source_parent_id,
        "new_file_id": row.new_file_id,
        "target_version": row.target_version,
        "target_path": row.target_path,
        "relpath": meta.get("relpath"),
        "plain_size": row.plain_size,
        "plain_sha256": row.plain_sha256,
        "target_size": row.target_size,
        "confirmed_offset": int(row.confirmed_offset or 0),
        "checkpoint": row.checkpoint,
        "state": row.state,
        "error_code": row.error_code,
        "error_message": meta.get("error_message"),
        "created_at": utc_isoformat(row.created_at),
        "updated_at": utc_isoformat(row.updated_at),
    }


def serialize_migration_job(
    job: DriveEncryptionJobRow,
    items: list[DriveEncryptionItemRow] | None = None,
    *,
    include_items: bool = True,
) -> dict[str, Any]:
    """Serialize a migration job safely (guaranteed zero ``upload_session_ref`` / key leakage)."""
    progress = dict(job.progress_json or {})
    if items is not None:
        progress = _compute_progress(
            items,
            extra={
                k: v
                for k, v in progress.items()
                if k
                in {
                    "pause_reason",
                    "pause_message",
                    "empty_dirs_trashed",
                    "empty_dirs_skipped",
                    "remaining_plaintext_warning",
                    "trash_retention_notice",
                }
            },
        )
    resumable = job.state in {JOB_STATE_QUEUED, JOB_STATE_PAUSED} or (
        job.state in {JOB_STATE_PARTIAL, JOB_STATE_FAILED} and int(progress.get("failed_items") or 0) > 0
    )
    out: dict[str, Any] = {
        "id": job.id,
        "owner_id": job.owner_id,
        "account_id": job.account_id,
        "subdir": job.subdir,
        "direction": job.direction,
        "preview_id": job.preview_id,
        "policy_version": job.policy_version,
        "target_key_id": job.target_key_id,
        "state": job.state,
        "resumable": resumable,
        "progress": progress,
        "created_at": utc_isoformat(job.created_at),
        "updated_at": utc_isoformat(job.updated_at),
    }
    if include_items and items is not None:
        out["items"] = [_serialize_item(it) for it in items]
    return out


def start_migration_job(
    repo: Repository,
    owner_id: str,
    *,
    preview_id: str,
    confirmed: bool,
    idempotency_key: str,
    confirm_plaintext_exposure: bool = False,
    confirm_trash_history_input: bool = False,
    confirm_trash_empty_dirs: bool = False,
    empty_dir_ids: list[str] | None = None,
    selected_file_ids: list[str] | None = None,
    account_id: str | None = None,
    subdir: str | None = None,
    vault: DriveVaultStore | None = None,
) -> tuple[dict[str, Any], bool]:
    """Validate preview & preconditions, then atomically create a queued migration job.

    Returns ``(serialized_job, created_new)``.
    """
    if confirmed is not True:
        raise APIError("CONFIRMATION_REQUIRED", "启动存量迁移必须显式确认（confirmed=true）", 422)
    idem = str(idempotency_key or "").strip()
    if not idem or len(idem) > 200:
        raise APIError("IDEMPOTENCY_KEY_REQUIRED", "必须提供有效的 Idempotency-Key（1–200 字符）", 422)
    prev_id = str(preview_id or "").strip()
    if not prev_id:
        raise APIError("VALIDATION_ERROR", "缺少 preview_id", 422)

    scope, _ = drive_encryption_config.resolve_encryption_scope(
        repo, owner_id, account_id=account_id, subdir=subdir, require_connected=True
    )
    assert scope is not None
    vstore = vault if vault is not None else DriveVaultStore()
    store = repo.store

    with store.admission_lock(timeout=2.0) as acquired:
        if not acquired:
            raise APIError("CONFLICT", "系统正在处理其他并发准入或配置变更，请稍后重试", 409)

        # 1. Idempotency check within (owner_id, account_id, subdir, idempotency_key)
        with store.db_lock(), store.Session() as session:
            existing_job = session.scalar(
                select(DriveEncryptionJobRow).where(
                    DriveEncryptionJobRow.owner_id == scope.owner_id,
                    DriveEncryptionJobRow.account_id == scope.drive_account_id,
                    DriveEncryptionJobRow.subdir == scope.native_drive_subdir,
                    DriveEncryptionJobRow.idempotency_key == idem,
                )
            )
            if existing_job is not None:
                if existing_job.preview_id != prev_id:
                    raise APIError(
                        "IDEMPOTENCY_CONFLICT",
                        "该 Idempotency-Key 已绑定其他迁移预览批次",
                        409,
                    )
                items = session.scalars(
                    select(DriveEncryptionItemRow)
                    .where(DriveEncryptionItemRow.job_id == existing_job.id)
                    .order_by(DriveEncryptionItemRow.created_at.asc(), DriveEncryptionItemRow.id.asc())
                ).all()
                return serialize_migration_job(existing_job, items), False

        # 2. Load and strictly verify preview snapshot
        prev = store.get("settings", _preview_setting_id(prev_id), owner_id)
        if not isinstance(prev, dict) or prev.get("preview_id") != prev_id:
            raise APIError("PREVIEW_NOT_FOUND", "迁移预览不存在或已过期，请重新生成预览", 404)
        if prev.get("scope_digest") != scope.digest:
            raise APIError("PREVIEW_SCOPE_MISMATCH", "迁移预览与当前作用域不匹配，请重新生成预览", 409)

        exp_raw = str(prev.get("expires_at") or "")
        try:
            exp_dt = datetime.fromisoformat(exp_raw.replace("Z", "+00:00"))
            if exp_dt.tzinfo is None:
                exp_dt = exp_dt.replace(tzinfo=timezone.utc)
        except ValueError as exc:
            raise APIError("PREVIEW_EXPIRED", "迁移预览已损坏或过期，请重新生成预览", 409) from exc
        if exp_dt <= utcnow():
            raise APIError("PREVIEW_EXPIRED", "迁移预览已过期，请重新生成预览", 409)

        if prev.get("pagination_complete") is not True or prev.get("confirmable") is not True:
            raise APIError(
                "PREVIEW_NOT_CONFIRMABLE",
                "当前预览存在未解决的阻塞项或分页不完整，禁止确认启动迁移",
                409,
                detail={"blocking_reasons": prev.get("blocking_reasons") or []},
            )

        direction = str(prev.get("direction") or "")
        if direction not in VALID_DIRECTIONS:
            raise APIError("PREVIEW_INVALID", "迁移预览方向无效", 409)

        # 3. Verify policy_version & vault state have not drifted since preview
        cfg = drive_encryption_config.load_encryption_config(store, scope)
        if cfg["policy_version"] != int(prev.get("policy_version", -1)):
            raise APIError(
                "POLICY_VERSION_CONFLICT",
                "加密配置版本在预览后已变化，请重新生成迁移预览",
                409,
            )

        try:
            vst = vstore.get_status(scope)
        except (DriveVaultError, drive_crypto.InvalidKeyError) as exc:
            raise drive_encryption_config._translate_vault_error(exc) from exc

        target_key_id = prev.get("target_key_id")
        if direction in {DIRECTION_ENCRYPT, DIRECTION_REKEY}:
            if direction == DIRECTION_ENCRYPT and not cfg["enabled"]:
                raise APIError("ENCRYPTION_NOT_ENABLED", "客户端加密已关闭，请先开启后再迁移", 409)
            if not vst.vault_present or not vst.active_key_id or vst.active_key_id != target_key_id:
                raise APIError("KEY_VERSION_CHANGED", "活动密钥在预览后已变化，请重新生成预览", 409)
            active_info = next((k for k in vst.keys if k.key_id == vst.active_key_id), None)
            if active_info is None or not active_info.backup_confirmed:
                raise APIError("KEY_BACKUP_UNCONFIRMED", "活动密钥尚未完成备份确认", 409)
        elif direction == DIRECTION_DECRYPT:
            if confirm_plaintext_exposure is not True:
                raise APIError(
                    "PLAINTEXT_EXPOSURE_CONFIRMATION_REQUIRED",
                    "明文解密回滚会重新将文件名、内容、提示词与预览暴露给 Google Drive，必须显式确认 confirm_plaintext_exposure=true",
                    422,
                )
            if not vst.vault_present:
                raise APIError("VAULT_MISSING", "密钥环缺失，无法执行解密回滚", 409)

        # 4. Validate optional history_input trash & empty_dir authorizations (never expand preview scope!)
        all_candidates = list(prev.get("candidates") or [])
        if selected_file_ids is not None:
            if not isinstance(selected_file_ids, list):
                raise APIError("VALIDATION_ERROR", "selected_file_ids 必须为数组", 422)
            preview_ids = {str(c.get("old_file_id")) for c in all_candidates}
            req_ids = [str(fid).strip() for fid in selected_file_ids if str(fid).strip()]
            outside = [fid for fid in req_ids if fid not in preview_ids]
            if outside:
                raise APIError(
                    "PREVIEW_SCOPE_EXPANSION_FORBIDDEN",
                    "所选文件包含不在预览清单中的项目，禁止扩大范围，请重新预览",
                    409,
                )
            req_set = set(req_ids)
            chosen_candidates = [c for c in all_candidates if str(c.get("old_file_id")) in req_set]
        else:
            chosen_candidates = all_candidates

        has_trash_input = any(str(c.get("action") or "") == "trash_input" for c in chosen_candidates)
        if has_trash_input and confirm_trash_history_input is not True:
            raise APIError(
                "TRASH_INPUT_CONFIRMATION_REQUIRED",
                "将历史明文 input/ 移入回收站需要独立显式清理授权（confirm_trash_history_input=true）",
                422,
            )

        preview_empty_by_id = {
            str(d["folder_id"]): d
            for d in (prev.get("empty_dirs") or [])
            if isinstance(d, dict) and d.get("folder_id")
        }
        authorized_empty_dirs: list[dict[str, Any]] = []
        if empty_dir_ids:
            if confirm_trash_empty_dirs is not True:
                raise APIError(
                    "TRASH_EMPTY_DIRS_CONFIRMATION_REQUIRED",
                    "将遗留空明文目录移入回收站需要单独确认（confirm_trash_empty_dirs=true）",
                    422,
                )
            for fid in empty_dir_ids:
                fid_s = str(fid).strip()
                if fid_s not in preview_empty_by_id:
                    raise APIError(
                        "PREVIEW_SCOPE_EXPANSION_FORBIDDEN",
                        f"空目录 {fid_s} 不在当前预览清单中，请重新预览",
                        409,
                    )
                authorized_empty_dirs.append(preview_empty_by_id[fid_s])

        # 5. Idle / mutual exclusion check (no active session, lease, job, migration, or cleanup!)
        is_idle, idle_code, idle_reason = drive_encryption_config.check_scope_idle(repo, scope)
        if not is_idle:
            raise APIError(
                idle_code or "ACTIVE_SESSION_CONFLICT",
                idle_reason or "当前存在活跃会话或任务，无法启动迁移",
                409,
            )

        # 6. Persist Job + Items atomically
        now = utcnow()
        job_id = f"mjob_{uuid.uuid4().hex[:24]}"
        scope_json = {
            "scope": scope.to_dict(),
            "scope_digest": scope.digest,
            "categories": list(prev.get("categories") or []),
            "history_input_mode": prev.get("history_input_mode") or HISTORY_INPUT_KEEP,
            "confirm_trash_history_input": bool(confirm_trash_history_input),
            "confirm_plaintext_exposure": bool(confirm_plaintext_exposure),
            "authorized_empty_dirs": authorized_empty_dirs,
            "skipped_history_input_count": int(prev.get("skipped_history_input_count") or 0),
            "preview_conflicts_count": len(prev.get("conflicts") or []),
        }
        job_row = DriveEncryptionJobRow(
            id=job_id,
            owner_id=scope.owner_id,
            account_id=scope.drive_account_id,
            subdir=scope.native_drive_subdir,
            direction=direction,
            preview_id=prev_id,
            idempotency_key=idem,
            policy_version=cfg["policy_version"],
            target_key_id=str(target_key_id) if target_key_id else None,
            scope_json=scope_json,
            state=JOB_STATE_QUEUED,
            progress_json={},
            lease_token=None,
            lease_until=None,
            version=0,
            created_at=now,
            updated_at=now,
        )
        item_rows: list[DriveEncryptionItemRow] = []
        for cand in chosen_candidates:
            item_rows.append(
                DriveEncryptionItemRow(
                    id=f"mitm_{uuid.uuid4().hex[:24]}",
                    job_id=job_id,
                    category=str(cand["category"]),
                    old_file_id=str(cand["old_file_id"]),
                    source_version=str(cand["source_version"]) if cand.get("source_version") is not None else None,
                    source_parent_id=str(cand["source_parent_id"]) if cand.get("source_parent_id") else None,
                    source_digest=str(cand["source_digest"]) if cand.get("source_digest") else None,
                    new_file_id=None,
                    target_version=None,
                    target_path=None,
                    plain_size=int(cand.get("plain_size") or 0),
                    plain_sha256=str(cand["plain_sha256"]) if cand.get("plain_sha256") else None,
                    target_digest=None,
                    target_size=None,
                    staged_path=None,
                    upload_session_ref=None,
                    confirmed_offset=0,
                    checkpoint="pending",
                    state=ITEM_STATE_PENDING,
                    error_code=None,
                    meta_json={
                        "action": str(cand.get("action") or direction),
                        "relpath": str(cand.get("relpath") or ""),
                        "mime": str(cand.get("mime") or "application/octet-stream"),
                        "source_size": int(cand.get("source_size") or 0),
                        "source_head_revision_id": cand.get("source_head_revision_id"),
                        "source_name": cand.get("source_name"),
                        "source_sha256": cand.get("source_sha256"),
                        "source_key_id": cand.get("source_key_id"),
                        "estimated_extra_cloud_bytes": int(cand.get("estimated_extra_cloud_bytes") or 0),
                        "created_time": cand.get("created_time"),
                        "modified_time": cand.get("modified_time"),
                    },
                    created_at=now,
                    updated_at=now,
                )
            )
        job_row.progress_json = _compute_progress(item_rows)

        with store.db_lock(), store.Session.begin() as session:
            store.begin_immediate(session)
            session.add(job_row)
            for it in item_rows:
                session.add(it)

        return serialize_migration_job(job_row, item_rows), True


def get_migration_job(
    store_or_repo: Store | Repository,
    owner_id: str,
    job_id: str,
    *,
    include_items: bool = True,
) -> dict[str, Any]:
    store = getattr(store_or_repo, "store", store_or_repo)
    with store.db_lock(), store.Session() as session:
        job = session.scalar(
            select(DriveEncryptionJobRow).where(
                DriveEncryptionJobRow.id == job_id,
                DriveEncryptionJobRow.owner_id == owner_id,
            )
        )
        if job is None:
            raise APIError("NOT_FOUND", "找不到指定的加密迁移任务", 404)
        items = (
            session.scalars(
                select(DriveEncryptionItemRow)
                .where(DriveEncryptionItemRow.job_id == job.id)
                .order_by(DriveEncryptionItemRow.created_at.asc(), DriveEncryptionItemRow.id.asc())
            ).all()
            if include_items
            else None
        )
        return serialize_migration_job(job, items, include_items=include_items)


def list_migration_jobs(
    store_or_repo: Store | Repository,
    owner_id: str,
    *,
    account_id: str | None = None,
    subdir: str | None = None,
    limit: int = 20,
) -> list[dict[str, Any]]:
    store = getattr(store_or_repo, "store", store_or_repo)
    with store.db_lock(), store.Session() as session:
        stmt = select(DriveEncryptionJobRow).where(DriveEncryptionJobRow.owner_id == owner_id)
        if account_id:
            stmt = stmt.where(DriveEncryptionJobRow.account_id == account_id)
        if subdir:
            stmt = stmt.where(DriveEncryptionJobRow.subdir == subdir)
        stmt = stmt.order_by(DriveEncryptionJobRow.created_at.desc()).limit(max(1, min(int(limit), 100)))
        jobs = session.scalars(stmt).all()
        return [serialize_migration_job(j, include_items=False) for j in jobs]


def control_migration_job(
    repo: Repository,
    owner_id: str,
    job_id: str,
    *,
    action: str,
) -> dict[str, Any]:
    """Pause, resume, retry-failed, or cancel a migration job with owner & state-transition checks (§9.2)."""
    norm_action = str(action or "").strip().lower()
    if norm_action not in {"pause", "resume", "retry-failed", "cancel"}:
        raise APIError("VALIDATION_ERROR", f"不支持的任务操作：{action}", 422)

    store = repo.store
    with store.db_lock(), store.Session.begin() as session:
        store.begin_immediate(session)
        job = session.scalar(
            select(DriveEncryptionJobRow).where(
                DriveEncryptionJobRow.id == job_id,
                DriveEncryptionJobRow.owner_id == owner_id,
            ).with_for_update()
        )
        if job is None:
            raise APIError("NOT_FOUND", "找不到指定的加密迁移任务", 404)

        items = session.scalars(
            select(DriveEncryptionItemRow)
            .where(DriveEncryptionItemRow.job_id == job.id)
            .order_by(DriveEncryptionItemRow.created_at.asc(), DriveEncryptionItemRow.id.asc())
        ).all()
        now = utcnow()
        prog = dict(job.progress_json or {})

        if norm_action == "pause":
            if job.state in {JOB_STATE_QUEUED, JOB_STATE_RUNNING}:
                job.state = JOB_STATE_PAUSED
                job.lease_token = None
                job.lease_until = None
                for it in items:
                    if it.state == ITEM_STATE_IN_PROGRESS:
                        it.state = ITEM_STATE_PENDING
                        it.updated_at = now
                prog["pause_reason"] = "USER_PAUSED"
                prog["pause_message"] = "用户已暂停迁移任务"
            elif job.state == JOB_STATE_PAUSED:
                pass
            else:
                raise APIError("INVALID_STATE_TRANSITION", f"当前任务状态（{job.state}）不支持暂停", 409)

        elif norm_action == "resume":
            from .drive_account_migration import assert_no_active_account_migration

            assert_no_active_account_migration(
                store,
                owner_id,
                account_id=job.account_id,
                subdir=job.subdir,
                operation="encryption_config",
            )
            if job.state == JOB_STATE_PAUSED:
                job.state = JOB_STATE_QUEUED
                job.lease_token = None
                job.lease_until = None
                prog.pop("pause_reason", None)
                prog.pop("pause_message", None)
                for it in items:
                    if it.state == ITEM_STATE_IN_PROGRESS:
                        it.state = ITEM_STATE_PENDING
                        it.updated_at = now
            elif job.state == JOB_STATE_QUEUED:
                pass
            else:
                raise APIError("INVALID_STATE_TRANSITION", f"当前任务状态（{job.state}）不支持恢复", 409)

        elif norm_action == "retry-failed":
            if job.state not in {JOB_STATE_PAUSED, JOB_STATE_PARTIAL, JOB_STATE_FAILED}:
                raise APIError("INVALID_STATE_TRANSITION", f"当前任务状态（{job.state}）不支持重试失败项", 409)
            retried = 0
            for it in items:
                if it.state == ITEM_STATE_FAILED:
                    it.state = ITEM_STATE_PENDING
                    it.error_code = None
                    meta = dict(it.meta_json or {})
                    meta.pop("error_message", None)
                    it.meta_json = meta
                    it.updated_at = now
                    retried += 1
            if retried == 0:
                raise APIError("NO_FAILED_ITEMS", "当前任务没有可重试的失败项", 409)
            job.state = JOB_STATE_QUEUED
            job.lease_token = None
            job.lease_until = None
            prog.pop("pause_reason", None)
            prog.pop("pause_message", None)

        elif norm_action == "cancel":
            if job.state in {JOB_STATE_QUEUED, JOB_STATE_RUNNING, JOB_STATE_PAUSED}:
                job.state = JOB_STATE_CANCELLED
                job.lease_token = None
                job.lease_until = None
                for it in items:
                    if it.state in {ITEM_STATE_PENDING, ITEM_STATE_IN_PROGRESS}:
                        _cleanup_item_staging(it.staged_path)
                        it.staged_path = None
                        it.upload_session_ref = None
                        it.state = ITEM_STATE_CANCELLED
                        it.updated_at = now
            elif job.state == JOB_STATE_CANCELLED:
                pass
            else:
                raise APIError("INVALID_STATE_TRANSITION", f"当前任务状态（{job.state}）不支持取消", 409)

        job.progress_json = _compute_progress(items, extra=prog)
        job.version += 1
        job.updated_at = now
        result = serialize_migration_job(job, items)

    if norm_action == "cancel":
        scope = VaultScope(job.owner_id, job.account_id, job.subdir)
        _cleanup_job_staging(scope, job.id)

    return result


# ---------------------------------------------------------------------------
# 8-State Per-File Execution Engine (§6.2)
# ---------------------------------------------------------------------------


class _MigrationLockGuard:
    """Tracks and renews both the job lease and the workspace write lock before every side effect."""

    def __init__(
        self,
        repo: Repository,
        owner_id: str,
        job_id: str,
        *,
        lease_token: str,
        workspace_lock_id: str,
        lease_ttl_seconds: float = DEFAULT_JOB_LEASE_SECONDS,
        workspace_lock_ttl_seconds: float = DEFAULT_WORKSPACE_LOCK_TTL_SECONDS,
        clock: Callable[[], float] | None = None,
        stopping: Callable[[], bool] | None = None,
    ) -> None:
        self.repo = repo
        self.store = repo.store
        self.owner_id = owner_id
        self.job_id = job_id
        self.lease_token = lease_token
        self.workspace_lock_id = workspace_lock_id
        self.lease_ttl_seconds = float(lease_ttl_seconds)
        self.workspace_lock_ttl_seconds = float(workspace_lock_ttl_seconds)
        self.clock = clock or time.time
        self.stopping = stopping

    def assert_alive_and_renew(self) -> None:
        """Verify job is still running under our lease_token and renew workspace write lock."""
        if self.stopping is not None and self.stopping():
            raise _PauseJobSignal(
                "WORKER_STOPPING",
                "工作进程正在关闭，迁移任务已安全放回队列等待续跑",
                target_job_state=JOB_STATE_QUEUED,
            )
        now_dt = utcnow()
        with self.store.db_lock(), self.store.Session.begin() as session:
            self.store.begin_immediate(session)
            job = session.get(DriveEncryptionJobRow, self.job_id, with_for_update=True)
            if job is None:
                raise _PauseJobSignal("JOB_NOT_FOUND", "迁移任务不存在", target_job_state=JOB_STATE_CANCELLED)
            if job.state == JOB_STATE_CANCELLED:
                raise _PauseJobSignal("USER_CANCELLED", "任务已取消", target_job_state=JOB_STATE_CANCELLED)
            if job.state == JOB_STATE_PAUSED:
                raise _PauseJobSignal("USER_PAUSED", "任务已暂停", target_job_state=JOB_STATE_PAUSED)
            if job.state != JOB_STATE_RUNNING or job.lease_token != self.lease_token:
                raise _PauseJobSignal("JOB_LEASE_LOST", "迁移任务租约已失效，已安全暂停")
            job.lease_until = now_dt + timedelta(seconds=self.lease_ttl_seconds)
            job.updated_at = now_dt

        ws_status, _exp = native.renew_workspace_write_lock_status(
            self.repo,
            self.owner_id,
            self.workspace_lock_id,
            ttl_seconds=self.workspace_lock_ttl_seconds,
            now=self.clock(),
        )
        if ws_status == "lost":
            raise _PauseJobSignal("WORKSPACE_LOCK_LOST", "工作区写锁已丢失或存在并发会话，迁移已安全暂停")
        if ws_status == "busy":
            raise _PauseJobSignal("WORKSPACE_LOCK_BUSY", "调度锁繁忙无法续租工作区写锁，迁移已暂停待恢复")


def _target_folder_segments(
    direction: str,
    category: str,
    relpath: str,
    *,
    created_time: str | None = None,
) -> tuple[list[str], str]:
    """Return ``(parent_segments_under_subdir, target_filename)`` for a migrated file (§2.1)."""
    norm_rel = drive_crypto.validate_relpath(category, relpath)
    if direction in {DIRECTION_ENCRYPT, DIRECTION_REKEY}:
        enc_name = drive_crypto.generate_encrypted_filename()
        if category == "output":
            month = None
            if isinstance(created_time, str) and len(created_time) >= 7 and created_time[4] == "-":
                cand = created_time[:7]
                if cand[:4].isdigit() and cand[5:7].isdigit() and 1 <= int(cand[5:7]) <= 12:
                    month = cand
            if not month:
                month = datetime.now(timezone.utc).strftime("%Y-%m")
            return ["output", "_enc", month], enc_name
        if category == "workflow":
            return ["user", "_enc_workflows"], enc_name
        if category == "archived":
            return ["workflows-archived", "_enc"], enc_name
        if category == "warmup":
            return ["warmup", "_enc"], enc_name
        if category == "input":
            return ["input", "_enc"], enc_name
        if category == "user":
            return ["user", "_enc"], enc_name
        raise _ItemFailedError("INVALID_CATEGORY", f"未知加密类别：{category}")

    # DIRECTION_DECRYPT: restore to plaintext category root + dirname(relpath)
    parts = norm_rel.split("/")
    fname = parts[-1]
    sub_dirs = parts[:-1]
    if category == "output":
        base = ["output"]
    elif category == "workflow":
        base = ["user", "default", "workflows"]
    elif category == "archived":
        base = ["workflows-archived"]
    elif category == "warmup":
        base = ["warmup"]
    elif category == "input":
        base = ["input"]
    elif category == "user":
        base = ["user"]
    else:
        raise _ItemFailedError("INVALID_CATEGORY", f"未知解密类别：{category}")
    return [*base, *sub_dirs], fname


def _persist_item_fields(store: Store, item_id: str, **updates: Any) -> DriveEncryptionItemRow:
    with store.db_lock(), store.Session.begin() as session:
        store.begin_immediate(session)
        row = session.get(DriveEncryptionItemRow, item_id)
        if row is None:
            raise _ItemFailedError("ITEM_NOT_FOUND", "迁移项记录不存在")
        for k, v in updates.items():
            setattr(row, k, v)
        row.updated_at = utcnow()
        session.flush()
        return row


def _mark_item_error(
    store: Store,
    item_id: str,
    *,
    state: str,
    error_code: str,
    error_message: str,
) -> None:
    """Persist item failure/conflict while preserving fresh ``meta_json`` written by earlier checkpoints."""
    with store.db_lock(), store.Session.begin() as session:
        store.begin_immediate(session)
        row = session.get(DriveEncryptionItemRow, item_id)
        if row is None:
            return
        meta = dict(row.meta_json or {})
        meta["error_message"] = str(error_message)[:240]
        row.state = state
        row.error_code = str(error_code)[:128]
        row.meta_json = meta
        row.updated_at = utcnow()


def _drive_content_revision_drifted(
    expected_version: str | None,
    expected_head_revision_id: str | None,
    actual_meta: dict[str, Any],
) -> bool:
    """Return True if the remote Drive object's content revision changed.

    On real Google Drive v3, ``file.version`` is incremented asynchronously by
    background AV scanning, indexing, and ``viewedByMeTime`` updates on reads
    even when bytes and user-visible metadata are untouched, whereas
    ``headRevisionId`` only changes on actual content revisions. When both
    snapshots carry ``headRevisionId``, compare it (paired with checksums, size,
    name, parents, and appProperties); otherwise fall back to strict ``version``.
    """
    exp_rev = str(expected_head_revision_id or "").strip()
    act_rev = str(actual_meta.get("headRevisionId") or "").strip()
    if exp_rev and act_rev:
        return act_rev != exp_rev
    if expected_version is not None and actual_meta.get("version") is not None:
        return str(actual_meta["version"]) != str(expected_version)
    return False


def _verify_source_unchanged(
    storage: DriveStorage,
    scope: VaultScope,
    subdir_fid: str,
    item: DriveEncryptionItemRow,
    *,
    allow_trashed: bool = False,
) -> tuple[int, dict[str, Any] | None]:
    """Fetch source metadata and verify scope + revision/digest/name/parent match."""
    status, meta = _fetch_drive_file_meta(storage, item.old_file_id)
    if status == 404 or meta is None:
        return status, None
    assert_drive_object_in_scope(
        storage,
        item_id=item.old_file_id,
        expected_account_id=scope.drive_account_id,
        expected_ancestor_id=subdir_fid,
        allow_trashed=allow_trashed,
    )
    if not allow_trashed and meta.get("trashed") is True:
        raise _ItemConflictError("SOURCE_ALREADY_TRASHED", "源文件已被移入回收站，跳过处理")
    if item.source_parent_id:
        parents = meta.get("parents") or []
        if item.source_parent_id not in parents:
            raise _ItemConflictError("SOURCE_PARENT_CHANGED", "源文件所在目录已发生变化，已保留原件并标记冲突")
    item_meta = dict(item.meta_json or {})
    expected_name = item_meta.get("source_name")
    if isinstance(expected_name, str) and expected_name and meta.get("name") not in (None, expected_name):
        raise _ItemConflictError("SOURCE_VERSION_CHANGED", "源文件名在迁移期间发生变化，已保留原件并标记冲突")
    if _drive_content_revision_drifted(
        item.source_version,
        item_meta.get("source_head_revision_id"),
        meta,
    ):
        raise _ItemConflictError("SOURCE_VERSION_CHANGED", "源文件版本在迁移期间被外部修改，已保留原件并标记冲突")
    if item.source_digest and meta.get("md5Checksum"):
        if str(meta["md5Checksum"]).lower() != str(item.source_digest).lower():
            raise _ItemConflictError("SOURCE_DIGEST_CHANGED", "源文件校验和在迁移期间发生变化，已保留原件并标记冲突")
    expected_sha256 = item_meta.get("source_sha256")
    if isinstance(expected_sha256, str) and expected_sha256 and meta.get("sha256Checksum"):
        if str(meta["sha256Checksum"]).lower() != expected_sha256.lower():
            raise _ItemConflictError("SOURCE_DIGEST_CHANGED", "源文件 SHA-256 在迁移期间发生变化，已保留原件并标记冲突")
    return status, meta


def _resumable_upload_staged_file(
    storage: DriveStorage,
    store: Store,
    item: DriveEncryptionItemRow,
    *,
    staged_path: Path,
    target_size: int,
    target_parent_id: str,
    target_filename: str,
    target_mime: str,
    app_properties: dict[str, str] | None,
    lock_guard: _MigrationLockGuard,
    chunk_bytes: int = DEFAULT_UPLOAD_CHUNK_BYTES,
) -> dict[str, Any]:
    """Upload ``staged_path`` via Drive Resumable Upload with encrypted ``upload_session_ref`` and offset resume."""
    assert item.new_file_id is not None
    step_bytes = max(RESUMABLE_CHUNK_GRANULARITY, (int(chunk_bytes) // RESUMABLE_CHUNK_GRANULARITY) * RESUMABLE_CHUNK_GRANULARITY)

    session_uri: str | None = None
    offset = 0

    # 1. Try resuming existing encrypted upload_session_ref
    if item.upload_session_ref:
        try:
            decrypted_uri = decrypt_secret(item.upload_session_ref)
            session_uri = _validate_upload_session_url(storage, decrypted_uri)
        except Exception:
            session_uri = None
            _persist_item_fields(store, item.id, upload_session_ref=None, confirmed_offset=0)

    if session_uri:
        lock_guard.assert_alive_and_renew()
        probe = storage._request(
            "PUT",
            session_uri,
            headers={"Content-Range": f"bytes */{target_size}", "Content-Length": "0"},
            content=b"",
            retryable=True,
        )
        if probe.status_code in {200, 201}:
            data = storage._json(probe)
            _persist_item_fields(store, item.id, upload_session_ref=None, confirmed_offset=target_size)
            return data
        if probe.status_code == 308:
            offset = _parse_resumable_range_end(probe.headers.get("Range")) or 0
            _persist_item_fields(store, item.id, confirmed_offset=offset)
        elif probe.status_code in {404, 410}:
            # Session expired -> reconcile target_id before starting fresh session
            st_rem, meta_rem = _fetch_drive_file_meta(storage, item.new_file_id)
            if st_rem == 200 and meta_rem is not None and not meta_rem.get("trashed"):
                _persist_item_fields(store, item.id, upload_session_ref=None, confirmed_offset=target_size)
                return meta_rem
            session_uri = None
            offset = 0
            _persist_item_fields(store, item.id, upload_session_ref=None, confirmed_offset=0)
        else:
            raise _ItemFailedError(
                f"UPLOAD_PROBE_HTTP_{probe.status_code}",
                f"探测上传会话进度失败（HTTP {probe.status_code}）",
            )

    # 2. Initiate new resumable upload session if needed
    if not session_uri:
        lock_guard.assert_alive_and_renew()
        meta_body: dict[str, Any] = {
            "id": item.new_file_id,
            "name": target_filename,
            "parents": [target_parent_id],
            "mimeType": target_mime,
        }
        if app_properties is not None:
            meta_body["appProperties"] = dict(app_properties)

        init_resp = storage._request(
            "POST",
            f"{storage.upload_url}/files",
            params={"uploadType": "resumable", "fields": _DRIVE_FILE_FIELDS},
            json_body=meta_body,
            headers={
                "X-Upload-Content-Type": target_mime,
                "X-Upload-Content-Length": str(target_size),
            },
            retryable=False,
        )
        if init_resp.status_code == 409:
            # Pre-generated ID already exists remotely -> reconcile!
            st_rem, meta_rem = _fetch_drive_file_meta(storage, item.new_file_id)
            if st_rem == 200 and meta_rem is not None and not meta_rem.get("trashed"):
                _persist_item_fields(store, item.id, upload_session_ref=None, confirmed_offset=target_size)
                return meta_rem
            raise _ItemConflictError("PREALLOC_ID_CONFLICT", "预分配目标 ID 已存在但远端状态异常")
        if init_resp.status_code < 200 or init_resp.status_code >= 300:
            raise _ItemFailedError(
                f"UPLOAD_INIT_HTTP_{init_resp.status_code}",
                f"创建 Drive 可续传会话失败（HTTP {init_resp.status_code}）",
            )
        location = init_resp.headers.get("Location") or init_resp.headers.get("location")
        if not location:
            raise _ItemFailedError("UPLOAD_INIT_NO_LOCATION", "Drive 可续传会话未返回 Location")
        session_uri = _validate_upload_session_url(storage, location)
        offset = 0
        # Persist encrypted upload_session_ref BEFORE sending any chunk!
        _persist_item_fields(
            store,
            item.id,
            upload_session_ref=encrypt_secret(session_uri),
            confirmed_offset=0,
        )

    # 3. Handle 0-byte file cleanly (allowed for plaintext decrypt of empty file)
    if target_size == 0:
        lock_guard.assert_alive_and_renew()
        resp = storage._request(
            "PUT",
            session_uri,
            headers={
                "Content-Type": target_mime,
                "Content-Length": "0",
                "Content-Range": "bytes */0",
            },
            content=b"",
            retryable=False,
        )
        if resp.status_code in {200, 201}:
            _persist_item_fields(store, item.id, upload_session_ref=None, confirmed_offset=0)
            return storage._json(resp)
        raise _ItemFailedError(f"UPLOAD_EMPTY_HTTP_{resp.status_code}", f"上传空文件失败（HTTP {resp.status_code}）")

    # 4. Stream chunks from staged_path starting at confirmed offset
    with staged_path.open("rb") as fh:
        while offset < target_size:
            lock_guard.assert_alive_and_renew()
            fh.seek(offset)
            chunk = fh.read(min(step_bytes, target_size - offset))
            if not chunk:
                raise _ItemFailedError("STAGED_SHORT_READ", "读取暂存文件提前结束")
            end = offset + len(chunk) - 1
            is_final = end == target_size - 1
            headers = {
                "Content-Type": target_mime,
                "Content-Length": str(len(chunk)),
                "Content-Range": f"bytes {offset}-{end}/{target_size}",
            }
            try:
                resp = storage._request(
                    "PUT",
                    session_uri,
                    headers=headers,
                    content=chunk,
                    retryable=False,
                )
            except _DriveTransportError as exc:
                # Transport failure (possibly lost final-chunk response!) -> reconcile by pre-allocated ID first!
                st_rem, meta_rem = _fetch_drive_file_meta(storage, item.new_file_id)
                if st_rem == 200 and meta_rem is not None and not meta_rem.get("trashed"):
                    _persist_item_fields(store, item.id, upload_session_ref=None, confirmed_offset=target_size)
                    return meta_rem
                raise _ItemFailedError("UPLOAD_TRANSPORT_ERROR", f"分块上传网络中断（可安全续传）：{exc}") from exc

            if resp.status_code in {200, 201}:
                _persist_item_fields(store, item.id, upload_session_ref=None, confirmed_offset=target_size)
                return storage._json(resp)
            if resp.status_code == 308:
                next_off = _parse_resumable_range_end(resp.headers.get("Range"))
                offset = next_off if next_off is not None else (end + 1)
                _persist_item_fields(store, item.id, confirmed_offset=offset)
                if is_final and offset >= target_size:
                    st_rem, meta_rem = _fetch_drive_file_meta(storage, item.new_file_id)
                    if st_rem == 200 and meta_rem is not None and not meta_rem.get("trashed"):
                        _persist_item_fields(store, item.id, upload_session_ref=None, confirmed_offset=target_size)
                        return meta_rem
                continue
            if resp.status_code in {404, 410}:
                _persist_item_fields(store, item.id, upload_session_ref=None, confirmed_offset=0)
                raise _ItemFailedError("UPLOAD_SESSION_EXPIRED", "Drive 上传会话已过期，可重试续传")
            if resp.status_code == 429 or resp.status_code >= 500:
                raise _ItemFailedError(
                    f"UPLOAD_RETRYABLE_HTTP_{resp.status_code}",
                    f"Drive 上传暂时受限（HTTP {resp.status_code}），可重试续传",
                )
            raise _ItemFailedError(
                f"UPLOAD_HTTP_{resp.status_code}",
                f"Drive 分块上传失败（HTTP {resp.status_code}）",
            )

    st_rem, meta_rem = _fetch_drive_file_meta(storage, item.new_file_id)
    if st_rem == 200 and meta_rem is not None and not meta_rem.get("trashed"):
        _persist_item_fields(store, item.id, upload_session_ref=None, confirmed_offset=target_size)
        return meta_rem
    raise _ItemFailedError("UPLOAD_INCOMPLETE", "上传循环结束但未确认远端目标对象")


def _build_embedded_attribution_for_output(store: Store, owner_id: str, old_file_id: str) -> dict[str, Any] | None:
    try:
        attr_map = native_output_attribution.load_attribution_map(store, owner_id)
        rec = attr_map.get(old_file_id)
        if not isinstance(rec, dict):
            return None
        compact = {
            k: rec[k]
            for k in ("workflow_key", "workflow_title", "origin", "api_key_name", "prompt_id")
            if rec.get(k) is not None
        }
        return compact or None
    except Exception:
        return None


def _verify_target_name(item: DriveEncryptionItemRow, remote: dict[str, Any]) -> None:
    expected = (item.meta_json or {}).get("target_filename") or posixpath.basename(item.target_path or "")
    if not expected or remote.get("name") != expected:
        raise _ItemConflictError("TARGET_NAME_CHANGED", "目标文件名与预期不符，已保留原件并标记冲突")


def _trash_source_file_strict(
    storage: DriveStorage,
    scope: VaultScope,
    subdir_fid: str,
    item: DriveEncryptionItemRow,
    *,
    lock_guard: _MigrationLockGuard,
) -> None:
    """Re-verify lock, scope, source & target versions, then set ``trashed=true`` (NEVER permanent DELETE)."""
    lock_guard.assert_alive_and_renew()

    # 1. For non-trash-only actions, confirm target object is still live & valid before trashing source!
    meta_dict = dict(item.meta_json or {})
    action = str(meta_dict.get("action") or "")
    if action != "trash_input":
        if not item.new_file_id:
            raise _ItemConflictError("TARGET_MISSING_BEFORE_TRASH", "缺少已验证的目标文件 ID，已保留原件")
        t_status, t_meta = _fetch_drive_file_meta(storage, item.new_file_id)
        if t_status != 200 or t_meta is None or t_meta.get("trashed") is True:
            raise _ItemConflictError("TARGET_UNAVAILABLE_BEFORE_TRASH", "目标文件不可用或已被移除，已保留原件并标记冲突")
        _verify_target_name(item, t_meta)
        assert_drive_object_in_scope(
            storage,
            item_id=item.new_file_id,
            expected_account_id=scope.drive_account_id,
            expected_ancestor_id=subdir_fid,
            allow_trashed=False,
        )
        expected_parent_id = str(meta_dict.get("target_parent_id") or "")
        if expected_parent_id and expected_parent_id not in (t_meta.get("parents") or []):
            raise _ItemConflictError("TARGET_VERSION_DRIFT_BEFORE_TRASH", "目标文件父目录发生变化，已保留原件并标记冲突")
        if item.target_size is not None and int(t_meta.get("size") or -1) != int(item.target_size):
            raise _ItemConflictError("TARGET_SIZE_DRIFT_BEFORE_TRASH", "目标文件大小异常，已保留原件并标记冲突")
        expected_target_sha = str(item.target_digest or "").strip().lower()
        actual_target_sha = str(t_meta.get("sha256Checksum") or "").strip().lower()
        if expected_target_sha and actual_target_sha and actual_target_sha != expected_target_sha:
            raise _ItemConflictError("TARGET_VERSION_DRIFT_BEFORE_TRASH", "目标文件 SHA-256 漂移，已保留原件并标记冲突")
        expected_target_md5 = str(meta_dict.get("target_remote_md5") or meta_dict.get("target_md5") or "").strip().lower()
        actual_target_md5 = str(t_meta.get("md5Checksum") or "").strip().lower()
        if expected_target_md5 and actual_target_md5 and actual_target_md5 != expected_target_md5:
            raise _ItemConflictError("TARGET_VERSION_DRIFT_BEFORE_TRASH", "目标文件 MD5 漂移，已保留原件并标记冲突")
        expected_target_props = meta_dict.get("target_expected_app_properties")
        if isinstance(expected_target_props, dict):
            actual_props = t_meta.get("appProperties") if isinstance(t_meta.get("appProperties"), dict) else {}
            if actual_props != expected_target_props:
                raise _ItemConflictError("TARGET_VERSION_DRIFT_BEFORE_TRASH", "目标文件属性漂移，已保留原件并标记冲突")
        if _drive_content_revision_drifted(
            item.target_version,
            meta_dict.get("target_head_revision_id"),
            t_meta,
        ):
            raise _ItemConflictError("TARGET_VERSION_DRIFT_BEFORE_TRASH", "目标文件版本漂移，已保留原件并标记冲突")

    # 2. Re-verify source object (404 is NOT success!)
    s_status, s_meta = _verify_source_unchanged(storage, scope, subdir_fid, item, allow_trashed=True)
    if s_status == 404 or s_meta is None:
        raise _ItemConflictError("SOURCE_NOT_FOUND_BEFORE_TRASH", "原件返回 404（不视为已移入回收站），已标记冲突待核查")
    if s_meta.get("trashed") is True:
        return  # Already trashed in an earlier attempt (idempotent resume!)

    # 3. Write trashed=true (NEVER DELETE!)
    lock_guard.assert_alive_and_renew()
    try:
        resp = storage._request(
            "PATCH",
            f"{storage.base_url}/files/{quote(item.old_file_id, safe='')}",
            params={"fields": "id,trashed,version,parents"},
            json_body={"trashed": True},
            retryable=False,
        )
    except _DriveTransportError as exc:
        # Timeout / disconnect -> inspect real remote state; 404 is NOT success!
        p_status, p_meta = _fetch_drive_file_meta(storage, item.old_file_id)
        if p_status == 200 and p_meta is not None and p_meta.get("trashed") is True:
            return
        if p_status == 404:
            raise _ItemConflictError("SOURCE_404_AFTER_TRASH_TIMEOUT", "移入回收站超时后远端返回 404（不视为成功），已标记冲突") from exc
        raise _ItemFailedError("TRASH_TRANSPORT_ERROR", f"移入回收站网络超时且原件仍在活跃目录（可安全重试）：{exc}") from exc

    if resp.status_code == 404:
        raise _ItemConflictError("SOURCE_404_ON_TRASH", "移入回收站返回 404（不视为成功），已标记冲突待核查")
    if resp.status_code < 200 or resp.status_code >= 300:
        raise _ItemFailedError(f"TRASH_HTTP_{resp.status_code}", f"原件移入回收站失败（HTTP {resp.status_code}）")

    # 4. Post-trash confirmation
    v_status, v_meta = _fetch_drive_file_meta(storage, item.old_file_id)
    if v_status != 200 or v_meta is None or v_meta.get("trashed") is not True:
        raise _ItemConflictError("TRASH_POSTCHECK_FAILED", "移入回收站后复核未确认 trashed=true，已标记冲突")


def _advance_single_item(
    repo: Repository,
    storage: DriveStorage,
    scope: VaultScope,
    owner_fid: str,
    subdir_fid: str,
    job: DriveEncryptionJobRow,
    item: DriveEncryptionItemRow,
    *,
    vault: DriveVaultStore,
    target_mk: bytes | None,
    all_keys: dict[str, bytes],
    lock_guard: _MigrationLockGuard,
    disk_usage_fn: Callable[[Path], Any] | None = None,
    disk_safety_margin_bytes: int = DEFAULT_VPS_DISK_SAFETY_MARGIN_BYTES,
    upload_chunk_bytes: int = DEFAULT_UPLOAD_CHUNK_BYTES,
    checkpoint_hook: Callable[[str, DriveEncryptionItemRow], None] | None = None,
) -> DriveEncryptionItemRow:
    """Advance one ``DriveEncryptionItemRow`` through the 8-state checkpoint state machine (§6.2)."""
    store = repo.store
    meta = dict(item.meta_json or {})
    action = str(meta.get("action") or job.direction)
    relpath = str(meta.get("relpath") or "")
    mime = str(meta.get("mime") or "application/octet-stream")
    direction = job.direction

    item = _persist_item_fields(store, item.id, state=ITEM_STATE_IN_PROGRESS, error_code=None)

    def _fire_hook(stage: str, cur_item: DriveEncryptionItemRow) -> None:
        if checkpoint_hook is not None:
            checkpoint_hook(stage, cur_item)

    # Special case: explicit authorized history input trash (never uploads a replacement)
    if action == "trash_input":
        if CHECKPOINT_INDEX.get(item.checkpoint, 0) < CHECKPOINT_INDEX["source_trashed"]:
            _fire_hook("before_source_trashed", item)
            _trash_source_file_strict(storage, scope, subdir_fid, item, lock_guard=lock_guard)
            item = _persist_item_fields(store, item.id, checkpoint="source_trashed")
            _fire_hook("after_source_trashed", item)
        item = _persist_item_fields(store, item.id, checkpoint="done", state=ITEM_STATE_DONE)
        _fire_hook("after_done", item)
        return item

    # ---- Step 1: pending -> id_allocated ----
    if CHECKPOINT_INDEX.get(item.checkpoint, 0) < CHECKPOINT_INDEX["id_allocated"]:
        lock_guard.assert_alive_and_renew()
        _fire_hook("before_id_allocated", item)
        s_status, _s_meta = _verify_source_unchanged(storage, scope, subdir_fid, item, allow_trashed=False)
        if s_status == 404:
            raise _ItemConflictError("SOURCE_MISSING", "源文件已不存在，跳过迁移")

        parent_segs, target_fname = _target_folder_segments(
            direction,
            item.category,
            relpath,
            created_time=meta.get("created_time") or meta.get("modified_time"),
        )
        target_parent_id = _ensure_folder_path(
            storage,
            owner_fid=owner_fid,
            subdir_fid=subdir_fid,
            subdir_name=scope.native_drive_subdir,
            rel_segments=parent_segs,
        )

        # Decrypt collision check BEFORE pre-allocating ID (never overwrite existing plaintext!)
        if direction == DIRECTION_DECRYPT:
            existing_children, ok_list = _list_folder_children_strict(storage, target_parent_id)
            if not ok_list:
                raise _ItemFailedError("TARGET_LIST_INCOMPLETE", "无法完整校验解密目标目录，已中止当前项")
            target_ckey = drive_crypto.canonical_collision_key(target_fname)
            for child in existing_children:
                if child.get("mimeType") == FOLDER_MIME:
                    continue
                cname = str(child.get("name") or "")
                if drive_crypto.canonical_collision_key(cname) == target_ckey:
                    raise _ItemConflictError(
                        "DECRYPT_TARGET_EXISTS",
                        f"解密目标路径已存在同名文件 {cname}（禁止覆盖）",
                    )

        prealloc_id = item.new_file_id or _generate_drive_file_id(storage)
        target_path_str = "/".join([*parent_segs, target_fname])
        meta["target_parent_id"] = target_parent_id
        meta["target_filename"] = target_fname
        item = _persist_item_fields(
            store,
            item.id,
            new_file_id=prealloc_id,
            target_path=target_path_str,
            meta_json=meta,
            checkpoint="id_allocated",
        )
        _fire_hook("after_id_allocated", item)

    # ---- Step 2: id_allocated -> staged ----
    if CHECKPOINT_INDEX.get(item.checkpoint, 0) < CHECKPOINT_INDEX["staged"]:
        lock_guard.assert_alive_and_renew()
        _fire_hook("before_staged", item)
        src_size = max(0, int(meta.get("source_size") or item.plain_size or 0))
        est_target = max(0, int(meta.get("estimated_extra_cloud_bytes") or src_size))
        disk_ok, free_b = _check_vps_disk_budget(
            staging_root_dir(),
            required_bytes=src_size + est_target,
            safety_margin_bytes=disk_safety_margin_bytes,
            disk_usage_fn=disk_usage_fn,
        )
        if not disk_ok:
            raise _PauseJobSignal(
                "VPS_DISK_INSUFFICIENT",
                f"VPS 本地临时盘空间不足（可用 {free_b} B，需要 {src_size + est_target + disk_safety_margin_bytes} B），已安全暂停",
            )

        item_dir = _item_staging_dir(scope, job.id, item.id)
        target_staged = item_dir / "target.staged"

        # Reuse valid existing staged file on crash recovery
        reuse_staged = False
        if (
            item.staged_path
            and Path(item.staged_path).is_file()
            and not Path(item.staged_path).is_symlink()
            and item.target_digest
            and item.target_size is not None
        ):
            st_size, st_sha, st_md5 = _hash_file_streaming(Path(item.staged_path))
            if st_size == int(item.target_size) and st_sha == item.target_digest:
                reuse_staged = True
                target_staged = Path(item.staged_path)
                meta["target_md5"] = st_md5

        if not reuse_staged:
            # Verify source unchanged BEFORE download
            s_status, s_meta_before = _verify_source_unchanged(storage, scope, subdir_fid, item, allow_trashed=False)
            if s_status == 404 or s_meta_before is None:
                raise _ItemConflictError("SOURCE_MISSING", "源文件已不存在")

            src_snap = item_dir / "source.snap"
            plain_snap = item_dir / "plain.snap"
            try:
                dl_size, dl_sha256, dl_md5 = _download_drive_file_to_path(
                    storage,
                    item.old_file_id,
                    src_snap,
                    expected_size=int(s_meta_before.get("size") or src_size) if s_meta_before.get("size") is not None else None,
                )
                # Verify source did not change DURING download!
                s_status_after, s_meta_after = _verify_source_unchanged(
                    storage, scope, subdir_fid, item, allow_trashed=False
                )
                if s_status_after == 404 or s_meta_after is None:
                    raise _ItemConflictError("SOURCE_MISSING_AFTER_READ", "源文件在下载期间消失")
                if _drive_content_revision_drifted(
                    str(s_meta_before.get("version")) if s_meta_before.get("version") is not None else None,
                    str(s_meta_before.get("headRevisionId")) if s_meta_before.get("headRevisionId") else None,
                    s_meta_after,
                ) or (
                    s_meta_after.get("md5Checksum") and s_meta_after["md5Checksum"].lower() != dl_md5.lower()
                ) or (
                    s_meta_after.get("sha256Checksum") and s_meta_after["sha256Checksum"].lower() != dl_sha256.lower()
                ):
                    raise _ItemConflictError("SOURCE_MODIFIED_DURING_READ", "源文件在读取期间被修改，已标记冲突")

                if direction == DIRECTION_ENCRYPT:
                    if target_mk is None or not job.target_key_id:
                        raise _PauseJobSignal("NO_ACTIVE_KEY", "目标活动密钥不可用，迁移已暂停")
                    thumb_webp: bytes | None = None
                    if item.category != "workflow" and mime.startswith("image/"):
                        thumb_webp = drive_encrypted_reader.generate_bounded_webp_thumbnail(src_snap)
                    extra_meta: dict[str, Any] = {}
                    created_ts = meta.get("created_time") or meta.get("modified_time")
                    if created_ts:
                        extra_meta["created_at"] = created_ts
                    if item.category == "output":
                        emb_attr = _build_embedded_attribution_for_output(store, scope.owner_id, item.old_file_id)
                        if emb_attr:
                            extra_meta["attribution"] = emb_attr
                    sealed = drive_crypto.encrypt_file(
                        src_snap,
                        target_staged,
                        mk=target_mk,
                        cat=item.category,
                        relpath=relpath,
                        mime=mime,
                        thumb_webp=thumb_webp,
                        extra_meta=extra_meta or None,
                    )
                    # Mandatory full streaming verification with target key (§6.2 step 2)
                    verified_opened = drive_crypto.decrypt_file(
                        target_staged,
                        {job.target_key_id: target_mk},
                        verify_only=True,
                    )
                    if (
                        verified_opened.metadata.plain_sha256 != dl_sha256
                        or verified_opened.metadata.plain_size != dl_size
                        or verified_opened.metadata.cat != item.category
                        or verified_opened.metadata.relpath != relpath
                    ):
                        raise _ItemFailedError("STAGED_SELF_VERIFY_FAILED", "密文暂存自检校验失败")
                    plain_size = dl_size
                    plain_sha256 = dl_sha256
                    assert sealed.metadata.plain_sha256 == dl_sha256

                elif direction == DIRECTION_REKEY:
                    if target_mk is None or not job.target_key_id:
                        raise _PauseJobSignal("NO_ACTIVE_KEY", "目标活动密钥不可用，换钥已暂停")
                    # Verify every chunk & full SHA-256 of source ciphertext before re-sealing
                    src_opened = drive_crypto.decrypt_file(
                        src_snap,
                        all_keys,
                        dst_path=plain_snap,
                        allow_overwrite=True,
                    )
                    plain_size = src_opened.metadata.plain_size
                    plain_sha256 = src_opened.metadata.plain_sha256
                    rekey_extra: dict[str, Any] = {}
                    for k_opt in ("created_at", "width", "height", "duration_ms", "attribution", "supersedes"):
                        if k_opt in src_opened.metadata.raw:
                            rekey_extra[k_opt] = src_opened.metadata.raw[k_opt]
                    drive_crypto.encrypt_file(
                        plain_snap,
                        target_staged,
                        mk=target_mk,
                        cat=src_opened.metadata.cat,
                        relpath=src_opened.metadata.relpath,
                        mime=src_opened.metadata.mime,
                        thumb_webp=src_opened.thumb_webp,
                        extra_meta=rekey_extra or None,
                    )
                    # Mandatory full streaming verification with new target key!
                    verified_opened = drive_crypto.decrypt_file(
                        target_staged,
                        {job.target_key_id: target_mk},
                        verify_only=True,
                    )
                    if (
                        verified_opened.metadata.plain_sha256 != plain_sha256
                        or verified_opened.metadata.plain_size != plain_size
                        or verified_opened.metadata.cat != src_opened.metadata.cat
                        or verified_opened.metadata.relpath != src_opened.metadata.relpath
                    ):
                        raise _ItemFailedError("REKEY_SELF_VERIFY_FAILED", "换钥密文暂存自检校验失败")

                else:  # DIRECTION_DECRYPT
                    # Full streaming verify & decrypt to target_staged
                    src_opened = drive_crypto.decrypt_file(
                        src_snap,
                        all_keys,
                        dst_path=target_staged,
                        allow_overwrite=True,
                    )
                    plain_size = src_opened.metadata.plain_size
                    plain_sha256 = src_opened.metadata.plain_sha256
                    meta["mime"] = src_opened.metadata.mime

                os.chmod(target_staged, 0o600)
                t_size, t_sha256, t_md5 = _hash_file_streaming(target_staged)
                if direction == DIRECTION_DECRYPT and (t_size != plain_size or t_sha256 != plain_sha256):
                    raise _ItemFailedError("DECRYPT_STAGED_MISMATCH", "解密暂存明文摘要校验不一致")
                meta["target_md5"] = t_md5
            finally:
                # Immediately delete source & intermediate plaintext snapshots; keep ONLY target_staged for upload!
                with contextlib.suppress(OSError):
                    src_snap.unlink(missing_ok=True)
                with contextlib.suppress(OSError):
                    plain_snap.unlink(missing_ok=True)

            item = _persist_item_fields(
                store,
                item.id,
                plain_size=plain_size,
                plain_sha256=plain_sha256,
                target_digest=t_sha256,
                target_size=t_size,
                staged_path=str(target_staged),
                meta_json=meta,
                checkpoint="staged",
            )
        else:
            item = _persist_item_fields(store, item.id, meta_json=meta, checkpoint="staged")
        _fire_hook("after_staged", item)

    # ---- Step 3: staged -> uploaded ----
    if CHECKPOINT_INDEX.get(item.checkpoint, 0) < CHECKPOINT_INDEX["uploaded"]:
        lock_guard.assert_alive_and_renew()
        _fire_hook("before_uploaded", item)
        assert item.new_file_id is not None and item.target_size is not None

        # Pre-upload reconciliation: check if target already landed remotely (e.g. lost response on final chunk)
        st_existing, meta_existing = _fetch_drive_file_meta(storage, item.new_file_id)
        if st_existing == 200 and meta_existing is not None and not meta_existing.get("trashed"):
            uploaded_meta = meta_existing
        else:
            # Per-file Drive quota check (NEVER auto-empty trash!)
            quota = _fetch_drive_quota_safe(storage)
            if quota["available"] is not None and quota["available"] < int(item.target_size):
                raise _PauseJobSignal(
                    "DRIVE_QUOTA_INSUFFICIENT",
                    f"Google Drive 剩余配额不足（可用 {quota['available']} B，当前文件需 {item.target_size} B），已安全暂停（绝不自动清空回收站）",
                )

            # Verify staged file integrity before upload; if missing, rewind cleanly to id_allocated!
            staged_ok = False
            if item.staged_path and Path(item.staged_path).is_file() and not Path(item.staged_path).is_symlink():
                st_sz, st_sha, _ = _hash_file_streaming(Path(item.staged_path))
                if st_sz == int(item.target_size) and st_sha == item.target_digest:
                    staged_ok = True
            if not staged_ok:
                # Never resume old upload session with newly sealed bytes -> wipe session and re-stage!
                _persist_item_fields(
                    store,
                    item.id,
                    staged_path=None,
                    upload_session_ref=None,
                    confirmed_offset=0,
                    checkpoint="id_allocated",
                )
                raise _ItemFailedError("STAGED_FILE_MISSING", "本地暂存文件丢失，已作废旧上传会话并回退待重封装")

            target_parent_id = str(meta.get("target_parent_id") or "")
            target_filename = str(meta.get("target_filename") or posixpath.basename(item.target_path or ""))
            if not target_parent_id or not target_filename:
                raise _ItemFailedError("MISSING_TARGET_META", "缺少目标父目录或目标文件名")

            if direction in {DIRECTION_ENCRYPT, DIRECTION_REKEY}:
                assert job.target_key_id is not None
                target_mime = drive_crypto.DRIVE_ENCRYPTED_MIME
                app_props = drive_crypto.build_drive_app_properties(item.category, job.target_key_id)
            else:
                target_mime = str(meta.get("mime") or "application/octet-stream")
                app_props = None

            uploaded_meta = _resumable_upload_staged_file(
                storage,
                store,
                item,
                staged_path=Path(item.staged_path),
                target_size=int(item.target_size),
                target_parent_id=target_parent_id,
                target_filename=target_filename,
                target_mime=target_mime,
                app_properties=app_props,
                lock_guard=lock_guard,
                chunk_bytes=upload_chunk_bytes,
            )

        item = _persist_item_fields(
            store,
            item.id,
            target_version=str(uploaded_meta.get("version")) if uploaded_meta.get("version") is not None else None,
            upload_session_ref=None,
            confirmed_offset=int(item.target_size),
            checkpoint="uploaded",
        )
        _fire_hook("after_uploaded", item)

    # ---- Step 4: uploaded -> verified ----
    if CHECKPOINT_INDEX.get(item.checkpoint, 0) < CHECKPOINT_INDEX["verified"]:
        lock_guard.assert_alive_and_renew()
        _fire_hook("before_verified", item)
        assert item.new_file_id is not None and item.target_size is not None and item.target_digest is not None

        t_status, t_meta = _fetch_drive_file_meta(storage, item.new_file_id)
        if t_status != 200 or t_meta is None or t_meta.get("trashed") is True:
            raise _ItemFailedError("VERIFY_TARGET_MISSING", "远端目标文件不存在或已被移除")
        _verify_target_name(item, t_meta)
        assert_drive_object_in_scope(
            storage,
            item_id=item.new_file_id,
            expected_account_id=scope.drive_account_id,
            expected_ancestor_id=subdir_fid,
            allow_trashed=False,
        )
        expected_parent_id = str(meta.get("target_parent_id") or "")
        if expected_parent_id and expected_parent_id not in (t_meta.get("parents") or []):
            raise _ItemFailedError("VERIFY_PARENT_MISMATCH", "远端目标文件父目录与预期不符")
        if int(t_meta.get("size") or -1) != int(item.target_size):
            raise _ItemFailedError(
                "VERIFY_SIZE_MISMATCH",
                f"远端目标长度不符：预期 {item.target_size}，实际 {t_meta.get('size')}",
            )

        # Full SHA-256 verification (§6.2 step 3): prefer Drive sha256Checksum, else stream readback!
        remote_sha = str(t_meta.get("sha256Checksum") or "").strip().lower()
        remote_md5 = str(t_meta.get("md5Checksum") or "").strip().lower()
        expected_md5 = str(meta.get("target_md5") or "").strip().lower()
        if expected_md5 and remote_md5 and remote_md5 != expected_md5:
            raise _ItemFailedError("VERIFY_MD5_MISMATCH", "远端目标 MD5 与本地暂存不一致")

        if len(remote_sha) == 64:
            if remote_sha != item.target_digest.lower():
                raise _ItemFailedError("VERIFY_SHA256_MISMATCH", "远端目标 SHA-256 校验失败")
        else:
            rb_size, rb_sha, rb_md5 = _stream_hash_remote_file(
                storage, item.new_file_id, expected_size=int(item.target_size)
            )
            if rb_size != int(item.target_size) or rb_sha.lower() != item.target_digest.lower():
                raise _ItemFailedError("VERIFY_READBACK_SHA256_MISMATCH", "远端回读 SHA-256 校验失败")
            if expected_md5 and rb_md5.lower() != expected_md5:
                raise _ItemFailedError("VERIFY_READBACK_MD5_MISMATCH", "远端回读 MD5 校验失败")

        # For encrypted/rekeyed targets: ALSO verify cloud header & appProperties (never header-only!)
        if direction in {DIRECTION_ENCRYPT, DIRECTION_REKEY}:
            assert job.target_key_id is not None
            expected_props = drive_crypto.build_drive_app_properties(item.category, job.target_key_id)
            actual_props = t_meta.get("appProperties") if isinstance(t_meta.get("appProperties"), dict) else {}
            if actual_props != expected_props:
                raise _ItemFailedError("VERIFY_APP_PROPERTIES_MISMATCH", "密文目标 appProperties 校验不符")

            reader = DriveEncryptedReader(vault=vault)
            hres = reader.inspect_header(
                storage,
                scope,
                RemoteObjectMeta.from_drive_dict(
                    t_meta,
                    parent_relpath="/".join((item.target_path or "").split("/")[:-1]),
                ),
                expected_category=item.category,
                use_cache=False,
            )
            if (
                not hres.readable
                or hres.metadata is None
                or hres.key_id != job.target_key_id
                or hres.metadata.cat != item.category
                or hres.metadata.relpath != relpath
                or hres.metadata.plain_sha256 != item.plain_sha256
                or hres.metadata.plain_size != item.plain_size
            ):
                raise _ItemFailedError("VERIFY_HEADER_FAILED", f"云端密文头验解失败：{hres.status}")

        meta["target_remote_md5"] = remote_md5 or expected_md5
        if t_meta.get("headRevisionId"):
            meta["target_head_revision_id"] = str(t_meta["headRevisionId"]).strip()
        if direction in {DIRECTION_ENCRYPT, DIRECTION_REKEY} and job.target_key_id:
            meta["target_expected_app_properties"] = drive_crypto.build_drive_app_properties(
                item.category, job.target_key_id
            )
        item = _persist_item_fields(
            store,
            item.id,
            target_version=str(t_meta.get("version")) if t_meta.get("version") is not None else item.target_version,
            meta_json=meta,
            checkpoint="verified",
        )
        _fire_hook("after_verified", item)

    # ---- Step 5: verified -> metadata_migrated ----
    if CHECKPOINT_INDEX.get(item.checkpoint, 0) < CHECKPOINT_INDEX["metadata_migrated"]:
        lock_guard.assert_alive_and_renew()
        _fire_hook("before_metadata_migrated", item)
        assert item.new_file_id is not None

        # Re-verify target & source right before committing atomic DB metadata migration
        t_status, t_meta = _fetch_drive_file_meta(storage, item.new_file_id)
        if t_status != 200 or t_meta is None or t_meta.get("trashed") is True:
            raise _ItemConflictError("TARGET_MISSING_BEFORE_METADATA", "切换关联前目标对象不可用")
        _verify_target_name(item, t_meta)
        s_status, _ = _verify_source_unchanged(storage, scope, subdir_fid, item, allow_trashed=True)
        if s_status == 404:
            raise _ItemConflictError("SOURCE_MISSING_BEFORE_METADATA", "切换关联前原件不可见")

        ws_entry_payload: dict[str, Any] | None = None
        if item.category in {"workflow", "archived", "warmup", "input", "user"}:
            is_enc_target = direction in {DIRECTION_ENCRYPT, DIRECTION_REKEY}
            ws_entry_payload = {
                "account_id": scope.drive_account_id,
                "subdir": scope.native_drive_subdir,
                "category": item.category,
                "relpath": relpath,
                "file_id": item.new_file_id,
                "remote_version": item.target_version,
                "remote_md5": meta.get("target_remote_md5"),
                "plain_size": item.plain_size,
                "plain_sha256": item.plain_sha256,
                "encrypted": is_enc_target,
                "key_id": job.target_key_id if is_enc_target else None,
                "supersedes_file_id": None,
                "supersedes_version": None,
                "state": "active",
            }

        wf_migration: dict[str, Any] | None = None
        if item.category == "warmup" and relpath:
            wf_migration = {
                "source": "warmup",
                "old_path": relpath,
                "new_path": relpath,
                "size_bytes": item.plain_size,
            }

        lock_ctx = (
            asset_mutation_lock(scope.owner_id, f"native:{item.old_file_id}")
            if item.category == "output"
            else contextlib.nullcontext()
        )
        with lock_ctx:
            drive_outputs_governance.migrate_output_references_atomic(
                repo,
                scope.owner_id,
                old_file_id=item.old_file_id,
                new_file_id=item.new_file_id,
                category=item.category,
                drive_account_id=scope.drive_account_id,
                native_subdir=scope.native_drive_subdir,
                redirect_metadata={
                    "reason": "encryption_migration",
                    "direction": direction,
                    "job_id": job.id,
                },
                workflow_migration=wf_migration,
                workspace_entry=ws_entry_payload,
            )

        drive_outputs_governance.invalidate_migrated_references_caches(
            repo,
            scope.owner_id,
            old_file_id=item.old_file_id,
            new_file_id=item.new_file_id,
            category=item.category,
            drive_account_id=scope.drive_account_id,
            native_subdir=scope.native_drive_subdir,
        )
        item = _persist_item_fields(store, item.id, checkpoint="metadata_migrated")
        _fire_hook("after_metadata_migrated", item)

    # ---- Step 6: metadata_migrated -> source_trashed ----
    if CHECKPOINT_INDEX.get(item.checkpoint, 0) < CHECKPOINT_INDEX["source_trashed"]:
        _fire_hook("before_source_trashed", item)
        _trash_source_file_strict(storage, scope, subdir_fid, item, lock_guard=lock_guard)
        item = _persist_item_fields(store, item.id, checkpoint="source_trashed")
        _fire_hook("after_source_trashed", item)

    # ---- Step 7: source_trashed -> done ----
    _fire_hook("before_done", item)
    _cleanup_item_staging(item.staged_path)
    item = _persist_item_fields(
        store,
        item.id,
        staged_path=None,
        upload_session_ref=None,
        checkpoint="done",
        state=ITEM_STATE_DONE,
    )
    _fire_hook("after_done", item)
    return item


def _trash_authorized_empty_dirs(
    storage: DriveStorage,
    scope: VaultScope,
    subdir_fid: str,
    authorized_empty_dirs: list[dict[str, Any]],
    *,
    lock_guard: _MigrationLockGuard,
) -> tuple[list[str], list[str]]:
    trashed_ids: list[str] = []
    skipped_ids: list[str] = []
    for entry in authorized_empty_dirs:
        fid = str(entry.get("folder_id") or "").strip()
        if not fid:
            continue
        lock_guard.assert_alive_and_renew()
        ok_scope, segs = verify_drive_object_scope(
            storage,
            item_id=fid,
            expected_account_id=scope.drive_account_id,
            expected_ancestor_id=subdir_fid,
            allow_trashed=False,
        )
        if not ok_scope or len(segs) <= 1:
            skipped_ids.append(fid)
            continue
        if segs == ["user", "default"] or segs == ["user", "default", "workflows"] or any(s in _RESERVED_ENC_DIRS for s in segs):
            skipped_ids.append(fid)
            continue
        children, ok_list = _list_folder_children_strict(storage, fid, max_pages=1)
        if not ok_list or len(children) > 0:
            skipped_ids.append(fid)
            continue
        resp = storage._request(
            "PATCH",
            f"{storage.base_url}/files/{quote(fid, safe='')}",
            params={"fields": "id,trashed"},
            json_body={"trashed": True},
            retryable=False,
        )
        if 200 <= resp.status_code < 300:
            trashed_ids.append(fid)
        else:
            skipped_ids.append(fid)
    return trashed_ids, skipped_ids


def run_migration_job(
    repo: Repository,
    job_id: str,
    *,
    drive: DriveStorage | None = None,
    vault: DriveVaultStore | None = None,
    max_items: int | None = None,
    lease_ttl_seconds: float = DEFAULT_JOB_LEASE_SECONDS,
    workspace_lock_ttl_seconds: float = DEFAULT_WORKSPACE_LOCK_TTL_SECONDS,
    disk_usage_fn: Callable[[Path], Any] | None = None,
    disk_safety_margin_bytes: int = DEFAULT_VPS_DISK_SAFETY_MARGIN_BYTES,
    upload_chunk_bytes: int = DEFAULT_UPLOAD_CHUNK_BYTES,
    checkpoint_hook: Callable[[str, DriveEncryptionItemRow], None] | None = None,
    clock: Callable[[], float] | None = None,
    stopping: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Claim and execute a queued migration job sequentially (concurrency 1) with lock heartbeat & recovery."""
    store = repo.store
    lease_token = uuid.uuid4().hex
    now = utcnow()

    # 1. Atomically claim queued job
    with store.db_lock(), store.Session.begin() as session:
        store.begin_immediate(session)
        job = session.get(DriveEncryptionJobRow, job_id, with_for_update=True)
        if job is None:
            raise APIError("NOT_FOUND", "找不到指定的加密迁移任务", 404)
        if job.state != JOB_STATE_QUEUED or (stopping is not None and stopping()):
            items = session.scalars(
                select(DriveEncryptionItemRow)
                .where(DriveEncryptionItemRow.job_id == job.id)
                .order_by(DriveEncryptionItemRow.created_at.asc(), DriveEncryptionItemRow.id.asc())
            ).all()
            return serialize_migration_job(job, items)
        job.state = JOB_STATE_RUNNING
        job.lease_token = lease_token
        job.lease_until = now + timedelta(seconds=lease_ttl_seconds)
        job.version += 1
        job.updated_at = now
        owner_id = job.owner_id
        account_id = job.account_id
        subdir = job.subdir
        direction = job.direction
        target_key_id = job.target_key_id
        scope_json = dict(job.scope_json or {})

    scope = VaultScope(owner_id, account_id, subdir)
    vstore = vault if vault is not None else DriveVaultStore()
    ws_lock_id: str | None = None
    owns_drive = drive is None
    storage: DriveStorage | None = None

    def _pause_job(code: str, message: str, *, target_state: str = JOB_STATE_PAUSED) -> dict[str, Any]:
        with store.db_lock(), store.Session.begin() as session:
            store.begin_immediate(session)
            j = session.get(DriveEncryptionJobRow, job_id, with_for_update=True)
            assert j is not None
            items = session.scalars(
                select(DriveEncryptionItemRow)
                .where(DriveEncryptionItemRow.job_id == job_id)
                .order_by(DriveEncryptionItemRow.created_at.asc(), DriveEncryptionItemRow.id.asc())
            ).all()
            # A pause, cancellation or new lease takes precedence over worker shutdown.
            if j.state != JOB_STATE_RUNNING or j.lease_token != lease_token:
                return serialize_migration_job(j, items)
            for it in items:
                if it.state == ITEM_STATE_IN_PROGRESS:
                    it.state = ITEM_STATE_PENDING
                    it.updated_at = utcnow()
            prog = dict(j.progress_json or {})
            j.state = target_state
            j.lease_token = None
            j.lease_until = None
            if target_state == JOB_STATE_PAUSED:
                prog["pause_reason"] = code
                prog["pause_message"] = message[:240]
            j.progress_json = _compute_progress(items, extra=prog)
            j.version += 1
            j.updated_at = utcnow()
            return serialize_migration_job(j, items)

    try:
        try:
            from .drive_account_migration import assert_no_active_account_migration

            assert_no_active_account_migration(
                store,
                owner_id,
                account_id=scope.drive_account_id,
                subdir=scope.native_drive_subdir,
                operation="encryption_config",
            )
        except APIError as exc:
            return _pause_job(exc.code, exc.message)

        # 2. Acquire workspace write lock (mutually exclusive with online sessions & offline edits!)
        try:
            ws_lock_id = native.acquire_workspace_write_lock(
                repo,
                owner_id,
                reason=f"drive_encryption_migration:{job_id}",
                ttl_seconds=workspace_lock_ttl_seconds,
                now=(clock() if clock else None),
            )
        except APIError as exc:
            return _pause_job(exc.code, exc.message)

        lock_guard = _MigrationLockGuard(
            repo,
            owner_id,
            job_id,
            lease_token=lease_token,
            workspace_lock_id=ws_lock_id,
            lease_ttl_seconds=lease_ttl_seconds,
            workspace_lock_ttl_seconds=workspace_lock_ttl_seconds,
            clock=clock,
            stopping=stopping,
        )

        # 3. Load vault keys into local memory only (never persisted!)
        try:
            all_keys = vstore.get_keyring(scope)
            target_mk: bytes | None = None
            if direction in {DIRECTION_ENCRYPT, DIRECTION_REKEY}:
                active_kid, active_mk = vstore.get_active_key(scope)
                if target_key_id and active_kid != target_key_id:
                    return _pause_job("KEY_VERSION_CHANGED", "活动密钥已变化，迁移任务已暂停")
                target_mk = active_mk
        except (DriveVaultError, drive_crypto.InvalidKeyError) as exc:
            api_err = drive_encryption_config._translate_vault_error(exc)
            return _pause_job(api_err.code, api_err.message)

        storage = drive or DriveStorage(
            {"id": f"enc-mig-{job_id[:12]}", "owner_id": owner_id},
            repo,
            account_id=None if account_id == "default" else account_id,
        )
        assert_drive_account_matches(storage, account_id)
        owner_fid, subdir_fid = _ensure_scope_root_writable(storage, scope)

        # 4. Sequentially process pending items (concurrency = 1)
        processed_count = 0
        while True:
            if max_items is not None and processed_count >= max_items:
                return _pause_job("BATCH_SLICE_LIMIT", "已完成本批次数量上限，等待继续执行", target_state=JOB_STATE_QUEUED)

            lock_guard.assert_alive_and_renew()
            with store.db_lock(), store.Session() as session:
                job_cur = session.get(DriveEncryptionJobRow, job_id)
                assert job_cur is not None
                next_item = session.scalar(
                    select(DriveEncryptionItemRow)
                    .where(
                        DriveEncryptionItemRow.job_id == job_id,
                        DriveEncryptionItemRow.state.in_((ITEM_STATE_PENDING, ITEM_STATE_IN_PROGRESS)),
                    )
                    .order_by(DriveEncryptionItemRow.created_at.asc(), DriveEncryptionItemRow.id.asc())
                    .limit(1)
                )

            if next_item is None:
                break

            try:
                _advance_single_item(
                    repo,
                    storage,
                    scope,
                    owner_fid,
                    subdir_fid,
                    job_cur,
                    next_item,
                    vault=vstore,
                    target_mk=target_mk,
                    all_keys=all_keys,
                    lock_guard=lock_guard,
                    disk_usage_fn=disk_usage_fn,
                    disk_safety_margin_bytes=disk_safety_margin_bytes,
                    upload_chunk_bytes=upload_chunk_bytes,
                    checkpoint_hook=checkpoint_hook,
                )
            except _PauseJobSignal as sig:
                return _pause_job(sig.code, sig.message, target_state=sig.target_job_state)
            except _ItemConflictError as exc:
                _mark_item_error(
                    store,
                    next_item.id,
                    state=ITEM_STATE_CONFLICT,
                    error_code=exc.code,
                    error_message=exc.message,
                )
            except (_ItemFailedError, drive_crypto.DriveCryptoError, DriveError, APIError) as exc:
                code = getattr(exc, "code", None) or type(exc).__name__.upper()
                msg = getattr(exc, "message", None) or str(exc)
                _mark_item_error(
                    store,
                    next_item.id,
                    state=ITEM_STATE_FAILED,
                    error_code=str(code),
                    error_message=str(msg),
                )
            except Exception as exc:
                log.exception("Unexpected error during Drive encryption migration item=%s", next_item.id)
                _mark_item_error(
                    store,
                    next_item.id,
                    state=ITEM_STATE_FAILED,
                    error_code="UNEXPECTED_ERROR",
                    error_message=f"内部错误：{type(exc).__name__}",
                )

            processed_count += 1
            # Refresh job progress snapshot after each item
            with store.db_lock(), store.Session.begin() as session:
                store.begin_immediate(session)
                j_upd = session.get(DriveEncryptionJobRow, job_id, with_for_update=True)
                if j_upd is not None and j_upd.lease_token == lease_token:
                    all_its = session.scalars(
                        select(DriveEncryptionItemRow).where(DriveEncryptionItemRow.job_id == job_id)
                    ).all()
                    j_upd.progress_json = _compute_progress(all_its, extra=j_upd.progress_json)
                    j_upd.updated_at = utcnow()

        # 5. Optional authorized empty-dir trashing after all items finished
        empty_trashed: list[str] = []
        empty_skipped: list[str] = []
        authorized_empty = list(scope_json.get("authorized_empty_dirs") or [])
        if authorized_empty:
            empty_trashed, empty_skipped = _trash_authorized_empty_dirs(
                storage, scope, subdir_fid, authorized_empty, lock_guard=lock_guard
            )

        # 6. Finalize terminal job state & completion notices
        with store.db_lock(), store.Session.begin() as session:
            store.begin_immediate(session)
            j_fin = session.get(DriveEncryptionJobRow, job_id, with_for_update=True)
            assert j_fin is not None
            items = session.scalars(
                select(DriveEncryptionItemRow)
                .where(DriveEncryptionItemRow.job_id == job_id)
                .order_by(DriveEncryptionItemRow.created_at.asc(), DriveEncryptionItemRow.id.asc())
            ).all()
            if j_fin.state != JOB_STATE_RUNNING or j_fin.lease_token != lease_token:
                return serialize_migration_job(j_fin, items)
            prog = _compute_progress(items)
            failed_n = prog["failed_items"]
            conflict_n = prog["conflict_items"]
            done_n = prog["completed_items"]

            if failed_n == 0 and conflict_n == 0:
                final_state = JOB_STATE_COMPLETED
            elif done_n > 0:
                final_state = JOB_STATE_PARTIAL
            else:
                final_state = JOB_STATE_FAILED

            rem_parts: list[str] = []
            if int(scope_json.get("skipped_history_input_count") or 0) > 0:
                rem_parts.append(f"已保留 {scope_json['skipped_history_input_count']} 个历史明文 input 文件")
            if conflict_n > 0:
                rem_parts.append(f"存在 {conflict_n} 个冲突项已保留原件待人工处理")
            if failed_n > 0:
                rem_parts.append(f"存在 {failed_n} 个失败项可点击重试")
            if int(scope_json.get("preview_conflicts_count") or 0) > 0:
                rem_parts.append(f"预览阶段另有 {scope_json['preview_conflicts_count']} 个冲突/替代旧版未自动修改")

            prog["empty_dirs_trashed"] = empty_trashed
            prog["empty_dirs_skipped"] = empty_skipped
            prog["remaining_plaintext_warning"] = "；".join(rem_parts) if rem_parts else None
            prog["trash_retention_notice"] = (
                "已替换原件仅移入 Google Drive 回收站（未永久删除），仍占用 Drive 配额；"
                "确认画廊/工作流及离线恢复无误后可按需在 Google Drive 手动清理回收站。"
            )
            j_fin.state = final_state
            j_fin.lease_token = None
            j_fin.lease_until = None
            j_fin.progress_json = prog
            j_fin.version += 1
            j_fin.updated_at = utcnow()
            result = serialize_migration_job(j_fin, items)

        if result["state"] == JOB_STATE_COMPLETED:
            _cleanup_job_staging(scope, job_id)
        return result

    except _PauseJobSignal as sig:
        return _pause_job(sig.code, sig.message, target_state=sig.target_job_state)
    finally:
        if ws_lock_id:
            native.release_workspace_write_lock(repo, owner_id, ws_lock_id)
        if owns_drive and storage is not None and storage._owns_client:
            storage.client.close()
