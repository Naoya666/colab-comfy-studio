"""VPS read-only decryption, versioned metadata/thumbnail cache, and HTTP Range streaming
for Google Drive ``.cgsenc`` v1 encrypted objects.

Specification: ``docs/specs/DRIVE_CLIENT_SIDE_ENCRYPTION.md`` (§2.3, §3.4, §7).
Implementation plan: Commit 2a.

Design invariants:
- Zero FastAPI / SQLAlchemy dependencies; lazy Pillow import only under the 1-concurrency
  thumbnail decode semaphore so light worker roles (``model-worker``, ``watchdog``) stay lean.
- Strict scope isolation per ``VaultScope(owner_id, drive_account_id, native_drive_subdir)``:
  never searches keys or cache entries across users, accounts, or Canary subdirectories.
- Initial header read uses ``Range: bytes=0-65535``, validates the 64-byte fixed header P
  and bounds, fetches the exact remaining header bytes up to ``D - 1`` when needed, authenticates
  W/M/T, verifies exact total file length L and Drive ``appProperties`` / category consistency.
- Metadata and WebP thumbnails are cached strictly on disk by ``(scope_digest, file_id,
  remote_version)`` with ``0700``/``0600`` permissions, symlink rejection, atomic replacement,
  and LRU size bounding. Raw keys (``MK``/``FK``/``chunk_key``) are NEVER persisted to cache.
- Never requests Drive's native ``thumbnailLink`` for encrypted objects; missing embedded
  thumbnails yield a deterministic local placeholder.
- Streaming decryption and single-range HTTP Range (200 / 206 / 416) bind strictly to the
  remote object version, verify upstream status/Content-Range/length/identity encoding, reject
  unexpected 200 full responses or short reads, authenticate every chunk before yielding
  plaintext, and NEVER expose ciphertext length or ciphertext ETag as plaintext headers.
- Default resource budgets: cold-start header read concurrency = 4 (with 429 Retry-After
  exponential backoff), VPS thumbnail decode concurrency = 1.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import errno
import hashlib
import hmac
import io
import json
import logging
import os
import re
import secrets
import stat
import threading
import time
from collections.abc import AsyncIterator, Callable, Iterable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from ..config import settings as app_settings
from .drive_crypto import (
    CATEGORY_ENC_DIRS,
    CHUNK_SIZE,
    CIPHER_CHUNK_SIZE,
    GCM_TAG_SIZE,
    HEADER_SIZE,
    HKDF_INFO_WRAP,
    INITIAL_HEADER_READ_BYTES,
    KEY_SIZE,
    MAX_THUMB_PLAIN_BYTES,
    THUMB_MAX_EDGE,
    THUMB_MAX_PIXELS,
    THUMB_QUALITY,
    WRAPPED_FK_SIZE,
    AuthenticationError,
    CipherRangePlan,
    ContainerHeader,
    ContainerMetadata,
    FormatError,
    IntegrityError,
    InvalidKeyError,
    LegacyCiphertextError,
    MissingKeyError,
    OpenedContainer,
    RangeNotSatisfiableError,
    UnsupportedVersionError,
    _chunk_nonce_and_aad,
    compute_cipher_range,
    generate_webp_thumbnail,
    hkdf_sha256,
    inspect_drive_candidate,
    open_header,
    parse_http_range,
    parse_strict_json_object,
    validate_metadata,
    verify_app_properties,
)
from .drive_vault import (
    DriveVaultError,
    DriveVaultStore,
    VaultCorruptError,
    VaultMissingError,
    VaultScope,
    VaultScopeMismatchError,
    VaultSecurityError,
)

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants & Resource Budgets (§1.2, §2.3, §3.3, §3.4)
# ---------------------------------------------------------------------------

DEFAULT_HEADER_READ_CONCURRENCY = 4
DEFAULT_THUMB_DECODE_CONCURRENCY = 1
DEFAULT_CACHE_MAX_BYTES = 64 * 1024 * 1024  # 64 MiB bounded for 1 GiB VPS
DEFAULT_CACHE_MAX_ENTRIES = 20_000
DEFAULT_MAX_RETRIES = 4
DEFAULT_BACKOFF_BASE_SECONDS = 0.5
DEFAULT_MAX_RETRY_AFTER_SECONDS = 60.0
CACHE_SCHEMA_VERSION = 1

_RETRYABLE_STATUSES = frozenset({429, 500, 502, 503, 504})
_FILE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,200}$")
_CONTENT_RANGE_RE = re.compile(r"^\s*bytes\s+(\d+)-(\d+)/(\d+)\s*$", re.IGNORECASE)
_REMOTE_META_FIELDS = "id,name,mimeType,size,version,headRevisionId,md5Checksum,modifiedTime,parents,trashed,appProperties"

INLINE_PREVIEW_MIMES = frozenset(
    {
        "image/png",
        "image/jpeg",
        "image/webp",
        "image/gif",
        "video/mp4",
        "video/webm",
    }
)

# Deterministic local SVG placeholder when an encrypted object carries no embedded thumbnail.
ENCRYPTED_PLACEHOLDER_MIME = "image/svg+xml"
ENCRYPTED_PLACEHOLDER_SVG = (
    b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 240 240" width="240" height="240">'
    b'<rect width="240" height="240" rx="16" fill="#18181b"/>'
    b'<rect x="76" y="106" width="88" height="68" rx="10" fill="none" stroke="#a1a1aa" stroke-width="8"/>'
    b'<path d="M94 106V88a26 26 0 0 1 52 0v18" fill="none" stroke="#a1a1aa" stroke-width="8" stroke-linecap="round"/>'
    b'<circle cx="120" cy="138" r="7" fill="#a1a1aa"/>'
    b"</svg>"
)

# Process-wide default concurrency limiters (overridable per reader instance).
_GLOBAL_HEADER_SEMAPHORE = threading.BoundedSemaphore(DEFAULT_HEADER_READ_CONCURRENCY)
_GLOBAL_THUMB_DECODE_SEMAPHORE = threading.BoundedSemaphore(DEFAULT_THUMB_DECODE_CONCURRENCY)

# Statuses produced by header inspection.
STATUS_OK = "ok"
STATUS_PLAINTEXT = "plaintext"
STATUS_MISSING_KEY = "missing_key"
STATUS_CORRUPT = "corrupt"
STATUS_UNSUPPORTED_VERSION = "unsupported_version"
STATUS_LEGACY_X25519 = "legacy_x25519"
STATUS_PROPERTY_CONFLICT = "property_conflict"
STATUS_CATEGORY_CONFLICT = "category_conflict"
STATUS_VAULT_ERROR = "vault_error"

ISOLATED_STATUSES = frozenset(
    {
        STATUS_MISSING_KEY,
        STATUS_CORRUPT,
        STATUS_UNSUPPORTED_VERSION,
        STATUS_LEGACY_X25519,
        STATUS_PROPERTY_CONFLICT,
        STATUS_CATEGORY_CONFLICT,
        STATUS_VAULT_ERROR,
    }
)


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class EncryptedReaderError(Exception):
    """Base error for VPS encrypted Drive reader."""


class EncryptedReaderSecurityError(EncryptedReaderError):
    """Filesystem cache security invariant violated (symlink, bad permissions, invalid ID)."""


class EncryptedReaderVaultError(EncryptedReaderError):
    """Scoped vault is corrupted, mismatched, or violated security invariants."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(message)


class EncryptedObjectUnavailableError(EncryptedReaderError):
    """Encrypted object cannot be read (missing key, corrupt, legacy, conflict, or vault error)."""

    def __init__(
        self,
        *,
        file_id: str,
        status: str,
        reason: str,
        key_id: str | None = None,
    ) -> None:
        self.file_id = file_id
        self.status = status
        self.reason = reason
        self.key_id = key_id
        super().__init__(f"Encrypted object {file_id!r} unavailable ({status}): {reason}")


class UpstreamRangeError(EncryptedReaderError):
    """Drive upstream returned invalid status, Range mismatch, encoding, or short/over-read."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        self.status_code = status_code
        super().__init__(message)


class RemoteVersionChangedError(UpstreamRangeError):
    """Remote Drive object changed between multi-step header and slice/stream reads."""

    def __init__(self, message: str = "Remote Drive object version changed during read") -> None:
        super().__init__(message, status_code=409)


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RemoteObjectMeta:
    """Normalized Drive file metadata used to bind encrypted reads to a remote version."""

    file_id: str
    name: str | None = None
    parent_relpath: str | None = None
    size: int | None = None
    version: str | None = None
    md5_checksum: str | None = None
    modified_time: str | None = None
    app_properties: dict[str, Any] = field(default_factory=dict)
    trashed: bool = False
    mime_type: str | None = None
    parents: tuple[str, ...] = ()
    head_revision_id: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.file_id, str) or not _FILE_ID_RE.fullmatch(self.file_id):
            raise EncryptedReaderSecurityError(f"Invalid Drive file_id: {self.file_id!r}")
        if self.size is not None and (isinstance(self.size, bool) or self.size < 0):
            raise ValueError(f"Invalid remote size: {self.size!r}")

    @property
    def remote_version(self) -> str:
        """Canonical remote version token binding headRevisionId (preferred on Drive v3), md5Checksum, and size."""
        rev = str(self.head_revision_id).strip() if self.head_revision_id not in (None, "") else ""
        ver = str(self.version).strip() if self.version not in (None, "") else ""
        md5 = str(self.md5_checksum).strip().lower() if self.md5_checksum else ""
        size_s = str(self.size) if self.size is not None else ""
        mtime = str(self.modified_time).strip() if self.modified_time else ""
        if rev:
            return f"rev={rev}|md5={md5}|sz={size_s}"
        if ver or md5:
            return f"v={ver}|md5={md5}|sz={size_s}"
        if mtime or size_s:
            return f"mt={mtime}|sz={size_s}"
        return "unversioned"

    @classmethod
    def from_drive_dict(
        cls,
        raw: Mapping[str, Any],
        *,
        parent_relpath: str | None = None,
    ) -> RemoteObjectMeta:
        fid = str(raw.get("id") or raw.get("file_id") or "").strip()
        raw_size = raw.get("size")
        size: int | None = None
        if raw_size not in (None, ""):
            try:
                size = int(raw_size)
            except (TypeError, ValueError) as exc:
                raise UpstreamRangeError(f"Invalid Drive file size: {raw_size!r}") from exc
        raw_version = raw.get("version")
        version = str(raw_version).strip() if raw_version not in (None, "") else None
        raw_head_rev = raw.get("headRevisionId") or raw.get("head_revision_id")
        head_revision_id = str(raw_head_rev).strip() if isinstance(raw_head_rev, str) and raw_head_rev.strip() else None
        raw_md5 = raw.get("md5Checksum") or raw.get("md5_checksum")
        md5 = str(raw_md5).strip().lower() if isinstance(raw_md5, str) and raw_md5.strip() else None
        raw_mtime = raw.get("modifiedTime") or raw.get("modified_time")
        mtime = str(raw_mtime).strip() if isinstance(raw_mtime, str) and raw_mtime.strip() else None
        raw_props = raw.get("appProperties") if "appProperties" in raw else raw.get("app_properties")
        props = dict(raw_props) if isinstance(raw_props, Mapping) else {}
        raw_parents = raw.get("parents")
        parents = tuple(str(p) for p in raw_parents if isinstance(p, str) and p) if isinstance(raw_parents, (list, tuple)) else ()
        return cls(
            file_id=fid,
            name=str(raw["name"]) if isinstance(raw.get("name"), str) else None,
            parent_relpath=parent_relpath,
            size=size,
            version=version,
            md5_checksum=md5,
            modified_time=mtime,
            app_properties=props,
            trashed=bool(raw.get("trashed")),
            mime_type=str(raw["mimeType"]) if isinstance(raw.get("mimeType"), str) else None,
            parents=parents,
            head_revision_id=head_revision_id,
        )


@dataclass(frozen=True)
class HeaderReadResult:
    """Result of inspecting and (when possible) authenticating a Drive object's header."""

    file_id: str
    status: str  # STATUS_* constants
    is_encrypted: bool
    remote_version: str
    remote_size: int | None = None
    key_id: str | None = None
    metadata: ContainerMetadata | None = None
    has_thumb: bool = False
    thumb_webp: bytes | None = None
    data_offset: int | None = None
    expected_file_length: int | None = None
    chunk_count: int | None = None
    from_cache: bool = False
    reason: str | None = None
    error_code: str | None = None

    @property
    def readable(self) -> bool:
        return self.status == STATUS_OK and self.metadata is not None

    @property
    def isolated(self) -> bool:
        return self.status in ISOLATED_STATUSES

    def to_summary_dict(self) -> dict[str, Any]:
        """Return a non-secret dict suitable for gallery/workspace indexing and diagnostics."""
        out: dict[str, Any] = {
            "file_id": self.file_id,
            "status": self.status,
            "is_encrypted": self.is_encrypted,
            "readable": self.readable,
            "remote_version": self.remote_version,
            "remote_size": self.remote_size,
            "key_id": self.key_id,
            "has_thumb": self.has_thumb,
            "from_cache": self.from_cache,
            "reason": self.reason,
            "error_code": self.error_code,
        }
        if self.metadata is not None:
            out["metadata"] = dict(self.metadata.raw)
            out["cat"] = self.metadata.cat
            out["relpath"] = self.metadata.relpath
            out["workspace_relpath"] = self.metadata.workspace_relpath
            out["filename"] = self.metadata.filename
            out["plain_size"] = self.metadata.plain_size
            out["plain_sha256"] = self.metadata.plain_sha256
            out["mime"] = self.metadata.mime
        return out


@dataclass(frozen=True)
class ThumbnailResult:
    """Thumbnail bytes served for an encrypted object (authenticated WebP or local placeholder)."""

    file_id: str
    data: bytes
    media_type: str
    is_placeholder: bool
    from_cache: bool
    remote_version: str
    key_id: str | None = None


@dataclass(frozen=True)
class _UpstreamSliceMeta:
    start: int
    end: int
    total: int
    etag: str | None
    generation: str | None
    goog_md5_b64: str | None


@dataclass(frozen=True)
class _OpenedRemoteSession:
    opened: OpenedContainer
    meta: RemoteObjectMeta
    total_size: int
    prefix_bytes: bytes
    header_etag: str | None
    header_generation: str | None
    expected_category: str | None


# ---------------------------------------------------------------------------
# Pure Helpers (Category, MIME, HTTP Headers, ETag, Retry-After)
# ---------------------------------------------------------------------------


def expected_category_for_parent_relpath(parent_relpath: str | None) -> str | None:
    """Return expected ``.cgsenc`` category if ``parent_relpath`` lies inside a managed enc dir."""
    if not parent_relpath:
        return None
    norm = parent_relpath.strip("/")
    # Check specific namespaces first (user/_enc_workflows vs user/_enc).
    for cat, enc_dir in CATEGORY_ENC_DIRS.items():
        if norm == enc_dir or norm.startswith(enc_dir + "/"):
            return cat
    return None


def is_inline_preview_mime(mime: str | None) -> bool:
    """Return True only for allow-listed inline preview media MIME types (§3.3)."""
    if not isinstance(mime, str):
        return False
    base = mime.split(";", 1)[0].strip().lower()
    return base in INLINE_PREVIEW_MIMES


def detect_actual_media_mime(prefix: bytes) -> str | None:
    """Sniff actual image/video container magic bytes from decrypted plaintext prefix (§3.3)."""
    if not isinstance(prefix, (bytes, bytearray, memoryview)):
        return None
    head = bytes(prefix[:32])
    if len(head) >= 8 and head[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if len(head) >= 3 and head[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "image/webp"
    if len(head) >= 6 and head[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    if len(head) >= 12 and head[4:8] == b"ftyp":
        return "video/mp4"
    if len(head) >= 4 and head[:4] == b"\x1a\x45\xdf\xa3":
        return "video/webm"
    return None


def validate_webp_bytes(data: bytes, *, verify_decode: bool = False, semaphore: threading.BoundedSemaphore | None = None) -> bool:
    """Validate that ``data`` is a bounded WebP image (<= 128 KiB), optionally decoding via Pillow."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        return False
    raw = bytes(data)
    if len(raw) < 12 or len(raw) > MAX_THUMB_PLAIN_BYTES:
        return False
    if raw[:4] != b"RIFF" or raw[8:12] != b"WEBP":
        return False
    if not verify_decode:
        return True
    sem = semaphore or _GLOBAL_THUMB_DECODE_SEMAPHORE
    with sem:
        try:
            from PIL import Image
        except ImportError:
            return True
        try:
            with Image.open(io.BytesIO(raw)) as img:
                w, h = img.size
                if w <= 0 or h <= 0 or (w * h) > THUMB_MAX_PIXELS:
                    return False
                if (img.format or "").upper() != "WEBP":
                    return False
                img.load()
            return True
        except Exception:
            return False


def generate_bounded_webp_thumbnail(
    source: bytes | Path | str,
    *,
    max_edge: int = THUMB_MAX_EDGE,
    quality: int = THUMB_QUALITY,
    max_bytes: int = MAX_THUMB_PLAIN_BYTES,
    max_pixels: int = THUMB_MAX_PIXELS,
    semaphore: threading.BoundedSemaphore | None = None,
) -> bytes | None:
    """Generate a bounded WebP thumbnail under the VPS 1-concurrency decode semaphore (§1.2, §3.3)."""
    sem = semaphore or _GLOBAL_THUMB_DECODE_SEMAPHORE
    with sem:
        return generate_webp_thumbnail(
            source,
            max_edge=max_edge,
            quality=quality,
            max_bytes=max_bytes,
            max_pixels=max_pixels,
        )


def build_plaintext_etag(file_id: str, plain_sha256: str, *, variant: str = "raw") -> str:
    """Construct a plaintext-derived ETag that NEVER leaks ciphertext length or ciphertext ETag."""
    digest = hashlib.sha256(f"{variant}:{file_id}:{plain_sha256}".encode("utf-8")).hexdigest()[:24]
    return f'W/"cgs-{variant}-{digest}"'


def _parse_content_range(header_val: str | None) -> tuple[int, int, int]:
    if not isinstance(header_val, str) or not header_val.strip():
        raise UpstreamRangeError("Missing Content-Range header on 206 upstream response", status_code=502)
    m = _CONTENT_RANGE_RE.fullmatch(header_val)
    if not m:
        raise UpstreamRangeError(f"Malformed Content-Range header: {header_val!r}", status_code=502)
    start = int(m.group(1))
    end = int(m.group(2))
    total = int(m.group(3))
    if start < 0 or end < start or end >= total:
        raise UpstreamRangeError(f"Invalid Content-Range bounds: {header_val!r}", status_code=502)
    return start, end, total


def _extract_goog_md5(headers: Mapping[str, str]) -> str | None:
    raw = headers.get("x-goog-hash")
    if not raw:
        return None
    for part in raw.split(","):
        token = part.strip()
        if token.startswith("md5="):
            return token[4:].strip()
    return None


def _normalize_etag(etag: str | None) -> str | None:
    if not isinstance(etag, str):
        return None
    cleaned = etag.strip()
    return cleaned if cleaned else None


def _check_identity_encoding(headers: Mapping[str, str]) -> None:
    ce = (headers.get("content-encoding") or "").strip().lower()
    if ce and ce != "identity":
        raise UpstreamRangeError(
            f"Unexpected Content-Encoding on encrypted Drive byte range: {ce!r}",
            status_code=502,
        )


def _parse_retry_after(
    header_val: str | None,
    *,
    now: float | None = None,
    max_delay: float = DEFAULT_MAX_RETRY_AFTER_SECONDS,
) -> float | None:
    if not isinstance(header_val, str) or not header_val.strip():
        return None
    raw = header_val.strip()
    try:
        secs = float(raw)
        if secs < 0:
            return 0.0
        return min(secs, max_delay)
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        ref = time.time() if now is None else now
        delay = dt.timestamp() - ref
        return max(0.0, min(delay, max_delay))
    except (TypeError, ValueError, OverflowError):
        return None


def _retry_delay_seconds(
    attempt: int,
    retry_after_header: str | None,
    *,
    base_seconds: float = DEFAULT_BACKOFF_BASE_SECONDS,
    max_delay: float = DEFAULT_MAX_RETRY_AFTER_SECONDS,
) -> float:
    parsed = _parse_retry_after(retry_after_header, max_delay=max_delay)
    if parsed is not None:
        return parsed
    return min(base_seconds * (2**attempt), max_delay)


def _refresh_drive_token(storage: Any, failed_token: str) -> str | None:
    google = getattr(storage, "google", None)
    if google is None:
        return None
    try:
        refreshed = google.access_token("drive", refresh_mode="recover_401", failed_token=failed_token)
        if isinstance(refreshed, str) and refreshed and refreshed != failed_token:
            return refreshed
    except TypeError:
        try:
            refreshed = google.access_token("drive", failed_token=failed_token)
            if isinstance(refreshed, str) and refreshed and refreshed != failed_token:
                return refreshed
        except TypeError:
            try:
                refreshed = google.access_token("drive")
                if isinstance(refreshed, str) and refreshed and refreshed != failed_token:
                    return refreshed
            except Exception:
                return None
        except Exception:
            return None
    except Exception:
        return None
    return None


def _get_drive_token(storage: Any) -> str:
    token = storage.google.access_token("drive")
    if not isinstance(token, str) or not token:
        raise UpstreamRangeError("Missing Google Drive access token", status_code=502)
    return token


def _verify_upstream_slice_headers(
    response: httpx.Response,
    *,
    req_start: int,
    req_end: int,
    exact_end: bool,
    expected_total: int | None,
    expected_etag: str | None = None,
    expected_generation: str | None = None,
    expected_md5_hex: str | None = None,
) -> _UpstreamSliceMeta:
    """Strictly verify a Drive 206 Partial Content response per §3.4 #3."""
    if response.status_code != 206:
        if response.status_code == 200:
            raise UpstreamRangeError(
                "Upstream returned unexpected 200 OK instead of 206 Partial Content for byte range",
                status_code=502,
            )
        raise UpstreamRangeError(
            f"Upstream Drive range request failed (HTTP {response.status_code})",
            status_code=response.status_code,
        )

    _check_identity_encoding(response.headers)
    resp_start, resp_end, resp_total = _parse_content_range(response.headers.get("content-range"))
    if resp_start != req_start:
        raise UpstreamRangeError(
            f"Upstream Content-Range start mismatch: requested={req_start}, got={resp_start}",
            status_code=502,
        )

    if exact_end:
        if resp_end != req_end:
            raise UpstreamRangeError(
                f"Upstream Content-Range end mismatch: requested={req_end}, got={resp_end}",
                status_code=502,
            )
    else:
        expected_clamped_end = min(req_end, resp_total - 1)
        if resp_end != expected_clamped_end:
            raise UpstreamRangeError(
                f"Upstream Content-Range end mismatch: expected={expected_clamped_end}, got={resp_end}",
                status_code=502,
            )

    if expected_total is not None and resp_total != expected_total:
        raise RemoteVersionChangedError(
            f"Remote total size changed during read: expected={expected_total}, got={resp_total}"
        )

    expected_slice_len = resp_end - resp_start + 1
    cl_raw = response.headers.get("content-length")
    if cl_raw is not None:
        if not cl_raw.strip().isdecimal() or int(cl_raw.strip()) != expected_slice_len:
            raise UpstreamRangeError(
                f"Upstream Content-Length mismatch: header={cl_raw!r}, range_len={expected_slice_len}",
                status_code=502,
            )

    etag = _normalize_etag(response.headers.get("etag"))
    if expected_etag is not None and etag is not None and etag != expected_etag:
        raise RemoteVersionChangedError("Remote ETag changed between header and slice read")

    generation = (response.headers.get("x-goog-generation") or "").strip() or None
    if expected_generation is not None and generation is not None and generation != expected_generation:
        raise RemoteVersionChangedError("Remote x-goog-generation changed between header and slice read")

    goog_md5_b64 = _extract_goog_md5(response.headers)
    if expected_md5_hex and goog_md5_b64:
        try:
            decoded_md5_hex = base64.b64decode(goog_md5_b64, validate=True).hex()
        except (ValueError, TypeError) as exc:
            raise UpstreamRangeError("Malformed x-goog-hash md5 header from Drive", status_code=502) from exc
        if not hmac.compare_digest(decoded_md5_hex, expected_md5_hex.lower()):
            raise RemoteVersionChangedError("Remote x-goog-hash md5 mismatch against expected object version")

    return _UpstreamSliceMeta(
        start=resp_start,
        end=resp_end,
        total=resp_total,
        etag=etag,
        generation=generation,
        goog_md5_b64=goog_md5_b64,
    )


# ---------------------------------------------------------------------------
# Scoped Persistent Metadata & Thumbnail Cache (0700/0600, Symlink-Safe, LRU)
# ---------------------------------------------------------------------------


def _reject_symlink(path: Path, label: str) -> None:
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return
    except OSError as exc:
        raise EncryptedReaderSecurityError(f"Cannot inspect {label}: {exc.strerror or exc}") from exc
    if stat.S_ISLNK(st.st_mode):
        raise EncryptedReaderSecurityError(f"Refusing symlink for {label}")


def _ensure_secure_dir(path: Path, label: str) -> None:
    _reject_symlink(path, label)
    if path.exists():
        st = os.lstat(path)
        if not stat.S_ISDIR(st.st_mode):
            raise EncryptedReaderSecurityError(f"Expected directory for {label}")
        if os.name != "nt" and (stat.S_IMODE(st.st_mode) & 0o077):
            raise EncryptedReaderSecurityError(f"Insecure permissions on {label}; expected 0700")
        return
    try:
        os.mkdir(path, 0o700)
    except FileExistsError:
        st = os.lstat(path)
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
            raise EncryptedReaderSecurityError(f"Invalid directory for {label}")
        if os.name != "nt" and (stat.S_IMODE(st.st_mode) & 0o077):
            raise EncryptedReaderSecurityError(f"Insecure permissions on {label}; expected 0700")
        return
    if os.name != "nt":
        os.chmod(path, 0o700)


def _read_regular_file_strict(path: Path, *, label: str) -> bytes:
    _reject_symlink(path, label)
    open_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, open_flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise EncryptedReaderSecurityError(f"Refusing symlink for {label}") from exc
        if exc.errno == errno.ENOENT:
            raise FileNotFoundError(str(path)) from exc
        raise
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise EncryptedReaderSecurityError(f"Expected regular file for {label}")
        if os.name != "nt" and (stat.S_IMODE(st.st_mode) & 0o077):
            raise EncryptedReaderSecurityError(f"Insecure permissions on {label}; expected 0600")
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            return fh.read()
    finally:
        if fd >= 0:
            with contextlib.suppress(OSError):
                os.close(fd)


def _atomic_write_secure_file(target_path: Path, data: bytes, *, label: str) -> None:
    parent = target_path.parent
    _ensure_secure_dir(parent, f"{label} dir")
    _reject_symlink(target_path, label)
    tmp_path = parent / f".{target_path.name}.{os.getpid()}.{secrets.token_hex(8)}.tmp"
    create_flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(tmp_path, create_flags, 0o600)
    try:
        if os.name != "nt":
            os.fchmod(fd, 0o600)
        view = memoryview(data)
        written = 0
        while written < len(view):
            written += os.write(fd, view[written:])
    except Exception:
        os.close(fd)
        with contextlib.suppress(OSError):
            os.unlink(tmp_path)
        raise
    else:
        os.close(fd)

    try:
        _reject_symlink(target_path, label)
        os.replace(tmp_path, target_path)
    except Exception:
        with contextlib.suppress(OSError):
            os.unlink(tmp_path)
        raise


class EncryptedReaderCache:
    """Scope- and remote-version-keyed disk cache for authenticated metadata & WebP thumbnails.

    Never stores raw keys (``MK``/``FK``/``chunk_key``) or unauthenticated data.
    """

    def __init__(
        self,
        *,
        cache_root: Path | str | None = None,
        max_bytes: int = DEFAULT_CACHE_MAX_BYTES,
        max_entries: int = DEFAULT_CACHE_MAX_ENTRIES,
    ) -> None:
        self._root = Path(cache_root) if cache_root is not None else (app_settings.data_dir / "drive-enc-cache")
        self._max_bytes = max(0, int(max_bytes))
        self._max_entries = max(1, int(max_entries))
        self._trim_lock = threading.Lock()

    @property
    def root(self) -> Path:
        return self._root

    def _scope_dirs(self, scope: VaultScope, *, create: bool) -> tuple[Path, Path]:
        if create:
            self._root.parent.mkdir(parents=True, exist_ok=True)
            _ensure_secure_dir(self._root, "drive-enc-cache root")
            scope_dir = self._root / scope.digest
            _ensure_secure_dir(scope_dir, "drive-enc-cache scope dir")
            meta_dir = scope_dir / "meta"
            thumb_dir = scope_dir / "thumbs"
            _ensure_secure_dir(meta_dir, "drive-enc-cache meta dir")
            _ensure_secure_dir(thumb_dir, "drive-enc-cache thumbs dir")
            return meta_dir, thumb_dir
        _reject_symlink(self._root, "drive-enc-cache root")
        scope_dir = self._root / scope.digest
        _reject_symlink(scope_dir, "drive-enc-cache scope dir")
        return scope_dir / "meta", scope_dir / "thumbs"

    @staticmethod
    def _entry_stem(scope: VaultScope, file_id: str, remote_version: str) -> str:
        fid_hash = hashlib.sha256(file_id.encode("utf-8")).hexdigest()[:16]
        ver_hash = hashlib.sha256(
            f"{scope.digest}\x00{file_id}\x00{remote_version}".encode("utf-8")
        ).hexdigest()[:32]
        return f"{fid_hash}-{ver_hash}"

    @staticmethod
    def _file_prefix(file_id: str) -> str:
        return hashlib.sha256(file_id.encode("utf-8")).hexdigest()[:16] + "-"

    def get(
        self,
        scope: VaultScope,
        file_id: str,
        remote_version: str,
        *,
        load_thumb: bool = False,
    ) -> HeaderReadResult | None:
        """Load a cached authenticated header record strictly matching ``(scope, file_id, remote_version)``."""
        meta_dir, thumb_dir = self._scope_dirs(scope, create=False)
        stem = self._entry_stem(scope, file_id, remote_version)
        meta_path = meta_dir / f"{stem}.json"
        try:
            raw = _read_regular_file_strict(meta_path, label="encrypted metadata cache entry")
        except FileNotFoundError:
            return None
        except EncryptedReaderSecurityError:
            raise
        except OSError:
            return None

        try:
            obj = parse_strict_json_object(raw)
        except FormatError:
            return None

        if obj.get("schema") != CACHE_SCHEMA_VERSION:
            return None
        if obj.get("scope_digest") != scope.digest:
            return None
        if obj.get("file_id") != file_id or obj.get("remote_version") != remote_version:
            return None

        raw_meta = obj.get("metadata")
        if not isinstance(raw_meta, dict):
            return None
        try:
            metadata = validate_metadata(raw_meta)
        except FormatError:
            return None

        key_id = obj.get("key_id")
        if not isinstance(key_id, str) or len(key_id) != 32:
            return None

        has_thumb = bool(obj.get("has_thumb"))
        thumb_webp: bytes | None = None
        if load_thumb and has_thumb:
            thumb_path = thumb_dir / f"{stem}.webp"
            try:
                thumb_bytes = _read_regular_file_strict(thumb_path, label="encrypted thumbnail cache entry")
            except FileNotFoundError:
                # Thumbnail was evicted while metadata remained; signal cache miss for thumb callers.
                return None
            except EncryptedReaderSecurityError:
                raise
            except OSError:
                return None
            if not validate_webp_bytes(thumb_bytes, verify_decode=False):
                return None
            thumb_webp = thumb_bytes
            with contextlib.suppress(OSError):
                os.utime(thumb_path, None)

        with contextlib.suppress(OSError):
            os.utime(meta_path, None)

        data_offset = obj.get("data_offset")
        exp_len = obj.get("expected_file_length")
        chunk_count = obj.get("chunk_count")
        remote_size = obj.get("remote_size")
        return HeaderReadResult(
            file_id=file_id,
            status=STATUS_OK,
            is_encrypted=True,
            remote_version=remote_version,
            remote_size=int(remote_size) if isinstance(remote_size, int) and not isinstance(remote_size, bool) else None,
            key_id=key_id,
            metadata=metadata,
            has_thumb=has_thumb,
            thumb_webp=thumb_webp,
            data_offset=int(data_offset) if isinstance(data_offset, int) else None,
            expected_file_length=int(exp_len) if isinstance(exp_len, int) else None,
            chunk_count=int(chunk_count) if isinstance(chunk_count, int) else None,
            from_cache=True,
        )

    def put(self, scope: VaultScope, result: HeaderReadResult) -> None:
        """Persist an authenticated ``STATUS_OK`` header result (and optional WebP thumbnail)."""
        if not result.readable or result.metadata is None or not result.key_id:
            return
        if self._max_bytes <= 0:
            return
        meta_dir, thumb_dir = self._scope_dirs(scope, create=True)
        stem = self._entry_stem(scope, result.file_id, result.remote_version)

        # Write thumbnail first (when present) so readers seeing metadata also see the thumb.
        thumb_path = thumb_dir / f"{stem}.webp"
        if result.has_thumb and result.thumb_webp is not None:
            if not validate_webp_bytes(result.thumb_webp, verify_decode=False):
                return
            _atomic_write_secure_file(thumb_path, result.thumb_webp, label="encrypted thumbnail cache entry")

        payload = {
            "schema": CACHE_SCHEMA_VERSION,
            "scope_digest": scope.digest,
            "file_id": result.file_id,
            "remote_version": result.remote_version,
            "remote_size": result.remote_size,
            "key_id": result.key_id,
            "has_thumb": result.has_thumb,
            "data_offset": result.data_offset,
            "expected_file_length": result.expected_file_length,
            "chunk_count": result.chunk_count,
            "metadata": dict(result.metadata.raw),
            "cached_at": time.time(),
        }
        encoded = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        meta_path = meta_dir / f"{stem}.json"
        _atomic_write_secure_file(meta_path, encoded, label="encrypted metadata cache entry")
        self.trim(exclude_stems={stem})

    def invalidate_file(self, scope: VaultScope, file_id: str) -> int:
        """Remove all cached versions of ``file_id`` within ``scope``."""
        meta_dir, thumb_dir = self._scope_dirs(scope, create=False)
        prefix = self._file_prefix(file_id)
        removed = 0
        for directory in (meta_dir, thumb_dir):
            if not directory.is_dir() or directory.is_symlink():
                continue
            for entry in directory.iterdir():
                if entry.name.startswith(prefix) and not entry.is_symlink():
                    with contextlib.suppress(OSError):
                        entry.unlink(missing_ok=True)
                        removed += 1
        return removed

    def clear_scope(self, scope: VaultScope) -> int:
        """Remove all cached metadata and thumbnails for ``scope``."""
        meta_dir, thumb_dir = self._scope_dirs(scope, create=False)
        removed = 0
        for directory in (meta_dir, thumb_dir):
            if not directory.is_dir() or directory.is_symlink():
                continue
            for entry in directory.iterdir():
                if not entry.is_symlink():
                    with contextlib.suppress(OSError):
                        entry.unlink(missing_ok=True)
                        removed += 1
        return removed

    def trim(self, *, exclude_stems: set[str] | None = None) -> int:
        """Evict least-recently-used cache files across scopes when over byte or entry budget."""
        if not self._trim_lock.acquire(blocking=False):
            return 0
        try:
            if not self._root.is_dir() or self._root.is_symlink():
                return 0
            excluded = exclude_stems or set()
            files: list[tuple[float, int, Path]] = []
            total_bytes = 0
            meta_count = 0
            for dirpath, dirnames, filenames in os.walk(self._root, followlinks=False):
                dp = Path(dirpath)
                dirnames[:] = [d for d in dirnames if not (dp / d).is_symlink()]
                for name in filenames:
                    if name.startswith("."):
                        continue
                    if not (name.endswith(".json") or name.endswith(".webp")):
                        continue
                    fp = dp / name
                    try:
                        st = os.lstat(fp)
                        if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
                            continue
                    except OSError:
                        continue
                    total_bytes += int(st.st_size)
                    if name.endswith(".json"):
                        meta_count += 1
                    stem = name.rsplit(".", 1)[0]
                    if stem in excluded:
                        continue
                    files.append((float(st.st_mtime), int(st.st_size), fp))

            if total_bytes <= self._max_bytes and meta_count <= self._max_entries:
                return 0

            files.sort(key=lambda item: item[0])
            removed = 0
            for _mtime, sz, fp in files:
                if total_bytes <= self._max_bytes and meta_count <= self._max_entries:
                    break
                try:
                    fp.unlink(missing_ok=True)
                except OSError:
                    continue
                total_bytes -= sz
                if fp.name.endswith(".json"):
                    meta_count -= 1
                removed += 1
            return removed
        finally:
            self._trim_lock.release()


# ---------------------------------------------------------------------------
# Streaming Chunk Verifiers (Sync & Async, O(64 KiB) Memory)
# ---------------------------------------------------------------------------


class _DecryptedChunkStepper:
    """Stateful chunk-by-chunk AEAD decryptor shared by sync and async streams."""

    def __init__(
        self,
        opened: OpenedContainer,
        *,
        plan: CipherRangePlan | None,
    ) -> None:
        self._opened = opened
        self._plan = plan
        self._aead = AESGCM(opened.chunk_key)
        self._header_raw = opened.header.raw_bytes
        self._plain_size = opened.metadata.plain_size
        self._chunk_count = opened.chunk_count

        if plan is None:
            self._first_chunk = 0
            self._last_chunk = opened.chunk_count - 1
            self._expected_cipher_total = opened.expected_file_length - opened.header.data_offset
            self._expected_plain_total = self._plain_size
            self._sha256: hashlib._Hash | None = hashlib.sha256()
        else:
            self._first_chunk = plan.first_chunk
            self._last_chunk = plan.last_chunk
            self._expected_cipher_total = plan.cipher_length
            self._expected_plain_total = plan.plain_length
            self._sha256 = None

        self._next_chunk = self._first_chunk
        self._buf = bytearray()
        self._cipher_consumed = 0
        self._plain_yielded = 0

    @property
    def expected_cipher_total(self) -> int:
        return self._expected_cipher_total

    def _expected_plain_len(self, index: int) -> int:
        is_final = index == self._chunk_count - 1
        if self._plain_size == 0:
            return 0
        if not is_final:
            return CHUNK_SIZE
        rem = self._plain_size % CHUNK_SIZE
        return CHUNK_SIZE if rem == 0 else rem

    def feed(self, raw_bytes: bytes) -> list[bytes]:
        """Accept raw ciphertext bytes and return authenticated plaintext pieces ready to yield."""
        if not raw_bytes:
            return []
        self._cipher_consumed += len(raw_bytes)
        if self._cipher_consumed > self._expected_cipher_total:
            raise UpstreamRangeError(
                f"Upstream delivered more ciphertext bytes than expected "
                f"({self._cipher_consumed} > {self._expected_cipher_total})",
                status_code=502,
            )
        self._buf.extend(raw_bytes)
        out: list[bytes] = []

        while self._next_chunk <= self._last_chunk:
            idx = self._next_chunk
            expected_plain_len = self._expected_plain_len(idx)
            expected_cipher_len = expected_plain_len + GCM_TAG_SIZE
            if len(self._buf) < expected_cipher_len:
                break

            cipher_chunk = bytes(self._buf[:expected_cipher_len])
            del self._buf[:expected_cipher_len]

            is_final = idx == self._chunk_count - 1
            nonce, aad = _chunk_nonce_and_aad(self._header_raw, idx, is_final=is_final)
            try:
                plain_chunk = self._aead.decrypt(nonce, cipher_chunk, aad)
            except InvalidTag as exc:
                raise AuthenticationError(f"Chunk {idx} authentication failed") from exc
            if len(plain_chunk) != expected_plain_len:
                raise IntegrityError(
                    f"Chunk {idx} plaintext length mismatch: expected {expected_plain_len}, got {len(plain_chunk)}"
                )

            if self._plan is None:
                assert self._sha256 is not None
                self._sha256.update(plain_chunk)
                piece = plain_chunk
            else:
                lo = self._plan.first_chunk_trim_start if idx == self._plan.first_chunk else 0
                hi = self._plan.last_chunk_trim_end if idx == self._plan.last_chunk else len(plain_chunk)
                piece = plain_chunk[lo:hi]

            self._plain_yielded += len(piece)
            if piece:
                out.append(piece)
            self._next_chunk += 1

        return out

    def finish(self) -> None:
        """Verify stream completeness, zero trailing bytes, exact length, and full SHA-256 (for 200)."""
        if self._next_chunk <= self._last_chunk or self._buf:
            raise UpstreamRangeError(
                f"Short ciphertext read: consumed {self._cipher_consumed} of {self._expected_cipher_total} bytes",
                status_code=502,
            )
        if self._cipher_consumed != self._expected_cipher_total:
            raise UpstreamRangeError(
                f"Ciphertext length mismatch: consumed={self._cipher_consumed}, expected={self._expected_cipher_total}",
                status_code=502,
            )
        if self._plain_yielded != self._expected_plain_total:
            raise IntegrityError(
                f"Plaintext length mismatch: yielded={self._plain_yielded}, expected={self._expected_plain_total}"
            )
        if self._plan is None:
            assert self._sha256 is not None
            actual_sha = self._sha256.hexdigest()
            if not hmac.compare_digest(actual_sha, self._opened.metadata.plain_sha256):
                raise IntegrityError(
                    f"Plaintext SHA-256 mismatch: expected {self._opened.metadata.plain_sha256}, got {actual_sha}"
                )


class PreparedDecryptedStream:
    """Synchronous streaming handle for decrypted Drive content (HTTP 200 or 206)."""

    def __init__(
        self,
        *,
        file_id: str,
        opened: OpenedContainer,
        remote_version: str,
        plan: CipherRangePlan | None,
        cipher_chunks_iter: Callable[[], Iterator[bytes]],
        closer: Callable[[], None],
        post_verify: Callable[[], None] | None = None,
    ) -> None:
        self.file_id = file_id
        self.opened = opened
        self.metadata = opened.metadata
        self.key_id = opened.header.key_id_hex
        self.remote_version = remote_version
        self.plan = plan
        self.status_code = 206 if plan is not None else 200
        self.content_length = plan.plain_length if plan is not None else opened.metadata.plain_size
        self.content_range = (
            f"bytes {plan.plain_start}-{plan.plain_end}/{opened.metadata.plain_size}"
            if plan is not None
            else None
        )
        self.accept_ranges = "bytes"
        self.mime = opened.metadata.mime
        self.filename = opened.metadata.filename
        self.etag = build_plaintext_etag(file_id, opened.metadata.plain_sha256, variant="raw")
        self._cipher_chunks_iter = cipher_chunks_iter
        self._closer = closer
        self._post_verify = post_verify
        self._closed = False
        self._consumed = False

    @property
    def headers(self) -> dict[str, str]:
        hdrs = {
            "Accept-Ranges": self.accept_ranges,
            "Content-Length": str(self.content_length),
            "ETag": self.etag,
        }
        if self.content_range is not None:
            hdrs["Content-Range"] = self.content_range
        return hdrs

    def iter_bytes(self) -> Iterator[bytes]:
        if self._consumed:
            raise RuntimeError("PreparedDecryptedStream can only be consumed once")
        self._consumed = True
        stepper = _DecryptedChunkStepper(self.opened, plan=self.plan)
        try:
            for raw in self._cipher_chunks_iter():
                if not raw:
                    continue
                for plain_piece in stepper.feed(raw):
                    yield plain_piece
            stepper.finish()
            if self._post_verify is not None:
                self._post_verify()
        finally:
            self.close()

    def read_all(self, *, max_bytes: int | None = None) -> bytes:
        if max_bytes is not None and self.content_length > max_bytes:
            self.close()
            raise ValueError(f"Plaintext size {self.content_length} exceeds max_bytes={max_bytes}")
        buf = bytearray()
        for piece in self.iter_bytes():
            if max_bytes is not None and len(buf) + len(piece) > max_bytes:
                raise ValueError(f"Decrypted stream exceeded max_bytes={max_bytes}")
            buf.extend(piece)
        return bytes(buf)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._closer()

    def __enter__(self) -> PreparedDecryptedStream:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class PreparedAsyncDecryptedStream:
    """Asynchronous streaming handle for FastAPI StreamingResponse (HTTP 200 or 206)."""

    def __init__(
        self,
        *,
        file_id: str,
        opened: OpenedContainer,
        remote_version: str,
        plan: CipherRangePlan | None,
        cipher_chunks_aiter: Callable[[], AsyncIterator[bytes]],
        acloser: Callable[[], Any],
        post_verify: Callable[[], Any] | None = None,
    ) -> None:
        self.file_id = file_id
        self.opened = opened
        self.metadata = opened.metadata
        self.key_id = opened.header.key_id_hex
        self.remote_version = remote_version
        self.plan = plan
        self.status_code = 206 if plan is not None else 200
        self.content_length = plan.plain_length if plan is not None else opened.metadata.plain_size
        self.content_range = (
            f"bytes {plan.plain_start}-{plan.plain_end}/{opened.metadata.plain_size}"
            if plan is not None
            else None
        )
        self.accept_ranges = "bytes"
        self.mime = opened.metadata.mime
        self.filename = opened.metadata.filename
        self.etag = build_plaintext_etag(file_id, opened.metadata.plain_sha256, variant="raw")
        self._cipher_chunks_aiter = cipher_chunks_aiter
        self._acloser = acloser
        self._post_verify = post_verify
        self._closed = False
        self._consumed = False

    @property
    def headers(self) -> dict[str, str]:
        hdrs = {
            "Accept-Ranges": self.accept_ranges,
            "Content-Length": str(self.content_length),
            "ETag": self.etag,
        }
        if self.content_range is not None:
            hdrs["Content-Range"] = self.content_range
        return hdrs

    async def aiter_bytes(self) -> AsyncIterator[bytes]:
        if self._consumed:
            raise RuntimeError("PreparedAsyncDecryptedStream can only be consumed once")
        self._consumed = True
        stepper = _DecryptedChunkStepper(self.opened, plan=self.plan)
        try:
            async for raw in self._cipher_chunks_aiter():
                if not raw:
                    continue
                for plain_piece in stepper.feed(raw):
                    yield plain_piece
            stepper.finish()
            if self._post_verify is not None:
                maybe = self._post_verify()
                if asyncio.iscoroutine(maybe):
                    await maybe
        finally:
            await self.aclose()

    async def aclose(self) -> None:
        if not self._closed:
            self._closed = True
            res = self._acloser()
            if asyncio.iscoroutine(res):
                await res

    async def __aenter__(self) -> PreparedAsyncDecryptedStream:
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self.aclose()


# ---------------------------------------------------------------------------
# DriveEncryptedReader
# ---------------------------------------------------------------------------


class DriveEncryptedReader:
    """Unified VPS read-only client for Google Drive ``.cgsenc`` v1 objects."""

    def __init__(
        self,
        *,
        vault: DriveVaultStore | None = None,
        cache: EncryptedReaderCache | None = None,
        header_concurrency: int = DEFAULT_HEADER_READ_CONCURRENCY,
        thumb_decode_concurrency: int = DEFAULT_THUMB_DECODE_CONCURRENCY,
        max_retries: int = DEFAULT_MAX_RETRIES,
        backoff_base_seconds: float = DEFAULT_BACKOFF_BASE_SECONDS,
        max_retry_after_seconds: float = DEFAULT_MAX_RETRY_AFTER_SECONDS,
        sleeper: Callable[[float], Any] | None = None,
        async_sleeper: Callable[[float], Any] | None = None,
    ) -> None:
        self._vault = vault if vault is not None else DriveVaultStore()
        self._cache = cache if cache is not None else EncryptedReaderCache()
        self._header_concurrency = max(1, int(header_concurrency))
        self._thumb_decode_concurrency = max(1, int(thumb_decode_concurrency))
        self._header_sem = (
            _GLOBAL_HEADER_SEMAPHORE
            if self._header_concurrency == DEFAULT_HEADER_READ_CONCURRENCY and cache is None and vault is None
            else threading.BoundedSemaphore(self._header_concurrency)
        )
        self._thumb_sem = (
            _GLOBAL_THUMB_DECODE_SEMAPHORE
            if self._thumb_decode_concurrency == DEFAULT_THUMB_DECODE_CONCURRENCY and cache is None and vault is None
            else threading.BoundedSemaphore(self._thumb_decode_concurrency)
        )
        self._max_retries = max(1, int(max_retries))
        self._backoff_base = max(0.0, float(backoff_base_seconds))
        self._max_retry_after = max(0.0, float(max_retry_after_seconds))
        self._sleeper = sleeper
        self._async_sleeper = async_sleeper

    @property
    def cache(self) -> EncryptedReaderCache:
        return self._cache

    @property
    def header_concurrency(self) -> int:
        return self._header_concurrency

    @property
    def thumb_decode_concurrency(self) -> int:
        return self._thumb_decode_concurrency

    def _sleep_sync(self, seconds: float, storage: Any = None) -> None:
        if seconds <= 0:
            return
        if self._sleeper is not None:
            self._sleeper(seconds)
            return
        storage_sleeper = getattr(storage, "sleeper", None)
        if callable(storage_sleeper):
            storage_sleeper(seconds)
            return
        time.sleep(seconds)

    async def _sleep_async(self, seconds: float) -> None:
        if seconds <= 0:
            return
        if self._async_sleeper is not None:
            res = self._async_sleeper(seconds)
            if asyncio.iscoroutine(res):
                await res
            return
        await asyncio.sleep(seconds)

    # ------------------------------------------------------------------
    # Remote Metadata & Keyring Helpers
    # ------------------------------------------------------------------

    def fetch_remote_meta(
        self,
        storage: Any,
        file_id: str,
        *,
        parent_relpath: str | None = None,
    ) -> RemoteObjectMeta:
        """Fetch Drive object metadata (strictly WITHOUT ``thumbnailLink``)."""
        if not isinstance(file_id, str) or not _FILE_ID_RE.fullmatch(file_id):
            raise EncryptedReaderSecurityError(f"Invalid Drive file_id: {file_id!r}")
        url = f"{storage.base_url}/files/{quote(file_id, safe='')}"
        token = _get_drive_token(storage)
        recovered_401 = False

        for attempt in range(self._max_retries):
            try:
                resp = storage.client.request(
                    "GET",
                    url,
                    params={"fields": _REMOTE_META_FIELDS},
                    headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
                )
            except httpx.HTTPError as exc:
                if attempt + 1 >= self._max_retries:
                    raise UpstreamRangeError("Failed fetching Drive file metadata", status_code=502) from exc
                self._sleep_sync(
                    _retry_delay_seconds(attempt, None, base_seconds=self._backoff_base, max_delay=self._max_retry_after),
                    storage,
                )
                continue

            if resp.status_code == 401 and not recovered_401:
                recovered_401 = True
                refreshed = _refresh_drive_token(storage, token)
                if refreshed:
                    token = refreshed
                    continue

            if resp.status_code in _RETRYABLE_STATUSES and attempt + 1 < self._max_retries:
                delay = _retry_delay_seconds(
                    attempt,
                    resp.headers.get("retry-after"),
                    base_seconds=self._backoff_base,
                    max_delay=self._max_retry_after,
                )
                self._sleep_sync(delay, storage)
                continue

            if resp.status_code != 200:
                raise UpstreamRangeError(
                    f"Drive metadata request failed (HTTP {resp.status_code})",
                    status_code=resp.status_code,
                )
            try:
                payload = resp.json()
            except ValueError as exc:
                raise UpstreamRangeError("Drive metadata response is not valid JSON", status_code=502) from exc
            if not isinstance(payload, dict):
                raise UpstreamRangeError("Drive metadata response is not a JSON object", status_code=502)
            return RemoteObjectMeta.from_drive_dict(payload, parent_relpath=parent_relpath)

        raise UpstreamRangeError("Drive metadata request exhausted retries", status_code=502)

    async def fetch_remote_meta_async(
        self,
        storage: Any,
        async_client: httpx.AsyncClient,
        file_id: str,
        *,
        parent_relpath: str | None = None,
    ) -> RemoteObjectMeta:
        """Async fetch of Drive object metadata (strictly WITHOUT ``thumbnailLink``)."""
        if not isinstance(file_id, str) or not _FILE_ID_RE.fullmatch(file_id):
            raise EncryptedReaderSecurityError(f"Invalid Drive file_id: {file_id!r}")
        url = f"{storage.base_url}/files/{quote(file_id, safe='')}"
        token = await asyncio.to_thread(_get_drive_token, storage)
        recovered_401 = False

        for attempt in range(self._max_retries):
            try:
                resp = await async_client.request(
                    "GET",
                    url,
                    params={"fields": _REMOTE_META_FIELDS},
                    headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
                )
            except httpx.HTTPError as exc:
                if attempt + 1 >= self._max_retries:
                    raise UpstreamRangeError("Failed fetching Drive file metadata", status_code=502) from exc
                await self._sleep_async(
                    _retry_delay_seconds(attempt, None, base_seconds=self._backoff_base, max_delay=self._max_retry_after)
                )
                continue

            if resp.status_code == 401 and not recovered_401:
                recovered_401 = True
                refreshed = await asyncio.to_thread(_refresh_drive_token, storage, token)
                if refreshed:
                    token = refreshed
                    continue

            if resp.status_code in _RETRYABLE_STATUSES and attempt + 1 < self._max_retries:
                delay = _retry_delay_seconds(
                    attempt,
                    resp.headers.get("retry-after"),
                    base_seconds=self._backoff_base,
                    max_delay=self._max_retry_after,
                )
                await self._sleep_async(delay)
                continue

            if resp.status_code != 200:
                raise UpstreamRangeError(
                    f"Drive metadata request failed (HTTP {resp.status_code})",
                    status_code=resp.status_code,
                )
            try:
                payload = resp.json()
            except ValueError as exc:
                raise UpstreamRangeError("Drive metadata response is not valid JSON", status_code=502) from exc
            if not isinstance(payload, dict):
                raise UpstreamRangeError("Drive metadata response is not a JSON object", status_code=502)
            return RemoteObjectMeta.from_drive_dict(payload, parent_relpath=parent_relpath)

        raise UpstreamRangeError("Drive metadata request exhausted retries", status_code=502)

    def _load_scoped_keyring(self, scope: VaultScope) -> tuple[dict[str, bytes] | None, str | None, str | None]:
        """Load keyring strictly for ``scope``. Returns ``(keyring, error_code, error_reason)``."""
        try:
            return self._vault.get_keyring(scope, include_pending=False), None, None
        except VaultMissingError:
            return {}, None, None
        except VaultScopeMismatchError as exc:
            return None, "VAULT_SCOPE_MISMATCH", str(exc)
        except VaultSecurityError as exc:
            return None, "VAULT_SECURITY_ERROR", str(exc)
        except VaultCorruptError as exc:
            return None, "VAULT_CORRUPT", str(exc)
        except DriveVaultError as exc:
            return None, "VAULT_ERROR", str(exc)

    def _coerce_remote_meta(
        self,
        storage: Any,
        obj_or_id: RemoteObjectMeta | Mapping[str, Any] | str,
        *,
        parent_relpath: str | None = None,
    ) -> RemoteObjectMeta:
        if isinstance(obj_or_id, RemoteObjectMeta):
            if parent_relpath is not None and obj_or_id.parent_relpath is None:
                return RemoteObjectMeta(
                    file_id=obj_or_id.file_id,
                    name=obj_or_id.name,
                    parent_relpath=parent_relpath,
                    size=obj_or_id.size,
                    version=obj_or_id.version,
                    md5_checksum=obj_or_id.md5_checksum,
                    modified_time=obj_or_id.modified_time,
                    app_properties=dict(obj_or_id.app_properties),
                    trashed=obj_or_id.trashed,
                    mime_type=obj_or_id.mime_type,
                    parents=obj_or_id.parents,
                )
            return obj_or_id
        if isinstance(obj_or_id, Mapping):
            return RemoteObjectMeta.from_drive_dict(obj_or_id, parent_relpath=parent_relpath)
        if isinstance(obj_or_id, str):
            return self.fetch_remote_meta(storage, obj_or_id, parent_relpath=parent_relpath)
        raise TypeError("obj_or_id must be RemoteObjectMeta, Mapping, or Drive file_id str")

    # ------------------------------------------------------------------
    # Low-level Range Fetching (Sync & Async)
    # ------------------------------------------------------------------

    def _fetch_range_bytes_sync(
        self,
        storage: Any,
        file_id: str,
        *,
        start: int,
        end: int,
        exact_end: bool,
        expected_total: int | None = None,
        expected_etag: str | None = None,
        expected_generation: str | None = None,
        expected_md5_hex: str | None = None,
    ) -> tuple[bytes, _UpstreamSliceMeta]:
        url = f"{storage.base_url}/files/{quote(file_id, safe='')}?alt=media"
        token = _get_drive_token(storage)
        recovered_401 = False

        for attempt in range(self._max_retries):
            headers = {
                "Authorization": f"Bearer {token}",
                "Accept-Encoding": "identity",
                "Range": f"bytes={start}-{end}",
            }
            try:
                with storage.client.stream("GET", url, headers=headers, follow_redirects=False) as resp:
                    if resp.status_code == 401 and not recovered_401:
                        recovered_401 = True
                        refreshed = _refresh_drive_token(storage, token)
                        if refreshed:
                            token = refreshed
                            continue

                    if resp.status_code in _RETRYABLE_STATUSES and attempt + 1 < self._max_retries:
                        delay = _retry_delay_seconds(
                            attempt,
                            resp.headers.get("retry-after"),
                            base_seconds=self._backoff_base,
                            max_delay=self._max_retry_after,
                        )
                        self._sleep_sync(delay, storage)
                        continue

                    slice_meta = _verify_upstream_slice_headers(
                        resp,
                        req_start=start,
                        req_end=end,
                        exact_end=exact_end,
                        expected_total=expected_total,
                        expected_etag=expected_etag,
                        expected_generation=expected_generation,
                        expected_md5_hex=expected_md5_hex,
                    )
                    expected_len = slice_meta.end - slice_meta.start + 1
                    buf = bytearray()
                    for chunk in resp.iter_bytes(CHUNK_SIZE):
                        if not chunk:
                            continue
                        if len(buf) + len(chunk) > expected_len:
                            raise UpstreamRangeError(
                                f"Upstream over-delivered range bytes ({len(buf) + len(chunk)} > {expected_len})",
                                status_code=502,
                            )
                        buf.extend(chunk)
                    if len(buf) != expected_len:
                        raise UpstreamRangeError(
                            f"Upstream short read on range bytes={start}-{end}: expected={expected_len}, got={len(buf)}",
                            status_code=502,
                        )
                    return bytes(buf), slice_meta
            except httpx.HTTPError as exc:
                if attempt + 1 >= self._max_retries:
                    raise UpstreamRangeError("Drive range HTTP request failed", status_code=502) from exc
                delay = _retry_delay_seconds(
                    attempt,
                    None,
                    base_seconds=self._backoff_base,
                    max_delay=self._max_retry_after,
                )
                self._sleep_sync(delay, storage)
                continue

        raise UpstreamRangeError("Drive range request exhausted retries", status_code=502)

    async def _fetch_range_bytes_async(
        self,
        storage: Any,
        async_client: httpx.AsyncClient,
        file_id: str,
        *,
        start: int,
        end: int,
        exact_end: bool,
        expected_total: int | None = None,
        expected_etag: str | None = None,
        expected_generation: str | None = None,
        expected_md5_hex: str | None = None,
    ) -> tuple[bytes, _UpstreamSliceMeta]:
        url = f"{storage.base_url}/files/{quote(file_id, safe='')}?alt=media"
        token = await asyncio.to_thread(_get_drive_token, storage)
        recovered_401 = False

        for attempt in range(self._max_retries):
            headers = {
                "Authorization": f"Bearer {token}",
                "Accept-Encoding": "identity",
                "Range": f"bytes={start}-{end}",
            }
            try:
                async with async_client.stream("GET", url, headers=headers, follow_redirects=False) as resp:
                    if resp.status_code == 401 and not recovered_401:
                        recovered_401 = True
                        refreshed = await asyncio.to_thread(_refresh_drive_token, storage, token)
                        if refreshed:
                            token = refreshed
                            continue

                    if resp.status_code in _RETRYABLE_STATUSES and attempt + 1 < self._max_retries:
                        delay = _retry_delay_seconds(
                            attempt,
                            resp.headers.get("retry-after"),
                            base_seconds=self._backoff_base,
                            max_delay=self._max_retry_after,
                        )
                        await self._sleep_async(delay)
                        continue

                    slice_meta = _verify_upstream_slice_headers(
                        resp,
                        req_start=start,
                        req_end=end,
                        exact_end=exact_end,
                        expected_total=expected_total,
                        expected_etag=expected_etag,
                        expected_generation=expected_generation,
                        expected_md5_hex=expected_md5_hex,
                    )
                    expected_len = slice_meta.end - slice_meta.start + 1
                    buf = bytearray()
                    async for chunk in resp.aiter_bytes(CHUNK_SIZE):
                        if not chunk:
                            continue
                        if len(buf) + len(chunk) > expected_len:
                            raise UpstreamRangeError(
                                f"Upstream over-delivered range bytes ({len(buf) + len(chunk)} > {expected_len})",
                                status_code=502,
                            )
                        buf.extend(chunk)
                    if len(buf) != expected_len:
                        raise UpstreamRangeError(
                            f"Upstream short read on range bytes={start}-{end}: expected={expected_len}, got={len(buf)}",
                            status_code=502,
                        )
                    return bytes(buf), slice_meta
            except httpx.HTTPError as exc:
                if attempt + 1 >= self._max_retries:
                    raise UpstreamRangeError("Drive range HTTP request failed", status_code=502) from exc
                delay = _retry_delay_seconds(
                    attempt,
                    None,
                    base_seconds=self._backoff_base,
                    max_delay=self._max_retry_after,
                )
                await self._sleep_async(delay)
                continue

        raise UpstreamRangeError("Drive range request exhausted retries", status_code=502)

    def _open_range_stream_sync(
        self,
        storage: Any,
        file_id: str,
        *,
        start: int,
        end: int,
        expected_total: int,
        expected_etag: str | None,
        expected_generation: str | None,
        expected_md5_hex: str | None = None,
    ) -> tuple[httpx.Response, _UpstreamSliceMeta]:
        """Open a persistent streaming 206 HTTP response for ciphertext slice ``[start, end]``."""
        url = f"{storage.base_url}/files/{quote(file_id, safe='')}?alt=media"
        token = _get_drive_token(storage)
        recovered_401 = False

        for attempt in range(self._max_retries):
            headers = {
                "Authorization": f"Bearer {token}",
                "Accept-Encoding": "identity",
                "Range": f"bytes={start}-{end}",
            }
            req = storage.client.build_request("GET", url, headers=headers)
            try:
                resp = storage.client.send(req, stream=True, follow_redirects=False)
            except httpx.HTTPError as exc:
                if attempt + 1 >= self._max_retries:
                    raise UpstreamRangeError("Drive streaming range request failed", status_code=502) from exc
                self._sleep_sync(
                    _retry_delay_seconds(attempt, None, base_seconds=self._backoff_base, max_delay=self._max_retry_after),
                    storage,
                )
                continue

            if resp.status_code == 401 and not recovered_401:
                recovered_401 = True
                resp.close()
                refreshed = _refresh_drive_token(storage, token)
                if refreshed:
                    token = refreshed
                    continue
                raise UpstreamRangeError("Drive authentication failed (HTTP 401)", status_code=401)

            if resp.status_code in _RETRYABLE_STATUSES and attempt + 1 < self._max_retries:
                retry_after = resp.headers.get("retry-after")
                resp.close()
                delay = _retry_delay_seconds(
                    attempt,
                    retry_after,
                    base_seconds=self._backoff_base,
                    max_delay=self._max_retry_after,
                )
                self._sleep_sync(delay, storage)
                continue

            try:
                slice_meta = _verify_upstream_slice_headers(
                    resp,
                    req_start=start,
                    req_end=end,
                    exact_end=True,
                    expected_total=expected_total,
                    expected_etag=expected_etag,
                    expected_generation=expected_generation,
                    expected_md5_hex=expected_md5_hex,
                )
            except Exception:
                resp.close()
                raise
            return resp, slice_meta

        raise UpstreamRangeError("Drive streaming range request exhausted retries", status_code=502)

    async def _open_range_stream_async(
        self,
        storage: Any,
        async_client: httpx.AsyncClient,
        file_id: str,
        *,
        start: int,
        end: int,
        expected_total: int,
        expected_etag: str | None,
        expected_generation: str | None,
        expected_md5_hex: str | None = None,
    ) -> tuple[httpx.Response, _UpstreamSliceMeta]:
        """Open a persistent async streaming 206 HTTP response for ciphertext slice ``[start, end]``."""
        url = f"{storage.base_url}/files/{quote(file_id, safe='')}?alt=media"
        token = await asyncio.to_thread(_get_drive_token, storage)
        recovered_401 = False

        for attempt in range(self._max_retries):
            headers = {
                "Authorization": f"Bearer {token}",
                "Accept-Encoding": "identity",
                "Range": f"bytes={start}-{end}",
            }
            req = async_client.build_request("GET", url, headers=headers)
            try:
                resp = await async_client.send(req, stream=True, follow_redirects=False)
            except httpx.HTTPError as exc:
                if attempt + 1 >= self._max_retries:
                    raise UpstreamRangeError("Drive async streaming range request failed", status_code=502) from exc
                await self._sleep_async(
                    _retry_delay_seconds(attempt, None, base_seconds=self._backoff_base, max_delay=self._max_retry_after)
                )
                continue

            if resp.status_code == 401 and not recovered_401:
                recovered_401 = True
                await resp.aclose()
                refreshed = await asyncio.to_thread(_refresh_drive_token, storage, token)
                if refreshed:
                    token = refreshed
                    continue
                raise UpstreamRangeError("Drive authentication failed (HTTP 401)", status_code=401)

            if resp.status_code in _RETRYABLE_STATUSES and attempt + 1 < self._max_retries:
                retry_after = resp.headers.get("retry-after")
                await resp.aclose()
                delay = _retry_delay_seconds(
                    attempt,
                    retry_after,
                    base_seconds=self._backoff_base,
                    max_delay=self._max_retry_after,
                )
                await self._sleep_async(delay)
                continue

            try:
                slice_meta = _verify_upstream_slice_headers(
                    resp,
                    req_start=start,
                    req_end=end,
                    exact_end=True,
                    expected_total=expected_total,
                    expected_etag=expected_etag,
                    expected_generation=expected_generation,
                    expected_md5_hex=expected_md5_hex,
                )
            except Exception:
                await resp.aclose()
                raise
            return resp, slice_meta

        raise UpstreamRangeError("Drive async streaming range request exhausted retries", status_code=502)

    def _precheck_unwrap_w(
        self,
        *,
        scope: VaultScope,
        meta: RemoteObjectMeta,
        header: ContainerHeader,
        prefix_bytes: bytes,
        total_size: int,
    ) -> HeaderReadResult | None:
        """Per §3.4 #1: verify scoped key availability & unwrap W BEFORE fetching bytes 65536..D-1."""
        if len(prefix_bytes) < HEADER_SIZE + WRAPPED_FK_SIZE:
            return HeaderReadResult(
                file_id=meta.file_id,
                status=STATUS_CORRUPT,
                is_encrypted=True,
                remote_version=meta.remote_version,
                remote_size=total_size,
                key_id=header.key_id_hex,
                reason="Truncated wrapped file key section W",
                error_code="CORRUPT_TRUNCATED",
            )
        keyring, vault_err_code, vault_err_reason = self._load_scoped_keyring(scope)
        if keyring is None:
            return HeaderReadResult(
                file_id=meta.file_id,
                status=STATUS_VAULT_ERROR,
                is_encrypted=True,
                remote_version=meta.remote_version,
                remote_size=total_size,
                key_id=header.key_id_hex,
                reason=vault_err_reason or "Vault error",
                error_code=vault_err_code or "VAULT_ERROR",
            )
        mk = keyring.get(header.key_id_hex)
        if mk is None:
            return HeaderReadResult(
                file_id=meta.file_id,
                status=STATUS_MISSING_KEY,
                is_encrypted=True,
                remote_version=meta.remote_version,
                remote_size=total_size,
                key_id=header.key_id_hex,
                reason=f"Missing decryption key for key_id={header.key_id_hex}",
                error_code="MISSING_KEY",
            )
        wrap_key = hkdf_sha256(mk, header.salt, HKDF_INFO_WRAP)
        w_bytes = bytes(prefix_bytes[HEADER_SIZE : HEADER_SIZE + WRAPPED_FK_SIZE])
        try:
            fk = AESGCM(wrap_key).decrypt(header.wrap_nonce, w_bytes, header.raw_bytes)
        except InvalidTag:
            return HeaderReadResult(
                file_id=meta.file_id,
                status=STATUS_CORRUPT,
                is_encrypted=True,
                remote_version=meta.remote_version,
                remote_size=total_size,
                key_id=header.key_id_hex,
                reason="Failed to unwrap file key (W tag mismatch)",
                error_code="CORRUPT_HEADER",
            )
        if len(fk) != KEY_SIZE:
            return HeaderReadResult(
                file_id=meta.file_id,
                status=STATUS_CORRUPT,
                is_encrypted=True,
                remote_version=meta.remote_version,
                remote_size=total_size,
                key_id=header.key_id_hex,
                reason="Unwrapped file key has invalid length",
                error_code="CORRUPT_HEADER",
            )
        return None

    # ------------------------------------------------------------------
    # Header Opening & Authentication (§3.4 Step 1)
    # ------------------------------------------------------------------

    def _authenticate_prefix(
        self,
        *,
        scope: VaultScope,
        meta: RemoteObjectMeta,
        prefix_bytes: bytes,
        total_size: int,
        expected_category: str | None,
        verify_thumb_decode: bool,
    ) -> tuple[HeaderReadResult, OpenedContainer | None]:
        """Classify candidate, unwrap W, authenticate M/T, and verify total length & properties."""
        insp = inspect_drive_candidate(
            name=meta.name,
            parent_relpath=meta.parent_relpath,
            app_properties=meta.app_properties,
            prefix_bytes=prefix_bytes,
        )
        if insp.status == "plaintext":
            return (
                HeaderReadResult(
                    file_id=meta.file_id,
                    status=STATUS_PLAINTEXT,
                    is_encrypted=False,
                    remote_version=meta.remote_version,
                    remote_size=total_size,
                ),
                None,
            )
        if insp.status != "v1_candidate" or insp.header is None:
            return (
                HeaderReadResult(
                    file_id=meta.file_id,
                    status=insp.status,
                    is_encrypted=True,
                    remote_version=meta.remote_version,
                    remote_size=total_size,
                    key_id=insp.header.key_id_hex if insp.header is not None else None,
                    reason=insp.reason,
                    error_code=insp.status.upper(),
                ),
                None,
            )

        header: ContainerHeader = insp.header
        if total_size < header.data_offset + GCM_TAG_SIZE:
            return (
                HeaderReadResult(
                    file_id=meta.file_id,
                    status=STATUS_CORRUPT,
                    is_encrypted=True,
                    remote_version=meta.remote_version,
                    remote_size=total_size,
                    key_id=header.key_id_hex,
                    reason=f"Container truncated: size={total_size} < min={header.data_offset + GCM_TAG_SIZE}",
                    error_code="CORRUPT_TRUNCATED",
                ),
                None,
            )

        keyring, vault_err_code, vault_err_reason = self._load_scoped_keyring(scope)
        if keyring is None:
            return (
                HeaderReadResult(
                    file_id=meta.file_id,
                    status=STATUS_VAULT_ERROR,
                    is_encrypted=True,
                    remote_version=meta.remote_version,
                    remote_size=total_size,
                    key_id=header.key_id_hex,
                    reason=vault_err_reason or "Vault error",
                    error_code=vault_err_code or "VAULT_ERROR",
                ),
                None,
            )

        try:
            opened = open_header(prefix_bytes, keyring, total_file_size=total_size)
        except MissingKeyError as exc:
            return (
                HeaderReadResult(
                    file_id=meta.file_id,
                    status=STATUS_MISSING_KEY,
                    is_encrypted=True,
                    remote_version=meta.remote_version,
                    remote_size=total_size,
                    key_id=exc.key_id_hex,
                    reason=str(exc),
                    error_code="MISSING_KEY",
                ),
                None,
            )
        except UnsupportedVersionError as exc:
            return (
                HeaderReadResult(
                    file_id=meta.file_id,
                    status=STATUS_UNSUPPORTED_VERSION,
                    is_encrypted=True,
                    remote_version=meta.remote_version,
                    remote_size=total_size,
                    key_id=header.key_id_hex,
                    reason=str(exc),
                    error_code="UNSUPPORTED_VERSION",
                ),
                None,
            )
        except LegacyCiphertextError as exc:
            return (
                HeaderReadResult(
                    file_id=meta.file_id,
                    status=STATUS_LEGACY_X25519,
                    is_encrypted=True,
                    remote_version=meta.remote_version,
                    remote_size=total_size,
                    reason=str(exc),
                    error_code="LEGACY_X25519",
                ),
                None,
            )
        except (AuthenticationError, FormatError, IntegrityError, InvalidKeyError) as exc:
            return (
                HeaderReadResult(
                    file_id=meta.file_id,
                    status=STATUS_CORRUPT,
                    is_encrypted=True,
                    remote_version=meta.remote_version,
                    remote_size=total_size,
                    key_id=header.key_id_hex,
                    reason=str(exc),
                    error_code="CORRUPT_HEADER",
                ),
                None,
            )

        try:
            verify_app_properties(opened, meta.app_properties)
        except FormatError as exc:
            return (
                HeaderReadResult(
                    file_id=meta.file_id,
                    status=STATUS_PROPERTY_CONFLICT,
                    is_encrypted=True,
                    remote_version=meta.remote_version,
                    remote_size=total_size,
                    key_id=opened.header.key_id_hex,
                    reason=str(exc),
                    error_code="PROPERTY_CONFLICT",
                ),
                None,
            )

        inferred_cat = expected_category or expected_category_for_parent_relpath(meta.parent_relpath)
        if inferred_cat is not None and opened.metadata.cat != inferred_cat:
            return (
                HeaderReadResult(
                    file_id=meta.file_id,
                    status=STATUS_CATEGORY_CONFLICT,
                    is_encrypted=True,
                    remote_version=meta.remote_version,
                    remote_size=total_size,
                    key_id=opened.header.key_id_hex,
                    reason=f"Decrypted category {opened.metadata.cat!r} conflicts with managed dir {inferred_cat!r}",
                    error_code="CATEGORY_CONFLICT",
                ),
                None,
            )

        thumb_webp = opened.thumb_webp
        if thumb_webp is not None and not validate_webp_bytes(
            thumb_webp, verify_decode=verify_thumb_decode, semaphore=self._thumb_sem
        ):
            # Treat malformed embedded WebP as corrupt rather than returning bad bytes.
            return (
                HeaderReadResult(
                    file_id=meta.file_id,
                    status=STATUS_CORRUPT,
                    is_encrypted=True,
                    remote_version=meta.remote_version,
                    remote_size=total_size,
                    key_id=opened.header.key_id_hex,
                    reason="Decrypted embedded thumbnail is not a valid bounded WebP image",
                    error_code="CORRUPT_THUMBNAIL",
                ),
                None,
            )

        result = HeaderReadResult(
            file_id=meta.file_id,
            status=STATUS_OK,
            is_encrypted=True,
            remote_version=meta.remote_version,
            remote_size=total_size,
            key_id=opened.header.key_id_hex,
            metadata=opened.metadata,
            has_thumb=opened.header.has_thumb,
            thumb_webp=thumb_webp,
            data_offset=opened.header.data_offset,
            expected_file_length=opened.expected_file_length,
            chunk_count=opened.chunk_count,
            from_cache=False,
        )
        return result, opened

    def _fetch_and_open_header_sync(
        self,
        storage: Any,
        scope: VaultScope,
        meta: RemoteObjectMeta,
        *,
        expected_category: str | None = None,
        verify_thumb_decode: bool = False,
    ) -> tuple[HeaderReadResult, _OpenedRemoteSession | None]:
        # Pre-check candidate from metadata before spending a Drive Range request.
        pre = inspect_drive_candidate(
            name=meta.name,
            parent_relpath=meta.parent_relpath,
            app_properties=meta.app_properties,
            prefix_bytes=None,
        )
        if pre.status == "legacy_x25519":
            return (
                HeaderReadResult(
                    file_id=meta.file_id,
                    status=STATUS_LEGACY_X25519,
                    is_encrypted=True,
                    remote_version=meta.remote_version,
                    remote_size=meta.size,
                    reason=pre.reason,
                    error_code="LEGACY_X25519",
                ),
                None,
            )
        if pre.status == "property_conflict":
            return (
                HeaderReadResult(
                    file_id=meta.file_id,
                    status=STATUS_PROPERTY_CONFLICT,
                    is_encrypted=True,
                    remote_version=meta.remote_version,
                    remote_size=meta.size,
                    reason=pre.reason,
                    error_code="PROPERTY_CONFLICT",
                ),
                None,
            )
        if pre.is_encrypted_candidate and meta.size is not None and meta.size < HEADER_SIZE:
            return (
                HeaderReadResult(
                    file_id=meta.file_id,
                    status=STATUS_CORRUPT,
                    is_encrypted=True,
                    remote_version=meta.remote_version,
                    remote_size=meta.size,
                    reason=f"Encrypted candidate too small ({meta.size}B < {HEADER_SIZE}B)",
                    error_code="CORRUPT_TRUNCATED",
                ),
                None,
            )

        with self._header_sem:
            prefix, slice0 = self._fetch_range_bytes_sync(
                storage,
                meta.file_id,
                start=0,
                end=INITIAL_HEADER_READ_BYTES - 1,
                exact_end=False,
                expected_total=meta.size,
                expected_md5_hex=meta.md5_checksum,
            )
            total_size = slice0.total
            header_etag = slice0.etag
            header_generation = slice0.generation

            # Parse fixed 64B header before deciding whether continuation read to D-1 is needed.
            insp0 = inspect_drive_candidate(
                name=meta.name,
                parent_relpath=meta.parent_relpath,
                app_properties=meta.app_properties,
                prefix_bytes=prefix,
            )
            if insp0.status == "v1_candidate" and insp0.header is not None:
                data_offset = insp0.header.data_offset
                if total_size < data_offset + GCM_TAG_SIZE:
                    return (
                        HeaderReadResult(
                            file_id=meta.file_id,
                            status=STATUS_CORRUPT,
                            is_encrypted=True,
                            remote_version=meta.remote_version,
                            remote_size=total_size,
                            key_id=insp0.header.key_id_hex,
                            reason=f"Container truncated: size={total_size} < min={data_offset + GCM_TAG_SIZE}",
                            error_code="CORRUPT_TRUNCATED",
                        ),
                        None,
                    )
                if len(prefix) < data_offset:
                    early_err = self._precheck_unwrap_w(
                        scope=scope,
                        meta=meta,
                        header=insp0.header,
                        prefix_bytes=prefix,
                        total_size=total_size,
                    )
                    if early_err is not None:
                        return early_err, None
                    extra, slice1 = self._fetch_range_bytes_sync(
                        storage,
                        meta.file_id,
                        start=len(prefix),
                        end=data_offset - 1,
                        exact_end=True,
                        expected_total=total_size,
                        expected_etag=header_etag,
                        expected_generation=header_generation,
                        expected_md5_hex=meta.md5_checksum,
                    )
                    if header_etag is None and slice1.etag is not None:
                        header_etag = slice1.etag
                    if header_generation is None and slice1.generation is not None:
                        header_generation = slice1.generation
                    prefix = prefix + extra

        result, opened = self._authenticate_prefix(
            scope=scope,
            meta=meta,
            prefix_bytes=prefix,
            total_size=total_size,
            expected_category=expected_category,
            verify_thumb_decode=verify_thumb_decode,
        )
        if opened is None:
            return result, None

        session = _OpenedRemoteSession(
            opened=opened,
            meta=meta,
            total_size=total_size,
            prefix_bytes=prefix,
            header_etag=header_etag,
            header_generation=header_generation,
            expected_category=expected_category,
        )
        return result, session

    async def _fetch_and_open_header_async(
        self,
        storage: Any,
        async_client: httpx.AsyncClient,
        scope: VaultScope,
        meta: RemoteObjectMeta,
        *,
        expected_category: str | None = None,
        verify_thumb_decode: bool = False,
    ) -> tuple[HeaderReadResult, _OpenedRemoteSession | None]:
        pre = inspect_drive_candidate(
            name=meta.name,
            parent_relpath=meta.parent_relpath,
            app_properties=meta.app_properties,
            prefix_bytes=None,
        )
        if pre.status == "legacy_x25519":
            return (
                HeaderReadResult(
                    file_id=meta.file_id,
                    status=STATUS_LEGACY_X25519,
                    is_encrypted=True,
                    remote_version=meta.remote_version,
                    remote_size=meta.size,
                    reason=pre.reason,
                    error_code="LEGACY_X25519",
                ),
                None,
            )
        if pre.status == "property_conflict":
            return (
                HeaderReadResult(
                    file_id=meta.file_id,
                    status=STATUS_PROPERTY_CONFLICT,
                    is_encrypted=True,
                    remote_version=meta.remote_version,
                    remote_size=meta.size,
                    reason=pre.reason,
                    error_code="PROPERTY_CONFLICT",
                ),
                None,
            )
        if pre.is_encrypted_candidate and meta.size is not None and meta.size < HEADER_SIZE:
            return (
                HeaderReadResult(
                    file_id=meta.file_id,
                    status=STATUS_CORRUPT,
                    is_encrypted=True,
                    remote_version=meta.remote_version,
                    remote_size=meta.size,
                    reason=f"Encrypted candidate too small ({meta.size}B < {HEADER_SIZE}B)",
                    error_code="CORRUPT_TRUNCATED",
                ),
                None,
            )

        prefix, slice0 = await self._fetch_range_bytes_async(
            storage,
            async_client,
            meta.file_id,
            start=0,
            end=INITIAL_HEADER_READ_BYTES - 1,
            exact_end=False,
            expected_total=meta.size,
            expected_md5_hex=meta.md5_checksum,
        )
        total_size = slice0.total
        header_etag = slice0.etag
        header_generation = slice0.generation

        insp0 = inspect_drive_candidate(
            name=meta.name,
            parent_relpath=meta.parent_relpath,
            app_properties=meta.app_properties,
            prefix_bytes=prefix,
        )
        if insp0.status == "v1_candidate" and insp0.header is not None:
            data_offset = insp0.header.data_offset
            if total_size < data_offset + GCM_TAG_SIZE:
                return (
                    HeaderReadResult(
                        file_id=meta.file_id,
                        status=STATUS_CORRUPT,
                        is_encrypted=True,
                        remote_version=meta.remote_version,
                        remote_size=total_size,
                        key_id=insp0.header.key_id_hex,
                        reason=f"Container truncated: size={total_size} < min={data_offset + GCM_TAG_SIZE}",
                        error_code="CORRUPT_TRUNCATED",
                    ),
                    None,
                )
            if len(prefix) < data_offset:
                early_err = await asyncio.to_thread(
                    self._precheck_unwrap_w,
                    scope=scope,
                    meta=meta,
                    header=insp0.header,
                    prefix_bytes=prefix,
                    total_size=total_size,
                )
                if early_err is not None:
                    return early_err, None
                extra, slice1 = await self._fetch_range_bytes_async(
                    storage,
                    async_client,
                    meta.file_id,
                    start=len(prefix),
                    end=data_offset - 1,
                    exact_end=True,
                    expected_total=total_size,
                    expected_etag=header_etag,
                    expected_generation=header_generation,
                    expected_md5_hex=meta.md5_checksum,
                )
                if header_etag is None and slice1.etag is not None:
                    header_etag = slice1.etag
                if header_generation is None and slice1.generation is not None:
                    header_generation = slice1.generation
                prefix = prefix + extra

        result, opened = await asyncio.to_thread(
            self._authenticate_prefix,
            scope=scope,
            meta=meta,
            prefix_bytes=prefix,
            total_size=total_size,
            expected_category=expected_category,
            verify_thumb_decode=verify_thumb_decode,
        )
        if opened is None:
            return result, None

        session = _OpenedRemoteSession(
            opened=opened,
            meta=meta,
            total_size=total_size,
            prefix_bytes=prefix,
            header_etag=header_etag,
            header_generation=header_generation,
            expected_category=expected_category,
        )
        return result, session

    # ------------------------------------------------------------------
    # Public Read APIs: Header Inspection, Batch Indexing, Thumbnails
    # ------------------------------------------------------------------

    def inspect_header(
        self,
        storage: Any,
        scope: VaultScope,
        obj_or_id: RemoteObjectMeta | Mapping[str, Any] | str,
        *,
        parent_relpath: str | None = None,
        expected_category: str | None = None,
        use_cache: bool = True,
        load_thumb: bool = False,
        verify_thumb_decode: bool = False,
        raise_on_vault_error: bool = False,
    ) -> HeaderReadResult:
        """Read, authenticate, and cache a Drive ``.cgsenc`` object's header and metadata."""
        meta = self._coerce_remote_meta(storage, obj_or_id, parent_relpath=parent_relpath)
        remote_ver = meta.remote_version

        if use_cache and remote_ver != "unversioned":
            cached = self._cache.get(scope, meta.file_id, remote_ver, load_thumb=load_thumb)
            if cached is not None:
                inferred_cat = expected_category or expected_category_for_parent_relpath(meta.parent_relpath)
                if inferred_cat is not None and cached.metadata is not None and cached.metadata.cat != inferred_cat:
                    return HeaderReadResult(
                        file_id=meta.file_id,
                        status=STATUS_CATEGORY_CONFLICT,
                        is_encrypted=True,
                        remote_version=remote_ver,
                        remote_size=cached.remote_size,
                        key_id=cached.key_id,
                        reason=f"Cached category {cached.metadata.cat!r} conflicts with managed dir {inferred_cat!r}",
                        error_code="CATEGORY_CONFLICT",
                    )
                if meta.app_properties and cached.metadata is not None:
                    # Re-check appProperties against cached authenticated metadata.
                    if "cgs_enc" in meta.app_properties and meta.app_properties["cgs_enc"] != "1":
                        return HeaderReadResult(
                            file_id=meta.file_id,
                            status=STATUS_PROPERTY_CONFLICT,
                            is_encrypted=True,
                            remote_version=remote_ver,
                            remote_size=cached.remote_size,
                            key_id=cached.key_id,
                            reason=f"Conflicting cgs_enc appProperty: {meta.app_properties['cgs_enc']!r}",
                            error_code="PROPERTY_CONFLICT",
                        )
                    if "cgs_cat" in meta.app_properties and meta.app_properties["cgs_cat"] != cached.metadata.cat:
                        return HeaderReadResult(
                            file_id=meta.file_id,
                            status=STATUS_PROPERTY_CONFLICT,
                            is_encrypted=True,
                            remote_version=remote_ver,
                            remote_size=cached.remote_size,
                            key_id=cached.key_id,
                            reason="Conflicting cgs_cat appProperty",
                            error_code="PROPERTY_CONFLICT",
                        )
                    if "cgs_kid" in meta.app_properties and meta.app_properties["cgs_kid"] != cached.key_id:
                        return HeaderReadResult(
                            file_id=meta.file_id,
                            status=STATUS_PROPERTY_CONFLICT,
                            is_encrypted=True,
                            remote_version=remote_ver,
                            remote_size=cached.remote_size,
                            key_id=cached.key_id,
                            reason="Conflicting cgs_kid appProperty",
                            error_code="PROPERTY_CONFLICT",
                        )
                return cached

        result, _session = self._fetch_and_open_header_sync(
            storage,
            scope,
            meta,
            expected_category=expected_category,
            verify_thumb_decode=verify_thumb_decode,
        )
        if result.status == STATUS_VAULT_ERROR and raise_on_vault_error:
            raise EncryptedReaderVaultError(result.error_code or "VAULT_ERROR", result.reason or "Vault error")

        if use_cache and result.readable and remote_ver != "unversioned":
            self._cache.put(scope, result)
        return result

    def inspect_headers_batch(
        self,
        storage: Any,
        scope: VaultScope,
        objects: Iterable[RemoteObjectMeta | Mapping[str, Any] | str],
        *,
        expected_category: str | None = None,
        use_cache: bool = True,
        verify_thumb_decode: bool = False,
    ) -> list[HeaderReadResult]:
        """Inspect multiple candidate headers concurrently (default cap = 4 for cold-start indexing)."""
        items = list(objects)
        if not items:
            return []
        if len(items) == 1 or self._header_concurrency <= 1:
            return [
                self.inspect_header(
                    storage,
                    scope,
                    item,
                    expected_category=expected_category,
                    use_cache=use_cache,
                    verify_thumb_decode=verify_thumb_decode,
                )
                for item in items
            ]

        def _worker(item: RemoteObjectMeta | Mapping[str, Any] | str) -> HeaderReadResult:
            return self.inspect_header(
                storage,
                scope,
                item,
                expected_category=expected_category,
                use_cache=use_cache,
                verify_thumb_decode=verify_thumb_decode,
            )

        workers = min(self._header_concurrency, len(items))
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="cgsenc-hdr") as pool:
            return list(pool.map(_worker, items))

    def get_thumbnail(
        self,
        storage: Any,
        scope: VaultScope,
        obj_or_id: RemoteObjectMeta | Mapping[str, Any] | str,
        *,
        parent_relpath: str | None = None,
        expected_category: str | None = None,
        use_cache: bool = True,
        verify_thumb_decode: bool = False,
        allow_placeholder: bool = True,
    ) -> ThumbnailResult:
        """Return authenticated embedded WebP thumbnail or local placeholder.

        NEVER requests Drive's native ``thumbnailLink`` for encrypted objects.
        Raises ``EncryptedObjectUnavailableError`` if the object is missing key, corrupt, or isolated.
        """
        result = self.inspect_header(
            storage,
            scope,
            obj_or_id,
            parent_relpath=parent_relpath,
            expected_category=expected_category,
            use_cache=use_cache,
            load_thumb=True,
            verify_thumb_decode=verify_thumb_decode,
        )
        if not result.readable:
            raise EncryptedObjectUnavailableError(
                file_id=result.file_id,
                status=result.status,
                reason=result.reason or f"Object cannot be decrypted ({result.status})",
                key_id=result.key_id,
            )
        if result.has_thumb and result.thumb_webp is not None:
            return ThumbnailResult(
                file_id=result.file_id,
                data=result.thumb_webp,
                media_type="image/webp",
                is_placeholder=False,
                from_cache=result.from_cache,
                remote_version=result.remote_version,
                key_id=result.key_id,
            )
        if not allow_placeholder:
            raise EncryptedObjectUnavailableError(
                file_id=result.file_id,
                status="no_thumbnail",
                reason="Encrypted container does not include an embedded thumbnail",
                key_id=result.key_id,
            )
        return ThumbnailResult(
            file_id=result.file_id,
            data=ENCRYPTED_PLACEHOLDER_SVG,
            media_type=ENCRYPTED_PLACEHOLDER_MIME,
            is_placeholder=True,
            from_cache=result.from_cache,
            remote_version=result.remote_version,
            key_id=result.key_id,
        )

    # ------------------------------------------------------------------
    # Public Read APIs: Streaming Decryption & HTTP Range (200/206/416)
    # ------------------------------------------------------------------

    def _plan_range(
        self,
        opened: OpenedContainer,
        range_header: str | None,
    ) -> tuple[CipherRangePlan | None, int, int]:
        """Compute optional CipherRangePlan and ciphertext byte bounds ``[c_start, c_end]``."""
        byte_range = parse_http_range(range_header, opened.metadata.plain_size)
        if byte_range is None:
            c_start = opened.header.data_offset
            c_end = opened.expected_file_length - 1
            return None, c_start, c_end
        plan = compute_cipher_range(opened, byte_range)
        return plan, plan.cipher_start, plan.cipher_end

    @staticmethod
    def _meta_content_unchanged(original: RemoteObjectMeta, latest: RemoteObjectMeta) -> bool:
        if latest.trashed:
            return False
        if latest.remote_version == original.remote_version:
            return True
        # Handle legacy/persisted snapshot without headRevisionId upgraded against live Drive metadata:
        if (
            not original.head_revision_id
            and latest.head_revision_id
            and original.md5_checksum
            and latest.md5_checksum
            and original.md5_checksum.lower() == latest.md5_checksum.lower()
            and original.size is not None
            and latest.size == original.size
        ):
            return True
        return False

    def _assert_same_remote_version_sync(
        self,
        storage: Any,
        original: RemoteObjectMeta,
    ) -> None:
        if original.remote_version == "unversioned":
            return
        latest = self.fetch_remote_meta(storage, original.file_id, parent_relpath=original.parent_relpath)
        if not self._meta_content_unchanged(original, latest):
            raise RemoteVersionChangedError(
                f"Remote version drifted during read: {original.remote_version} -> {latest.remote_version}"
            )

    async def _assert_same_remote_version_async(
        self,
        storage: Any,
        async_client: httpx.AsyncClient,
        original: RemoteObjectMeta,
    ) -> None:
        if original.remote_version == "unversioned":
            return
        latest = await self.fetch_remote_meta_async(
            storage,
            async_client,
            original.file_id,
            parent_relpath=original.parent_relpath,
        )
        if not self._meta_content_unchanged(original, latest):
            raise RemoteVersionChangedError(
                f"Remote version drifted during read: {original.remote_version} -> {latest.remote_version}"
            )

    def open_decrypted_stream(
        self,
        storage: Any,
        scope: VaultScope,
        obj_or_id: RemoteObjectMeta | Mapping[str, Any] | str,
        *,
        range_header: str | None = None,
        parent_relpath: str | None = None,
        expected_category: str | None = None,
        use_cache: bool = True,
        verify_version: bool = True,
    ) -> PreparedDecryptedStream:
        """Open a streaming decrypted reader (HTTP 200 or 206; raises ``RangeNotSatisfiableError`` for 416)."""
        meta = self._coerce_remote_meta(storage, obj_or_id, parent_relpath=parent_relpath)
        result, session = self._fetch_and_open_header_sync(
            storage,
            scope,
            meta,
            expected_category=expected_category,
            verify_thumb_decode=False,
        )
        if result.status == STATUS_VAULT_ERROR:
            raise EncryptedReaderVaultError(result.error_code or "VAULT_ERROR", result.reason or "Vault error")
        if session is None or not result.readable:
            raise EncryptedObjectUnavailableError(
                file_id=meta.file_id,
                status=result.status,
                reason=result.reason or f"Object cannot be decrypted ({result.status})",
                key_id=result.key_id,
            )

        opened = session.opened
        plan, c_start, c_end = self._plan_range(opened, range_header)
        should_cache_on_success = use_cache and meta.remote_version != "unversioned"

        # Fast path: entire required ciphertext slice is already in the atomic initial prefix read.
        if c_end < len(session.prefix_bytes):
            slice_bytes = session.prefix_bytes[c_start : c_end + 1]

            def _iter_inline() -> Iterator[bytes]:
                for off in range(0, len(slice_bytes), CIPHER_CHUNK_SIZE):
                    yield slice_bytes[off : off + CIPHER_CHUNK_SIZE]

            def _on_inline_complete() -> None:
                if should_cache_on_success:
                    self._cache.put(scope, result)

            return PreparedDecryptedStream(
                file_id=meta.file_id,
                opened=opened,
                remote_version=meta.remote_version,
                plan=plan,
                cipher_chunks_iter=_iter_inline,
                closer=lambda: None,
                post_verify=_on_inline_complete if should_cache_on_success else None,
            )

        resp, slice_meta = self._open_range_stream_sync(
            storage,
            meta.file_id,
            start=c_start,
            end=c_end,
            expected_total=session.total_size,
            expected_etag=session.header_etag,
            expected_generation=session.header_generation,
            expected_md5_hex=meta.md5_checksum,
        )

        # If upstream provided neither strong ETag nor x-goog-generation continuity across
        # header and body requests, re-check Drive metadata version after the slice completes.
        has_strong_continuity = (
            (session.header_etag is not None and slice_meta.etag is not None)
            or (session.header_generation is not None and slice_meta.generation is not None)
        )
        need_version_recheck = verify_version and not has_strong_continuity and meta.remote_version != "unversioned"

        def _on_stream_complete() -> None:
            if need_version_recheck:
                self._assert_same_remote_version_sync(storage, meta)
            if should_cache_on_success:
                self._cache.put(scope, result)

        return PreparedDecryptedStream(
            file_id=meta.file_id,
            opened=opened,
            remote_version=meta.remote_version,
            plan=plan,
            cipher_chunks_iter=lambda: resp.iter_bytes(CIPHER_CHUNK_SIZE),
            closer=resp.close,
            post_verify=_on_stream_complete if (need_version_recheck or should_cache_on_success) else None,
        )

    async def open_decrypted_stream_async(
        self,
        storage: Any,
        async_client: httpx.AsyncClient,
        scope: VaultScope,
        obj_or_id: RemoteObjectMeta | Mapping[str, Any] | str,
        *,
        range_header: str | None = None,
        parent_relpath: str | None = None,
        expected_category: str | None = None,
        use_cache: bool = True,
        verify_version: bool = True,
    ) -> PreparedAsyncDecryptedStream:
        """Open an async streaming decrypted reader for FastAPI routes (200 / 206 / 416)."""
        if isinstance(obj_or_id, str):
            meta = await self.fetch_remote_meta_async(storage, async_client, obj_or_id, parent_relpath=parent_relpath)
        else:
            meta = self._coerce_remote_meta(storage, obj_or_id, parent_relpath=parent_relpath)

        result, session = await self._fetch_and_open_header_async(
            storage,
            async_client,
            scope,
            meta,
            expected_category=expected_category,
            verify_thumb_decode=False,
        )
        if result.status == STATUS_VAULT_ERROR:
            raise EncryptedReaderVaultError(result.error_code or "VAULT_ERROR", result.reason or "Vault error")
        if session is None or not result.readable:
            raise EncryptedObjectUnavailableError(
                file_id=meta.file_id,
                status=result.status,
                reason=result.reason or f"Object cannot be decrypted ({result.status})",
                key_id=result.key_id,
            )

        opened = session.opened
        plan, c_start, c_end = self._plan_range(opened, range_header)
        should_cache_on_success = use_cache and meta.remote_version != "unversioned"

        if c_end < len(session.prefix_bytes):
            slice_bytes = session.prefix_bytes[c_start : c_end + 1]

            async def _aiter_inline() -> AsyncIterator[bytes]:
                for off in range(0, len(slice_bytes), CIPHER_CHUNK_SIZE):
                    yield slice_bytes[off : off + CIPHER_CHUNK_SIZE]

            async def _noop_close() -> None:
                return None

            async def _on_inline_complete_async() -> None:
                if should_cache_on_success:
                    await asyncio.to_thread(self._cache.put, scope, result)

            return PreparedAsyncDecryptedStream(
                file_id=meta.file_id,
                opened=opened,
                remote_version=meta.remote_version,
                plan=plan,
                cipher_chunks_aiter=_aiter_inline,
                acloser=_noop_close,
                post_verify=_on_inline_complete_async if should_cache_on_success else None,
            )

        resp, slice_meta = await self._open_range_stream_async(
            storage,
            async_client,
            meta.file_id,
            start=c_start,
            end=c_end,
            expected_total=session.total_size,
            expected_etag=session.header_etag,
            expected_generation=session.header_generation,
            expected_md5_hex=meta.md5_checksum,
        )

        has_strong_continuity = (
            (session.header_etag is not None and slice_meta.etag is not None)
            or (session.header_generation is not None and slice_meta.generation is not None)
        )
        need_version_recheck = verify_version and not has_strong_continuity and meta.remote_version != "unversioned"

        async def _on_stream_complete_async() -> None:
            if need_version_recheck:
                await self._assert_same_remote_version_async(storage, async_client, meta)
            if should_cache_on_success:
                await asyncio.to_thread(self._cache.put, scope, result)

        return PreparedAsyncDecryptedStream(
            file_id=meta.file_id,
            opened=opened,
            remote_version=meta.remote_version,
            plan=plan,
            cipher_chunks_aiter=lambda: resp.aiter_bytes(CIPHER_CHUNK_SIZE),
            acloser=resp.aclose,
            post_verify=_on_stream_complete_async if (need_version_recheck or should_cache_on_success) else None,
        )

    def read_decrypted_bytes(
        self,
        storage: Any,
        scope: VaultScope,
        obj_or_id: RemoteObjectMeta | Mapping[str, Any] | str,
        *,
        max_bytes: int | None = None,
        parent_relpath: str | None = None,
        expected_category: str | None = None,
        use_cache: bool = True,
        verify_version: bool = True,
    ) -> tuple[OpenedContainer, bytes]:
        """Fully decrypt and verify a bounded object in memory (e.g. workflows, PNG metadata)."""
        with self.open_decrypted_stream(
            storage,
            scope,
            obj_or_id,
            range_header=None,
            parent_relpath=parent_relpath,
            expected_category=expected_category,
            use_cache=use_cache,
            verify_version=verify_version,
        ) as stream:
            data = stream.read_all(max_bytes=max_bytes)
            return stream.opened, data


# Module-level convenience helper for callers using default settings.
def is_encrypted_drive_candidate(
    *,
    name: str | None = None,
    parent_relpath: str | None = None,
    app_properties: Mapping[str, Any] | None = None,
    prefix_bytes: bytes | None = None,
) -> bool:
    """Return True if a Drive item must be routed through ``DriveEncryptedReader`` instead of plaintext."""
    insp = inspect_drive_candidate(
        name=name,
        parent_relpath=parent_relpath,
        app_properties=app_properties,
        prefix_bytes=prefix_bytes,
    )
    return insp.is_encrypted_candidate


__all__ = [
    "CACHE_SCHEMA_VERSION",
    "DEFAULT_CACHE_MAX_BYTES",
    "DEFAULT_CACHE_MAX_ENTRIES",
    "DEFAULT_HEADER_READ_CONCURRENCY",
    "DEFAULT_THUMB_DECODE_CONCURRENCY",
    "ENCRYPTED_PLACEHOLDER_MIME",
    "ENCRYPTED_PLACEHOLDER_SVG",
    "INLINE_PREVIEW_MIMES",
    "ISOLATED_STATUSES",
    "STATUS_CATEGORY_CONFLICT",
    "STATUS_CORRUPT",
    "STATUS_LEGACY_X25519",
    "STATUS_MISSING_KEY",
    "STATUS_OK",
    "STATUS_PLAINTEXT",
    "STATUS_PROPERTY_CONFLICT",
    "STATUS_UNSUPPORTED_VERSION",
    "STATUS_VAULT_ERROR",
    "DriveEncryptedReader",
    "EncryptedObjectUnavailableError",
    "EncryptedReaderCache",
    "EncryptedReaderError",
    "EncryptedReaderSecurityError",
    "EncryptedReaderVaultError",
    "HeaderReadResult",
    "PreparedAsyncDecryptedStream",
    "PreparedDecryptedStream",
    "RangeNotSatisfiableError",
    "RemoteObjectMeta",
    "RemoteVersionChangedError",
    "ThumbnailResult",
    "UpstreamRangeError",
    "build_plaintext_etag",
    "detect_actual_media_mime",
    "expected_category_for_parent_relpath",
    "generate_bounded_webp_thumbnail",
    "is_encrypted_drive_candidate",
    "is_inline_preview_mime",
    "validate_webp_bytes",
]
