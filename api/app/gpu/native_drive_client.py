"""Pure-stdlib Google Drive API v3 client for Native ComfyUI Colab VMs.

Designed to run standalone on the Colab VM before the Python venv is built
(zero third-party imports at module level, optional ``httpx`` acceleration
for large downloads when available and not overridden by stdlib mocks).

Implements:
- Thread-safe OAuth2 refresh_token auto-renewal (120s pre-expiry + 401 retry)
- Strict Google domain whitelist (www.googleapis.com, oauth2.googleapis.com, *.googleusercontent.com)
- Exponential backoff with jitter for 429/5xx/transient transport errors
- Directory tree cache with per-segment locking to prevent duplicate folders
- Official Google Drive Resumable Upload protocol (256 KiB chunk alignment,
  308/Range status probe & resume, 404/410 session-expiry recovery via pregen_id)
- Four strictly isolated write semantics:
    1. upload_new_immutable()  - output/ (POST only, never overwrite or trash)
    2. upsert_by_file_id()     - user/, warmup/, plugins/*.json (PATCH or .conflict-<ts>)
    3. upload_archive()        - plugins/objects/*.tar.gz, env-cache/* (MD5 dedup + resumable)
    4. trash_by_file_id()      - controlled soft-trash strictly within native_drive_subdir
- Credential redaction across all exceptions, reprs, and diagnostics
"""

from __future__ import annotations

import hashlib
import http.client
import json
import mimetypes
import os
import posixpath
import random
import re
import ssl
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DRIVE_API_BASE = "https://www.googleapis.com/drive/v3"
DRIVE_UPLOAD_BASE = "https://www.googleapis.com/upload/drive/v3"
OAUTH_TOKEN_URL = "https://oauth2.googleapis.com/token"

FOLDER_MIME = "application/vnd.google-apps.folder"
DEFAULT_SUBDIR = "native-comfy"
RESERVED_DRIVE_SUBDIRS = frozenset({"models", "datasets", "training-runs"})

RESUMABLE_CHUNK_GRANULARITY = 256 * 1024  # 256 KiB required by Google Drive API
DEFAULT_UPLOAD_CHUNK_BYTES = 8 * 1024 * 1024  # 8 MiB for regular files
DEFAULT_ARCHIVE_CHUNK_BYTES = 64 * 1024 * 1024  # 64 MiB for large archives
DEFAULT_DOWNLOAD_CHUNK_BYTES = 8 * 1024 * 1024  # 8 MiB streaming download
DEFAULT_REFRESH_MARGIN_SEC = 120.0
DEFAULT_REQUEST_TIMEOUT_SEC = 60.0
DEFAULT_MAX_RETRIES = 4
DEFAULT_HTTPX_DOWNLOAD_MIN_BYTES = 16 * 1024 * 1024

MAX_APP_PROPERTY_BYTES = 124
_DEFAULT_FILE_FIELDS = "id,name,parents,size,md5Checksum,modifiedTime,version,headRevisionId,mimeType,trashed,appProperties"
_RETRYABLE_HTTP_STATUSES = frozenset({429, 500, 502, 503, 504})

_SUBDIR_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")
_DRIVE_FILE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,200}$")
_DNS_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")
_RANGE_HEADER_RE = re.compile(r"bytes\s*=\s*0-(\d+)", re.IGNORECASE)
_CONTENT_RANGE_RE = re.compile(r"bytes\s+(\d+)-(\d+)/(\d+|\*)", re.IGNORECASE)
_CONTENT_RANGE_UNSAT_RE = re.compile(r"bytes\s+\*/(\d+)", re.IGNORECASE)

_REDACT_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(Bearer\s+)[A-Za-z0-9._~+/=-]+", re.IGNORECASE), r"\1[REDACTED]"),
    (
        re.compile(r"((?:refresh_token|access_token|client_secret)\s*=\s*)[^&\s\"']+", re.IGNORECASE),
        r"\1[REDACTED]",
    ),
    (
        re.compile(r"(\"(?:refresh_token|access_token|client_secret)\"\s*:\s*\")[^\"]*\"", re.IGNORECASE),
        r'\1[REDACTED]"',
    ),
    (re.compile(r"(upload_id=)[^&\s\"']+", re.IGNORECASE), r"\1[REDACTED]"),
    (re.compile(r"\bya29\.[A-Za-z0-9._-]+\b"), "[REDACTED_TOKEN]"),
    (re.compile(r"\b1//[A-Za-z0-9._-]+\b"), "[REDACTED_REFRESH_TOKEN]"),
)

_STDLIB_URLOPEN = urllib.request.urlopen


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class DriveClientError(RuntimeError):
    """Base exception for NativeDriveClient failures (always credential-redacted)."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        self.status_code = status_code
        super().__init__(message)


class DriveAuthError(DriveClientError):
    """OAuth token refresh or Bearer authentication failed."""


class DriveSecurityError(DriveClientError):
    """Blocked non-Google URL, redirect, or unsafe path."""


class DriveBoundaryError(DriveSecurityError):
    """Blocked write/trash attempt outside the configured native Drive subdir."""


class DriveValidationError(DriveClientError, ValueError):
    """Invalid argument, relpath, or appProperties payload."""


class DriveNotFoundError(DriveClientError):
    """Requested Drive file or folder does not exist."""


class DriveConflictError(DriveClientError):
    """Drive resource conflict (e.g., mismatched pregen_file_id)."""


class DriveChecksumError(DriveClientError):
    """Uploaded or downloaded content failed MD5/size integrity verification."""


class DriveUploadError(DriveClientError):
    """Resumable upload failed to make progress or complete."""


class _SessionExpiredError(DriveClientError):
    """Internal marker for 404/410 expired resumable upload session."""


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ResumableProbeResult:
    """Result of probing a resumable upload session with ``Content-Range: bytes */<total>``."""

    status: str  # "incomplete" | "completed" | "expired"
    confirmed_offset: int = 0
    file_meta: dict[str, Any] | None = None


@dataclass(frozen=True)
class _RawHTTPResponse:
    status_code: int
    headers: dict[str, str]
    body: bytes
    url: str


# ---------------------------------------------------------------------------
# Validation, Path & Redaction Helpers
# ---------------------------------------------------------------------------


def redact_sensitive_text(text: str, extra_secrets: Iterable[str | None] = ()) -> str:
    """Remove OAuth credentials, Bearer tokens, and upload session IDs from any string."""
    if not text:
        return ""
    result = str(text)
    for secret in extra_secrets:
        if isinstance(secret, str) and len(secret) >= 4:
            result = result.replace(secret, "[REDACTED]")
    for pattern, repl in _REDACT_PATTERNS:
        result = pattern.sub(repl, result)
    return result


def validate_subdir_name(subdir: str | None) -> str:
    """Validate ``native_drive_subdir`` (fail-closed)."""
    if subdir is None:
        return DEFAULT_SUBDIR
    if not isinstance(subdir, str):
        raise DriveValidationError("native_drive_subdir must be a string")
    cleaned = subdir.strip()
    if not cleaned:
        return DEFAULT_SUBDIR
    if not _SUBDIR_RE.fullmatch(cleaned) or ".." in cleaned:
        raise DriveValidationError(f"Invalid native_drive_subdir: {cleaned!r}")
    if cleaned.lower() in RESERVED_DRIVE_SUBDIRS:
        raise DriveValidationError(f"Reserved native_drive_subdir: {cleaned!r}")
    return cleaned


def validate_file_id(file_id: str, *, label: str = "file_id") -> str:
    if not isinstance(file_id, str) or not _DRIVE_FILE_ID_RE.fullmatch(file_id):
        raise DriveValidationError(f"Invalid Drive {label}")
    return file_id


def normalize_relpath(relpath: str, *, allow_empty: bool = False) -> str:
    """Validate and normalize a POSIX relative path under ``<native_drive_subdir>``."""
    if not isinstance(relpath, str):
        raise DriveValidationError("relpath must be a string")
    raw = relpath.replace("\\", "/").strip()
    if not raw:
        if allow_empty:
            return ""
        raise DriveValidationError("relpath cannot be empty")
    if raw.startswith("/") or "\x00" in raw:
        raise DriveSecurityError("Absolute paths and NUL bytes are not allowed")
    parts = [p for p in raw.split("/") if p != ""]
    if not parts:
        if allow_empty:
            return ""
        raise DriveValidationError("relpath cannot be empty")
    for part in parts:
        if part in {".", ".."}:
            raise DriveSecurityError(f"Path traversal segment not allowed in relpath: {relpath!r}")
        if any(ord(ch) < 32 for ch in part):
            raise DriveValidationError("Control characters are not allowed in relpath")
    return "/".join(parts)


def is_allowed_google_url(url: str) -> bool:
    """Return True iff ``url`` is HTTPS targeting Google's Drive/OAuth/content hosts."""
    if not isinstance(url, str) or not url:
        return False
    try:
        parsed = urllib.parse.urlsplit(url)
    except ValueError:
        return False
    if parsed.scheme.lower() != "https":
        return False
    if parsed.username is not None or parsed.password is not None:
        return False
    if parsed.port not in (None, 443):
        return False
    host = (parsed.hostname or "").lower()
    if not host or host.endswith("."):
        return False
    if host in {"www.googleapis.com", "oauth2.googleapis.com"}:
        return True
    suffix = ".googleusercontent.com"
    if host.endswith(suffix):
        prefix = host[: -len(suffix)]
        if not prefix:
            return False
        labels = prefix.split(".")
        return all(_DNS_LABEL_RE.fullmatch(lbl) is not None for lbl in labels)
    return False


def validate_google_url(url: str) -> str:
    """Validate ``url`` against the Google domain whitelist or raise ``DriveSecurityError``."""
    if not is_allowed_google_url(url):
        safe_url = redact_sensitive_text(str(url))
        raise DriveSecurityError(f"Blocked non-Google URL: {safe_url}")
    return url


def validate_app_properties(app_props: dict[str, str] | None) -> dict[str, str] | None:
    """Validate Google Drive ``appProperties`` (<= 124 UTF-8 bytes per key+value pair)."""
    if app_props is None:
        return None
    if not isinstance(app_props, dict):
        raise DriveValidationError("app_props must be a dict")
    cleaned: dict[str, str] = {}
    for k, v in app_props.items():
        if not isinstance(k, str) or not k:
            raise DriveValidationError("app_props keys must be non-empty strings")
        if v is None:
            continue
        if not isinstance(v, str):
            raise DriveValidationError(f"app_props value for {k!r} must be a string")
        total_bytes = len(k.encode("utf-8")) + len(v.encode("utf-8"))
        if total_bytes > MAX_APP_PROPERTY_BYTES:
            raise DriveValidationError(
                f"appProperties entry {k!r} is {total_bytes} UTF-8 bytes (max {MAX_APP_PROPERTY_BYTES})"
            )
        cleaned[k] = v
    return cleaned


def build_output_app_properties(
    lease_id: str,
    relpath: str,
    *,
    prompt_id: str | None = None,
    uploaded_at: float | int | None = None,
) -> dict[str, str]:
    """Build compact Drive ``appProperties`` complying with Google Drive's 124-byte limit."""
    norm_rel = normalize_relpath(relpath)
    short_lease = str(lease_id or "").strip()
    if len(short_lease.encode("utf-8")) > 36:
        short_lease = hashlib.sha256(short_lease.encode("utf-8")).hexdigest()[:24]
    rel_hash = hashlib.sha256(norm_rel.encode("utf-8")).hexdigest()[:24]
    props: dict[str, str] = {
        "st_l": short_lease,
        "st_rh": rel_hash,
        "st_u": str(int(time.time() if uploaded_at is None else uploaded_at)),
    }
    if prompt_id:
        pid = str(prompt_id).strip()
        if len(pid.encode("utf-8")) <= 64:
            props["st_p"] = pid
    validated = validate_app_properties(props)
    assert validated is not None
    return validated


def conflict_relpath(relpath: str, timestamp: str | None = None) -> str:
    """Derive a ``.conflict-<ts>`` sibling path while preserving file extension."""
    norm = normalize_relpath(relpath)
    ts = timestamp or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    ts = re.sub(r"[^A-Za-z0-9_-]", "", ts) or str(int(time.time()))
    parent, name = posixpath.split(norm)
    stem, ext = posixpath.splitext(name)
    if not stem or stem == name:
        conflict_name = f"{name}.conflict-{ts}"
    else:
        conflict_name = f"{stem}.conflict-{ts}{ext}"
    return f"{parent}/{conflict_name}" if parent else conflict_name


def align_chunk_size(chunk_size: int) -> int:
    """Round chunk_size to a valid >= 256 KiB multiple of 256 KiB."""
    size = int(chunk_size)
    if size <= RESUMABLE_CHUNK_GRANULARITY:
        return RESUMABLE_CHUNK_GRANULARITY
    remainder = size % RESUMABLE_CHUNK_GRANULARITY
    if remainder == 0:
        return size
    return size - remainder


def compute_file_md5_and_size(path: Path | str, *, buf_size: int = 1024 * 1024) -> tuple[str, int]:
    """Stream-compute hex MD5 and byte size of a local file."""
    p = Path(path)
    digest = hashlib.md5()
    total = 0
    with p.open("rb") as fh:
        while True:
            chunk = fh.read(buf_size)
            if not chunk:
                break
            digest.update(chunk)
            total += len(chunk)
    return digest.hexdigest().lower(), total


def _guess_mime_type(path: str | Path, explicit: str | None = None) -> str:
    if explicit:
        return explicit
    guessed, _ = mimetypes.guess_type(str(path))
    return guessed or "application/octet-stream"


def _escape_drive_query_literal(value: str) -> str:
    return value.replace("\\", "\\\\").replace("'", "\\'")


def _parse_expires_at(value: Any) -> float:
    if value is None:
        return 0.0
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            return 0.0
        try:
            return float(raw)
        except ValueError:
            pass
        try:
            if raw.endswith("Z"):
                raw = raw[:-1] + "+00:00"
            return datetime.fromisoformat(raw).timestamp()
        except ValueError:
            return 0.0
    return 0.0


def _parse_retry_after(headers: dict[str, str]) -> float | None:
    raw = headers.get("retry-after")
    if not raw:
        return None
    try:
        val = float(raw.strip())
        return max(0.0, min(val, 60.0))
    except ValueError:
        return None


def _canonical_remote_version(meta: dict[str, Any]) -> str:
    """Compute canonical version token matching ``drive_encrypted_reader.RemoteObjectMeta.remote_version``."""
    rev = str(meta.get("headRevisionId") or "").strip()
    ver = str(meta.get("version")).strip() if meta.get("version") not in (None, "") else ""
    md5 = str(meta.get("md5Checksum") or "").strip().lower()
    raw_sz = meta.get("size")
    size_s = ""
    if raw_sz not in (None, ""):
        try:
            size_s = str(int(raw_sz))
        except (TypeError, ValueError):
            size_s = str(raw_sz).strip()
    mtime = str(meta.get("modifiedTime") or "").strip()
    if rev:
        return f"rev={rev}|md5={md5}|sz={size_s}"
    if ver or md5:
        return f"v={ver}|md5={md5}|sz={size_s}"
    if mtime or size_s:
        return f"mt={mtime}|sz={size_s}"
    return "unversioned"


def _remote_version_matches(remote_meta: dict[str, Any], expected_version: str | None) -> bool:
    if not expected_version or expected_version == "unversioned":
        return True
    exp = str(expected_version).strip()
    if not exp:
        return True
    if exp.startswith(("rev=", "v=", "mt=")):
        cur = _canonical_remote_version(remote_meta)
        if cur == exp:
            return True
        # Legacy v= baseline compared against live headRevisionId metadata: match on md5+size if both present.
        if exp.startswith("v=") and cur.startswith("rev="):
            parts = dict(p.split("=", 1) for p in exp.split("|") if "=" in p)
            exp_md5 = (parts.get("md5") or "").lower()
            exp_sz = parts.get("sz") or ""
            actual_md5 = str(remote_meta.get("md5Checksum") or "").strip().lower()
            actual_size = remote_meta.get("size")
            if exp_md5 and exp_md5 == actual_md5 and exp_sz and actual_size is not None:
                return exp_sz == str(actual_size).strip()
        return False
    actual_rev = str(remote_meta.get("headRevisionId") or "").strip()
    if actual_rev and exp == actual_rev:
        return True
    actual_ver = remote_meta.get("version")
    if actual_ver in (None, ""):
        return True
    return str(actual_ver).strip() == exp


def supersedes_version_matches(meta: dict[str, Any], proof: dict[str, Any]) -> bool:
    """Compare a stored plaintext version proof with live Drive metadata.

    Prefer a canonical revision when available. A legacy v= token can cross the
    upgrade only with matching checksum and size. Without a revision, continue
    to require the stored Drive version, including for older raw-only proofs.
    """
    token = str(proof.get("remote_version") or "").strip()
    if proof.get("remote_version") is not None and not token:
        return False
    if token and token != "unversioned":
        if token.startswith(("v=", "rev=", "mt=")):
            if not _remote_version_matches(meta, token):
                return False
            if meta.get("headRevisionId") and token.startswith(("v=", "rev=")):
                return True
        elif str(meta.get("version") or "").strip() != token:
            return False
    expected = proof.get("version")
    if expected is None:
        return True
    expected = str(expected).strip()
    return bool(expected) and meta.get("version") is not None and str(meta["version"]).strip() == expected


def _parse_range_end(headers: dict[str, str]) -> int | None:
    raw = headers.get("range")
    if not raw:
        return None
    match = _RANGE_HEADER_RE.search(raw)
    if not match:
        return None
    return int(match.group(1))


def write_drive_auth_file(
    path: Path | str,
    payload: dict[str, Any],
) -> Path:
    """Atomically write ``drive-auth.json`` with strict ``0600`` file permissions."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(prefix=".drive-auth-", suffix=".tmp", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        os.chmod(tmp_path, 0o600)
        with os.fdopen(fd, "wb") as fh:
            fh.write(raw)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp_path, 0o600)
        os.replace(tmp_path, target)
        os.chmod(target, 0o600)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return target


# ---------------------------------------------------------------------------
# Safe urllib Redirect Handler (for real network calls)
# ---------------------------------------------------------------------------


class _GoogleOnlyRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse HTTP redirects to non-Google hosts and never auto-follow HTTP 308."""

    def http_error_308(self, req: urllib.request.Request, fp: Any, code: int, msg: str, headers: Any) -> Any:
        raise urllib.error.HTTPError(req.full_url, code, msg, headers, fp)

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        validate_google_url(newurl)
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is None:
            return None
        old_host = (urllib.parse.urlsplit(req.full_url).hostname or "").lower()
        new_host = (urllib.parse.urlsplit(newurl).hostname or "").lower()
        if old_host != new_host:
            # Strip Bearer token when redirecting across Google subdomains (e.g. signed googleusercontent URL).
            for hdr_name in list(new_req.headers.keys()):
                if hdr_name.lower() == "authorization":
                    new_req.remove_header(hdr_name)
            for hdr_name in list(new_req.unredirected_hdrs.keys()):
                if hdr_name.lower() == "authorization":
                    del new_req.unredirected_hdrs[hdr_name]
        return new_req


# ---------------------------------------------------------------------------
# Main Client
# ---------------------------------------------------------------------------


class NativeDriveClient:
    """Thread-safe pure-stdlib Google Drive API v3 client for Native ComfyUI VMs."""

    def __init__(
        self,
        *,
        client_id: str,
        client_secret: str,
        refresh_token: str,
        owner_folder_id: str,
        native_drive_subdir: str = DEFAULT_SUBDIR,
        access_token: str = "",
        expires_at: float | str | None = None,
        lease_id: str = "",
        auth_path: Path | str | None = None,
        persist_token: bool = True,
        timeout: float = DEFAULT_REQUEST_TIMEOUT_SEC,
        max_retries: int = DEFAULT_MAX_RETRIES,
        refresh_margin_sec: float = DEFAULT_REFRESH_MARGIN_SEC,
        sleeper: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.time,
        rng: Callable[[], float] = random.random,
        urlopen: Callable[..., Any] | None = None,
        use_httpx: bool = True,
        httpx_client: Any | None = None,
        httpx_download_min_bytes: int = DEFAULT_HTTPX_DOWNLOAD_MIN_BYTES,
    ) -> None:
        self._client_id = str(client_id or "").strip()
        self._client_secret = str(client_secret or "").strip()
        self._refresh_token = str(refresh_token or "").strip()
        if not (self._client_id and self._client_secret and self._refresh_token):
            raise DriveAuthError("Incomplete OAuth credentials in drive-auth configuration")

        self.owner_folder_id = validate_file_id(owner_folder_id, label="owner_folder_id")
        self.native_drive_subdir = validate_subdir_name(native_drive_subdir)
        self.lease_id = str(lease_id or "").strip()

        self._access_token = str(access_token or "").strip()
        self._expires_at = _parse_expires_at(expires_at)
        self._auth_path = Path(auth_path) if auth_path is not None else None
        self._persist_token = bool(persist_token)

        self.timeout = max(1.0, float(timeout))
        self.max_retries = max(1, int(max_retries))
        self.refresh_margin_sec = max(0.0, float(refresh_margin_sec))
        self._sleeper = sleeper
        self._clock = clock
        self._rng = rng
        self._custom_urlopen = urlopen
        self._use_httpx = bool(use_httpx)
        self._httpx_client = httpx_client
        self._httpx_download_min_bytes = max(0, int(httpx_download_min_bytes))

        self._token_lock = threading.RLock()
        self._cache_lock = threading.RLock()
        self._folder_cache: dict[tuple[str, str], str] = {}
        self._folder_locks_guard = threading.Lock()
        self._folder_locks: dict[tuple[str, str], threading.Lock] = {}
        self._subdir_folder_id: str | None = None

        ssl_ctx = ssl.create_default_context()
        self._safe_opener = urllib.request.build_opener(
            urllib.request.HTTPSHandler(context=ssl_ctx),
            _GoogleOnlyRedirectHandler(),
        )

    @classmethod
    def from_auth_file(
        cls,
        auth_path: Path | str,
        *,
        persist_token: bool = True,
        **kwargs: Any,
    ) -> NativeDriveClient:
        """Instantiate client from ``drive-auth.json``."""
        path = Path(auth_path)
        if not path.is_file():
            raise DriveAuthError(f"Drive auth file not found: {path}")
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise DriveAuthError(f"Failed to read Drive auth file: {exc}") from None
        if not isinstance(raw, dict):
            raise DriveAuthError("Drive auth file must contain a JSON object")
        return cls(
            client_id=str(raw.get("client_id") or ""),
            client_secret=str(raw.get("client_secret") or ""),
            refresh_token=str(raw.get("refresh_token") or ""),
            owner_folder_id=str(raw.get("owner_folder_id") or ""),
            native_drive_subdir=str(raw.get("native_drive_subdir") or DEFAULT_SUBDIR),
            access_token=str(raw.get("access_token") or ""),
            expires_at=raw.get("expires_at"),
            lease_id=str(raw.get("lease_id") or ""),
            auth_path=path,
            persist_token=persist_token,
            **kwargs,
        )

    @staticmethod
    def is_auth_file_valid(auth_path: Path | str) -> bool:
        """Quickly verify that ``drive-auth.json`` exists and contains required keys."""
        path = Path(auth_path)
        if not path.is_file():
            return False
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        if not isinstance(data, dict):
            return False
        required = ("client_id", "client_secret", "refresh_token", "owner_folder_id")
        if not all(isinstance(data.get(k), str) and data[k].strip() for k in required):
            return False
        try:
            validate_file_id(data["owner_folder_id"], label="owner_folder_id")
            validate_subdir_name(data.get("native_drive_subdir"))
        except DriveClientError:
            return False
        return True

    def __repr__(self) -> str:
        return (
            f"NativeDriveClient(owner_folder_id={self.owner_folder_id!r}, "
            f"native_drive_subdir={self.native_drive_subdir!r}, lease_id={self.lease_id!r})"
        )

    def _known_secrets(self) -> tuple[str, ...]:
        secrets = [self._client_secret, self._refresh_token]
        if self._access_token:
            secrets.append(self._access_token)
        return tuple(s for s in secrets if s)

    def _redact(self, text: str) -> str:
        return redact_sensitive_text(text, self._known_secrets())

    # ------------------------------------------------------------------
    # OAuth Token Management
    # ------------------------------------------------------------------

    def get_access_token(self, *, force_refresh: bool = False, failed_token: str | None = None) -> str:
        """Return a valid Bearer token, refreshing proactively before expiry or on 401."""
        now = self._clock()
        with self._token_lock:
            if (
                not force_refresh
                and self._access_token
                and self._expires_at > now + self.refresh_margin_sec
            ):
                return self._access_token
            # Stampede protection: another thread already refreshed past failed_token
            if (
                force_refresh
                and failed_token is not None
                and self._access_token
                and self._access_token != failed_token
                and self._expires_at > now + 10.0
            ):
                return self._access_token
            return self._refresh_access_token_locked()

    def _refresh_access_token_locked(self) -> str:
        form_body = urllib.parse.urlencode(
            {
                "grant_type": "refresh_token",
                "client_id": self._client_id,
                "client_secret": self._client_secret,
                "refresh_token": self._refresh_token,
            }
        ).encode("utf-8")

        resp = self._transport_with_retry(
            "POST",
            OAUTH_TOKEN_URL,
            headers={
                "Content-Type": "application/x-www-form-urlencoded",
                "Accept": "application/json",
            },
            body=form_body,
            retryable=True,
        )
        if resp.status_code != 200:
            detail = self._redact(resp.body.decode("utf-8", errors="replace")[:240])
            raise DriveAuthError(
                f"OAuth token refresh failed (HTTP {resp.status_code}): {detail}",
                status_code=resp.status_code,
            )
        try:
            payload = json.loads(resp.body.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            raise DriveAuthError("OAuth token refresh returned invalid JSON") from None
        if not isinstance(payload, dict):
            raise DriveAuthError("OAuth token refresh returned unexpected payload")

        new_token = str(payload.get("access_token") or "").strip()
        if not new_token:
            raise DriveAuthError("OAuth token refresh response missing access_token")
        try:
            expires_in = max(60.0, float(payload.get("expires_in", 3600)))
        except (TypeError, ValueError):
            expires_in = 3600.0

        self._access_token = new_token
        self._expires_at = self._clock() + expires_in
        self._persist_auth_state_best_effort()
        return self._access_token

    def _persist_auth_state_best_effort(self) -> None:
        if not self._persist_token or self._auth_path is None:
            return
        try:
            existing: dict[str, Any] = {}
            if self._auth_path.is_file():
                loaded = json.loads(self._auth_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    existing = loaded
            existing.update(
                {
                    "client_id": self._client_id,
                    "client_secret": self._client_secret,
                    "refresh_token": self._refresh_token,
                    "access_token": self._access_token,
                    "expires_at": self._expires_at,
                    "owner_folder_id": self.owner_folder_id,
                    "native_drive_subdir": self.native_drive_subdir,
                }
            )
            if self.lease_id:
                existing["lease_id"] = self.lease_id
            write_drive_auth_file(self._auth_path, existing)
        except OSError:
            # Token is still valid in memory; do not break active transfers if disk write fails.
            pass

    # ------------------------------------------------------------------
    # Low-level HTTP Transport (Google Whitelist + Retry + 401 Recovery)
    # ------------------------------------------------------------------

    def _backoff_seconds(self, attempt: int, headers: dict[str, str] | None = None) -> float:
        retry_after = _parse_retry_after(headers or {})
        if retry_after is not None:
            return retry_after
        base = min(0.5 * (2**attempt), 16.0)
        jitter = base * 0.25 * self._rng()
        return base + jitter

    def _open_urllib(self, req: urllib.request.Request) -> Any:
        validate_google_url(req.full_url)
        if self._custom_urlopen is not None:
            resp = self._custom_urlopen(req, timeout=self.timeout)
        elif urllib.request.urlopen is not _STDLIB_URLOPEN:
            # Respect test monkeypatches (e.g. MockDriveV3.install_urllib)
            resp = urllib.request.urlopen(req, timeout=self.timeout)
        else:
            resp = self._safe_opener.open(req, timeout=self.timeout)
        final_url = resp.geturl() if hasattr(resp, "geturl") else req.full_url
        if final_url:
            validate_google_url(final_url)
        return resp

    def _execute_once(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        body: bytes | None = None,
    ) -> _RawHTTPResponse:
        validate_google_url(url)
        req_headers = dict(headers or {})
        req = urllib.request.Request(url, data=body, headers=req_headers, method=method.upper())
        try:
            with self._open_urllib(req) as resp:
                status = int(getattr(resp, "status", None) or resp.getcode())
                resp_headers = {k.lower(): v for k, v in resp.headers.items()}
                content = resp.read()
                final_url = resp.geturl() if hasattr(resp, "geturl") else url
                return _RawHTTPResponse(status, resp_headers, content, final_url)
        except urllib.error.HTTPError as exc:
            resp_headers = {k.lower(): v for k, v in (exc.headers.items() if exc.headers else ())}
            try:
                content = exc.read()
            except Exception:
                content = b""
            finally:
                try:
                    exc.close()
                except Exception:
                    pass
            return _RawHTTPResponse(int(exc.code), resp_headers, content, url)

    def _transport_with_retry(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        body: bytes | None = None,
        retryable: bool = True,
    ) -> _RawHTTPResponse:
        attempts = self.max_retries if retryable else 1
        last_exc: Exception | None = None
        for attempt in range(attempts):
            try:
                resp = self._execute_once(method, url, headers=headers, body=body)
            except DriveSecurityError:
                raise
            except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as exc:
                last_exc = exc
                if not retryable or attempt + 1 >= attempts:
                    raise DriveClientError(
                        self._redact(f"Drive network request failed ({method} {url}): {exc}")
                    ) from None
                self._sleeper(self._backoff_seconds(attempt))
                continue

            if resp.status_code in _RETRYABLE_HTTP_STATUSES and retryable and attempt + 1 < attempts:
                self._sleeper(self._backoff_seconds(attempt, resp.headers))
                continue
            return resp

        raise DriveClientError(
            self._redact(f"Drive network request exhausted retries ({method} {url}): {last_exc}")
        )

    def _authed_request(
        self,
        method: str,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        body: bytes | None = None,
        json_body: dict[str, Any] | None = None,
        retryable: bool = True,
    ) -> _RawHTTPResponse:
        full_url = url
        if params:
            query = urllib.parse.urlencode(
                {k: v for k, v in params.items() if v is not None},
                doseq=True,
            )
            sep = "&" if "?" in full_url else "?"
            full_url = f"{full_url}{sep}{query}"
        validate_google_url(full_url)

        req_headers = {"Accept": "application/json"}
        if headers:
            req_headers.update(headers)
        payload = body
        if json_body is not None:
            payload = json.dumps(json_body, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
            req_headers.setdefault("Content-Type", "application/json; charset=utf-8")

        token = self.get_access_token()
        req_headers["Authorization"] = f"Bearer {token}"
        resp = self._transport_with_retry(method, full_url, headers=req_headers, body=payload, retryable=retryable)

        if resp.status_code == 401:
            token = self.get_access_token(force_refresh=True, failed_token=token)
            req_headers["Authorization"] = f"Bearer {token}"
            resp = self._transport_with_retry(
                method, full_url, headers=req_headers, body=payload, retryable=retryable
            )
            if resp.status_code == 401:
                raise DriveAuthError("Drive API rejected refreshed Bearer token (HTTP 401)", status_code=401)
        return resp

    def _parse_json(self, resp: _RawHTTPResponse, *, context: str) -> dict[str, Any]:
        try:
            data = json.loads(resp.body.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            raise DriveClientError(f"Drive {context} returned invalid JSON", status_code=resp.status_code) from None
        if not isinstance(data, dict):
            raise DriveClientError(f"Drive {context} returned non-object JSON", status_code=resp.status_code)
        return data

    def _raise_http_error(self, resp: _RawHTTPResponse, *, context: str) -> None:
        snippet = self._redact(resp.body.decode("utf-8", errors="replace")[:240])
        msg = f"Drive {context} failed (HTTP {resp.status_code}): {snippet}"
        if resp.status_code == 401:
            raise DriveAuthError(msg, status_code=401)
        if resp.status_code == 404:
            raise DriveNotFoundError(msg, status_code=404)
        if resp.status_code == 409:
            raise DriveConflictError(msg, status_code=409)
        raise DriveClientError(msg, status_code=resp.status_code)

    # ------------------------------------------------------------------
    # Drive Metadata, IDs & Folder Tree Operations
    # ------------------------------------------------------------------

    def generate_ids(self, count: int = 20) -> list[str]:
        """Pre-allocate Drive file IDs via ``files.generateIds`` for crash-idempotent uploads."""
        n = max(1, min(int(count), 1000))
        resp = self._authed_request(
            "GET",
            f"{DRIVE_API_BASE}/files/generateIds",
            params={"count": str(n), "space": "drive"},
            retryable=True,
        )
        if resp.status_code != 200:
            self._raise_http_error(resp, context="generateIds")
        data = self._parse_json(resp, context="generateIds")
        ids = data.get("ids")
        if not isinstance(ids, list) or not all(isinstance(x, str) and x for x in ids):
            raise DriveClientError("Drive generateIds returned malformed ids list")
        return list(ids)

    def get_file_metadata(
        self,
        file_id: str,
        *,
        fields: str = _DEFAULT_FILE_FIELDS,
    ) -> dict[str, Any] | None:
        """Fetch Drive file metadata; returns ``None`` if the file does not exist (404)."""
        fid = validate_file_id(file_id)
        resp = self._authed_request(
            "GET",
            f"{DRIVE_API_BASE}/files/{urllib.parse.quote(fid, safe='')}",
            params={"fields": fields},
            retryable=True,
        )
        if resp.status_code == 404:
            return None
        if resp.status_code != 200:
            self._raise_http_error(resp, context="get_file_metadata")
        return self._parse_json(resp, context="get_file_metadata")

    def list_children(
        self,
        parent_id: str,
        *,
        name: str | None = None,
        exclude_folders: bool = False,
        folders_only: bool = False,
        include_trashed: bool = False,
        page_size: int = 100,
        order_by: str | None = None,
        fields: str = _DEFAULT_FILE_FIELDS,
    ) -> list[dict[str, Any]]:
        """List all children of ``parent_id`` across all pages."""
        pid = validate_file_id(parent_id, label="parent_id")
        clauses = [f"'{_escape_drive_query_literal(pid)}' in parents"]
        if not include_trashed:
            clauses.append("trashed = false")
        if name is not None:
            clauses.append(f"name = '{_escape_drive_query_literal(name)}'")
        if folders_only:
            clauses.append(f"mimeType = '{FOLDER_MIME}'")
        elif exclude_folders:
            clauses.append(f"mimeType != '{FOLDER_MIME}'")
        query = " and ".join(clauses)

        items: list[dict[str, Any]] = []
        page_token: str | None = None
        while True:
            params: dict[str, Any] = {
                "q": query,
                "pageSize": str(max(1, min(int(page_size), 1000))),
                "fields": f"nextPageToken,files({fields})",
            }
            if order_by:
                params["orderBy"] = order_by
            if page_token:
                params["pageToken"] = page_token
            resp = self._authed_request("GET", f"{DRIVE_API_BASE}/files", params=params, retryable=True)
            if resp.status_code != 200:
                self._raise_http_error(resp, context="files.list")
            data = self._parse_json(resp, context="files.list")
            files = data.get("files") or []
            if isinstance(files, list):
                items.extend(f for f in files if isinstance(f, dict))
            page_token = data.get("nextPageToken")
            if not page_token:
                break
        return items

    def _segment_lock(self, parent_id: str, name: str) -> threading.Lock:
        key = (parent_id, name)
        with self._folder_locks_guard:
            lock = self._folder_locks.get(key)
            if lock is None:
                lock = threading.Lock()
                self._folder_locks[key] = lock
            return lock

    def invalidate_folder_cache(self) -> None:
        with self._cache_lock:
            self._folder_cache.clear()
            self._subdir_folder_id = None

    def _lookup_child_folder(self, parent_id: str, name: str) -> str | None:
        key = (parent_id, name)
        with self._cache_lock:
            cached = self._folder_cache.get(key)
        if cached:
            return cached
        matches = self.list_children(parent_id, name=name, folders_only=True, page_size=10)
        if not matches:
            return None
        matches.sort(key=lambda m: (str(m.get("createdTime") or ""), str(m.get("id") or "")))
        fid = str(matches[0]["id"])
        with self._cache_lock:
            self._folder_cache[key] = fid
        return fid

    def _ensure_child_folder(self, parent_id: str, name: str) -> str:
        key = (parent_id, name)
        with self._cache_lock:
            cached = self._folder_cache.get(key)
        if cached:
            return cached

        seg_lock = self._segment_lock(parent_id, name)
        with seg_lock:
            with self._cache_lock:
                cached = self._folder_cache.get(key)
            if cached:
                return cached

            existing = self.list_children(parent_id, name=name, folders_only=True, page_size=10)
            if existing:
                existing.sort(key=lambda m: (str(m.get("createdTime") or ""), str(m.get("id") or "")))
                fid = str(existing[0]["id"])
                with self._cache_lock:
                    self._folder_cache[key] = fid
                return fid

            resp = self._authed_request(
                "POST",
                f"{DRIVE_API_BASE}/files",
                params={"fields": "id,name,parents,mimeType,trashed"},
                json_body={
                    "name": name,
                    "mimeType": FOLDER_MIME,
                    "parents": [parent_id],
                },
                retryable=False,
            )
            if resp.status_code not in {200, 201}:
                self._raise_http_error(resp, context=f"create folder {name!r}")
            created = self._parse_json(resp, context="create folder")
            fid = validate_file_id(str(created.get("id") or ""), label="created folder id")
            with self._cache_lock:
                self._folder_cache[key] = fid
            return fid

    def ensure_subdir_folder(self) -> str:
        """Ensure ``AI-Studio/<owner>/<native_drive_subdir>`` exists and return its folder ID."""
        with self._cache_lock:
            if self._subdir_folder_id:
                return self._subdir_folder_id
        fid = self._ensure_child_folder(self.owner_folder_id, self.native_drive_subdir)
        with self._cache_lock:
            self._subdir_folder_id = fid
        return fid

    def resolve_subdir_folder(self) -> str | None:
        """Resolve ``AI-Studio/<owner>/<native_drive_subdir>`` without creating it."""
        with self._cache_lock:
            if self._subdir_folder_id:
                return self._subdir_folder_id
        fid = self._lookup_child_folder(self.owner_folder_id, self.native_drive_subdir)
        if fid:
            with self._cache_lock:
                self._subdir_folder_id = fid
        return fid

    def ensure_folder(self, rel_dir: str = "") -> str:
        """Ensure ``<native_drive_subdir>/<rel_dir>`` exists, serializing concurrent folder creation."""
        norm = normalize_relpath(rel_dir, allow_empty=True)
        cur = self.ensure_subdir_folder()
        if not norm:
            return cur
        for part in norm.split("/"):
            cur = self._ensure_child_folder(cur, part)
        return cur

    def resolve_folder(self, rel_dir: str = "") -> str | None:
        """Resolve ``<native_drive_subdir>/<rel_dir>`` without creating missing folders."""
        norm = normalize_relpath(rel_dir, allow_empty=True)
        cur = self.resolve_subdir_folder()
        if not cur or not norm:
            return cur
        for part in norm.split("/"):
            cur = self._lookup_child_folder(cur, part)
            if not cur:
                return None
        return cur

    def find_files(self, relpath: str) -> list[dict[str, Any]]:
        """Find all non-trashed files matching ``<native_drive_subdir>/<relpath>``."""
        norm = normalize_relpath(relpath)
        parent_rel, filename = posixpath.split(norm)
        parent_id = self.resolve_folder(parent_rel)
        if not parent_id:
            return []
        return self.list_children(parent_id, name=filename, exclude_folders=True)

    def find_file(self, relpath: str) -> dict[str, Any] | None:
        """Find the most recently modified non-trashed file at ``<native_drive_subdir>/<relpath>``."""
        matches = self.find_files(relpath)
        if not matches:
            return None
        matches.sort(key=lambda m: (str(m.get("modifiedTime") or ""), str(m.get("id") or "")), reverse=True)
        return matches[0]

    def list_folder(
        self,
        rel_dir: str = "",
        *,
        recursive: bool = False,
        include_folders: bool = False,
        order_by: str | None = None,
    ) -> list[dict[str, Any]]:
        """List files under ``<native_drive_subdir>/<rel_dir>``, annotating each with ``relpath``."""
        norm_dir = normalize_relpath(rel_dir, allow_empty=True)
        root_id = self.resolve_folder(norm_dir)
        if not root_id:
            return []

        results: list[dict[str, Any]] = []
        queue: list[tuple[str, str]] = [(root_id, norm_dir)]
        visited: set[str] = {root_id}
        while queue:
            folder_id, prefix = queue.pop(0)
            children = self.list_children(folder_id, order_by=order_by)
            for item in children:
                name = str(item.get("name") or "")
                if not name or "/" in name or name in {".", ".."}:
                    continue
                item_rel = f"{prefix}/{name}" if prefix else name
                is_folder = item.get("mimeType") == FOLDER_MIME
                if is_folder:
                    if include_folders:
                        entry = dict(item)
                        entry["relpath"] = item_rel
                        results.append(entry)
                    if recursive:
                        child_id = str(item.get("id") or "")
                        if child_id and child_id not in visited:
                            visited.add(child_id)
                            queue.append((child_id, item_rel))
                else:
                    entry = dict(item)
                    entry["relpath"] = item_rel
                    results.append(entry)
        return results

    def verify_under_subdir(
        self,
        file_id: str,
        *,
        max_depth: int = 16,
        allow_trashed: bool = False,
    ) -> tuple[bool, list[str]]:
        """Walk parent pointers to prove ``file_id`` resides strictly inside ``<native_drive_subdir>``."""
        try:
            fid = validate_file_id(file_id)
        except DriveValidationError:
            return False, []
        subdir_id = self.resolve_subdir_folder()
        if not subdir_id or fid == subdir_id:
            return False, []

        visited: set[str] = set()
        segments: list[str] = []
        current_id = fid
        for depth in range(max_depth + 1):
            if current_id in visited:
                return False, []
            visited.add(current_id)
            meta = self.get_file_metadata(current_id, fields="id,name,parents,trashed,mimeType")
            if not meta:
                return False, []
            if not allow_trashed and meta.get("trashed") is True:
                return False, []
            if depth > 0 and meta.get("mimeType") != FOLDER_MIME:
                return False, []
            name = str(meta.get("name") or "")
            if name:
                segments.append(name)
            parents = meta.get("parents")
            if not isinstance(parents, list) or len(parents) != 1 or not isinstance(parents[0], str) or not parents[0]:
                return False, []
            parent_id = parents[0]
            if parent_id == subdir_id:
                segments.reverse()
                return True, segments
            current_id = parent_id
        return False, []

    def verify_file_scope(
        self,
        file_id: str,
        *,
        expected_parent_relpath: str | None = None,
        allow_subfolders: bool = False,
        allow_trashed: bool = False,
    ) -> tuple[bool, list[str]]:
        """Verify ``file_id`` resides under ``<native_drive_subdir>`` and optionally under ``expected_parent_relpath``."""
        in_subdir, segments = self.verify_under_subdir(file_id, allow_trashed=allow_trashed)
        if not in_subdir:
            return False, []
        if expected_parent_relpath is not None:
            norm_parent = normalize_relpath(expected_parent_relpath, allow_empty=True)
            expected_segs = norm_parent.split("/") if norm_parent else []
            actual_parent_segs = segments[:-1]
            if allow_subfolders:
                if len(actual_parent_segs) < len(expected_segs) or actual_parent_segs[: len(expected_segs)] != expected_segs:
                    return False, segments
            else:
                if actual_parent_segs != expected_segs:
                    return False, segments
        return True, segments

    # ------------------------------------------------------------------
    # Resumable Upload Engine (256 KiB alignment + 308/Range resume)
    # ------------------------------------------------------------------

    def probe_resumable_session(
        self,
        session_uri: str,
        total_size: int,
        *,
        mime_type: str = "application/octet-stream",
    ) -> ResumableProbeResult:
        """Send ``PUT Content-Range: bytes */<total>`` to query resumable upload progress."""
        validate_google_url(session_uri)
        resp = self._authed_request(
            "PUT",
            session_uri,
            headers={
                "Content-Type": mime_type,
                "Content-Length": "0",
                "Content-Range": f"bytes */{total_size}",
            },
            body=b"",
            retryable=True,
        )
        if resp.status_code in {200, 201}:
            return ResumableProbeResult(
                status="completed",
                confirmed_offset=total_size,
                file_meta=self._parse_json(resp, context="resumable probe"),
            )
        if resp.status_code == 308:
            range_end = _parse_range_end(resp.headers)
            offset = 0 if range_end is None else range_end + 1
            if offset < 0 or offset > total_size:
                raise DriveUploadError(f"Drive resumable probe returned invalid offset {offset}/{total_size}")
            return ResumableProbeResult(status="incomplete", confirmed_offset=offset)
        if resp.status_code in {404, 410}:
            return ResumableProbeResult(status="expired")
        self._raise_http_error(resp, context="resumable probe")
        raise AssertionError("unreachable")

    def _initiate_resumable_session(
        self,
        *,
        method: str,
        url: str,
        metadata: dict[str, Any],
        mime_type: str,
        total_size: int,
    ) -> str:
        resp = self._authed_request(
            method,
            url,
            params={"uploadType": "resumable", "fields": _DEFAULT_FILE_FIELDS},
            headers={
                "X-Upload-Content-Type": mime_type,
                "X-Upload-Content-Length": str(total_size),
            },
            json_body=metadata,
            retryable=True,
        )
        if resp.status_code not in {200, 201}:
            self._raise_http_error(resp, context=f"initiate resumable {method}")
        location = resp.headers.get("location")
        if not location:
            raise DriveUploadError("Drive resumable session response missing Location header")
        validate_google_url(location)
        return location

    def _upload_chunks_to_session(
        self,
        session_uri: str,
        local_path: Path,
        *,
        total_size: int,
        mime_type: str,
        start_offset: int,
        chunk_size: int,
        on_chunk_confirmed: Callable[[int], None] | None = None,
    ) -> dict[str, Any]:
        validate_google_url(session_uri)
        aligned_chunk = align_chunk_size(chunk_size)

        # 0-byte file finalization
        if total_size == 0:
            resp = self._authed_request(
                "PUT",
                session_uri,
                headers={
                    "Content-Type": mime_type,
                    "Content-Length": "0",
                    "Content-Range": "bytes */0",
                },
                body=b"",
                retryable=True,
            )
            if resp.status_code in {200, 201}:
                return self._parse_json(resp, context="0-byte resumable upload")
            if resp.status_code in {404, 410}:
                raise _SessionExpiredError("Resumable session expired", status_code=resp.status_code)
            self._raise_http_error(resp, context="0-byte resumable upload")

        offset = max(0, int(start_offset))
        stalled_attempts = 0

        with local_path.open("rb") as fh:
            while offset < total_size:
                fh.seek(offset)
                read_len = min(aligned_chunk, total_size - offset)
                chunk = fh.read(read_len)
                if not chunk:
                    raise DriveUploadError(
                        f"Unexpected EOF reading {local_path.name} at offset {offset}/{total_size}"
                    )
                end = offset + len(chunk) - 1
                try:
                    resp = self._authed_request(
                        "PUT",
                        session_uri,
                        headers={
                            "Content-Type": mime_type,
                            "Content-Length": str(len(chunk)),
                            "Content-Range": f"bytes {offset}-{end}/{total_size}",
                        },
                        body=chunk,
                        retryable=False,
                    )
                except DriveSecurityError:
                    raise
                except DriveAuthError:
                    raise
                except DriveClientError:
                    # Transport failure: probe server for actual received offset before retrying.
                    stalled_attempts += 1
                    if stalled_attempts > self.max_retries:
                        raise
                    self._sleeper(self._backoff_seconds(stalled_attempts - 1))
                    probe = self.probe_resumable_session(session_uri, total_size, mime_type=mime_type)
                    if probe.status == "completed" and probe.file_meta is not None:
                        return probe.file_meta
                    if probe.status == "expired":
                        raise _SessionExpiredError("Resumable session expired after transport error")
                    if probe.confirmed_offset > offset:
                        stalled_attempts = 0
                    offset = probe.confirmed_offset
                    if on_chunk_confirmed is not None:
                        on_chunk_confirmed(offset)
                    continue

                if resp.status_code in {200, 201}:
                    if on_chunk_confirmed is not None:
                        on_chunk_confirmed(total_size)
                    return self._parse_json(resp, context="resumable chunk finalize")

                if resp.status_code == 308:
                    range_end = _parse_range_end(resp.headers)
                    if range_end is None:
                        probe = self.probe_resumable_session(session_uri, total_size, mime_type=mime_type)
                        if probe.status == "completed" and probe.file_meta is not None:
                            return probe.file_meta
                        if probe.status == "expired":
                            raise _SessionExpiredError("Resumable session expired during 308 probe")
                        next_offset = probe.confirmed_offset
                    else:
                        next_offset = range_end + 1

                    if next_offset < 0 or next_offset > total_size:
                        raise DriveUploadError(
                            f"Drive returned out-of-bounds 308 Range offset {next_offset}/{total_size}"
                        )
                    if next_offset <= offset:
                        stalled_attempts += 1
                        if stalled_attempts > self.max_retries:
                            raise DriveUploadError("Drive resumable upload failed to advance offset")
                        self._sleeper(self._backoff_seconds(stalled_attempts - 1))
                    else:
                        stalled_attempts = 0
                    offset = next_offset
                    if on_chunk_confirmed is not None:
                        on_chunk_confirmed(offset)
                    continue

                if resp.status_code in {404, 410}:
                    raise _SessionExpiredError("Resumable upload session expired", status_code=resp.status_code)

                if resp.status_code in _RETRYABLE_HTTP_STATUSES:
                    stalled_attempts += 1
                    if stalled_attempts > self.max_retries:
                        self._raise_http_error(resp, context="resumable chunk upload")
                    self._sleeper(self._backoff_seconds(stalled_attempts - 1, resp.headers))
                    probe = self.probe_resumable_session(session_uri, total_size, mime_type=mime_type)
                    if probe.status == "completed" and probe.file_meta is not None:
                        return probe.file_meta
                    if probe.status == "expired":
                        raise _SessionExpiredError("Resumable session expired after retryable error")
                    if probe.confirmed_offset > offset:
                        stalled_attempts = 0
                    offset = probe.confirmed_offset
                    if on_chunk_confirmed is not None:
                        on_chunk_confirmed(offset)
                    continue

                self._raise_http_error(resp, context="resumable chunk upload")

        raise DriveUploadError("Resumable upload loop exited without final server response")

    def _verify_uploaded_meta(
        self,
        meta: dict[str, Any],
        *,
        expected_md5: str,
        expected_size: int,
        relpath: str,
    ) -> dict[str, Any]:
        if not isinstance(meta, dict) or not meta.get("id"):
            raise DriveChecksumError(f"Drive upload for {relpath!r} returned incomplete metadata")
        remote_size_raw = meta.get("size")
        if remote_size_raw is not None:
            try:
                remote_size = int(remote_size_raw)
            except (TypeError, ValueError):
                raise DriveChecksumError(f"Drive returned invalid size for {relpath!r}") from None
            if remote_size != expected_size:
                raise DriveChecksumError(
                    f"Drive size mismatch for {relpath!r}: expected {expected_size}, got {remote_size}"
                )
        remote_md5 = meta.get("md5Checksum")
        if remote_md5 is None:
            refreshed = self.get_file_metadata(str(meta["id"]))
            if refreshed:
                meta = refreshed
                remote_md5 = meta.get("md5Checksum")
        if not isinstance(remote_md5, str) or remote_md5.lower() != expected_md5.lower():
            raise DriveChecksumError(
                f"Drive MD5 checksum mismatch for {relpath!r}: expected {expected_md5}, got {remote_md5!r}"
            )
        return meta

    def _check_pregen_already_landed(
        self,
        pregen_id: str,
        *,
        expected_md5: str,
        expected_size: int,
        relpath: str,
    ) -> dict[str, Any] | None:
        existing = self.get_file_metadata(pregen_id)
        if existing is None:
            return None
        if existing.get("trashed") is True:
            raise DriveConflictError(f"Pre-generated file ID {pregen_id} already exists in trash")
        return self._verify_uploaded_meta(
            existing,
            expected_md5=expected_md5,
            expected_size=expected_size,
            relpath=relpath,
        )

    # ------------------------------------------------------------------
    # Four Strictly Isolated Write Semantics
    # ------------------------------------------------------------------

    def upload_new_immutable(
        self,
        relpath: str,
        local_path: Path | str,
        *,
        pregen_id: str | None = None,
        app_props: dict[str, str] | None = None,
        session_uri: str | None = None,
        offset: int = 0,
        chunk_size: int = DEFAULT_UPLOAD_CHUNK_BYTES,
        mime_type: str | None = None,
        on_session_created: Callable[[str], None] | None = None,
        on_chunk_confirmed: Callable[[int], None] | None = None,
    ) -> dict[str, Any]:
        """POST a brand-new immutable file (e.g. ``output/``).

        Never overwrites or trashes same-named siblings. Uses ``pregen_id`` and
        ``308``/``Range`` probes so crashes or expired sessions never create duplicates.
        """
        norm = normalize_relpath(relpath)
        validated_props = validate_app_properties(app_props)
        src = Path(local_path)
        if not src.is_file():
            raise FileNotFoundError(f"Local file does not exist: {src}")

        local_md5, local_size = compute_file_md5_and_size(src)
        mime = _guess_mime_type(norm, mime_type)

        if pregen_id is not None:
            resolved_id = validate_file_id(pregen_id, label="pregen_id")
        else:
            resolved_id = self.generate_ids(1)[0]

        # 1. Crash-idempotency check: did a previous attempt already commit this pregen_id?
        landed = self._check_pregen_already_landed(
            resolved_id,
            expected_md5=local_md5,
            expected_size=local_size,
            relpath=norm,
        )
        if landed is not None:
            return landed

        # 2. Resume existing resumable session if caller persisted one
        active_session: str | None = None
        active_offset = max(0, int(offset))
        if session_uri:
            probe = self.probe_resumable_session(session_uri, local_size, mime_type=mime)
            if probe.status == "completed" and probe.file_meta is not None:
                return self._verify_uploaded_meta(
                    probe.file_meta,
                    expected_md5=local_md5,
                    expected_size=local_size,
                    relpath=norm,
                )
            if probe.status == "incomplete":
                active_session = session_uri
                active_offset = probe.confirmed_offset
                if on_chunk_confirmed is not None:
                    on_chunk_confirmed(active_offset)
            elif probe.status == "expired":
                # Re-check pregen_id before starting a fresh session with the SAME pregen_id
                landed = self._check_pregen_already_landed(
                    resolved_id,
                    expected_md5=local_md5,
                    expected_size=local_size,
                    relpath=norm,
                )
                if landed is not None:
                    return landed

        parent_rel, filename = posixpath.split(norm)
        parent_id = self.ensure_folder(parent_rel)
        metadata: dict[str, Any] = {
            "id": resolved_id,
            "name": filename,
            "parents": [parent_id],
            "mimeType": mime,
        }
        if validated_props:
            metadata["appProperties"] = validated_props

        for session_attempt in range(2):
            if active_session is None:
                try:
                    active_session = self._initiate_resumable_session(
                        method="POST",
                        url=f"{DRIVE_UPLOAD_BASE}/files",
                        metadata=metadata,
                        mime_type=mime,
                        total_size=local_size,
                    )
                except DriveConflictError:
                    # 409 means pregen_id landed concurrently or from a timed-out request.
                    landed = self._check_pregen_already_landed(
                        resolved_id,
                        expected_md5=local_md5,
                        expected_size=local_size,
                        relpath=norm,
                    )
                    if landed is not None:
                        return landed
                    raise
                active_offset = 0
                if on_session_created is not None:
                    on_session_created(active_session)

            try:
                result = self._upload_chunks_to_session(
                    active_session,
                    src,
                    total_size=local_size,
                    mime_type=mime,
                    start_offset=active_offset,
                    chunk_size=chunk_size,
                    on_chunk_confirmed=on_chunk_confirmed,
                )
            except _SessionExpiredError:
                landed = self._check_pregen_already_landed(
                    resolved_id,
                    expected_md5=local_md5,
                    expected_size=local_size,
                    relpath=norm,
                )
                if landed is not None:
                    return landed
                active_session = None
                active_offset = 0
                if session_attempt == 0:
                    continue
                raise DriveUploadError(f"Resumable upload session expired repeatedly for {norm!r}") from None
            except DriveConflictError:
                landed = self._check_pregen_already_landed(
                    resolved_id,
                    expected_md5=local_md5,
                    expected_size=local_size,
                    relpath=norm,
                )
                if landed is not None:
                    return landed
                raise

            return self._verify_uploaded_meta(
                result,
                expected_md5=local_md5,
                expected_size=local_size,
                relpath=norm,
            )

        raise DriveUploadError(f"Failed to upload {norm!r}")

    def _patch_resumable_file(
        self,
        file_id: str,
        relpath: str,
        local_path: Path,
        *,
        local_md5: str,
        local_size: int,
        mime_type: str,
        app_props: dict[str, str] | None = None,
        session_uri: str | None = None,
        offset: int = 0,
        chunk_size: int = DEFAULT_UPLOAD_CHUNK_BYTES,
        on_session_created: Callable[[str], None] | None = None,
        on_chunk_confirmed: Callable[[int], None] | None = None,
    ) -> dict[str, Any]:
        fid = validate_file_id(file_id)
        active_session: str | None = None
        active_offset = max(0, int(offset))

        if session_uri:
            probe = self.probe_resumable_session(session_uri, local_size, mime_type=mime_type)
            if probe.status == "completed" and probe.file_meta is not None:
                return self._verify_uploaded_meta(
                    probe.file_meta,
                    expected_md5=local_md5,
                    expected_size=local_size,
                    relpath=relpath,
                )
            if probe.status == "incomplete":
                active_session = session_uri
                active_offset = probe.confirmed_offset
                if on_chunk_confirmed is not None:
                    on_chunk_confirmed(active_offset)

        metadata: dict[str, Any] = {"mimeType": mime_type}
        if app_props:
            metadata["appProperties"] = app_props

        for session_attempt in range(2):
            if active_session is None:
                active_session = self._initiate_resumable_session(
                    method="PATCH",
                    url=f"{DRIVE_UPLOAD_BASE}/files/{urllib.parse.quote(fid, safe='')}",
                    metadata=metadata,
                    mime_type=mime_type,
                    total_size=local_size,
                )
                active_offset = 0
                if on_session_created is not None:
                    on_session_created(active_session)

            try:
                result = self._upload_chunks_to_session(
                    active_session,
                    local_path,
                    total_size=local_size,
                    mime_type=mime_type,
                    start_offset=active_offset,
                    chunk_size=chunk_size,
                    on_chunk_confirmed=on_chunk_confirmed,
                )
            except _SessionExpiredError:
                active_session = None
                active_offset = 0
                if session_attempt == 0:
                    continue
                raise DriveUploadError(f"Resumable PATCH session expired repeatedly for {relpath!r}") from None

            return self._verify_uploaded_meta(
                result,
                expected_md5=local_md5,
                expected_size=local_size,
                relpath=relpath,
            )

        raise DriveUploadError(f"Failed to PATCH {relpath!r}")

    def patch_existing_file(
        self,
        file_id: str,
        relpath: str,
        local_path: Path | str,
        *,
        expected_md5: str | None = None,
        expected_version: str | None = None,
        verify_boundary: bool = True,
        verify_parent_relpath: str | None = None,
        allow_subfolders: bool = False,
        app_props: dict[str, str] | None = None,
        session_uri: str | None = None,
        offset: int = 0,
        chunk_size: int = DEFAULT_UPLOAD_CHUNK_BYTES,
        mime_type: str | None = None,
        on_session_created: Callable[[str], None] | None = None,
        on_chunk_confirmed: Callable[[int], None] | None = None,
    ) -> dict[str, Any]:
        """Strictly scope-checked and version-checked in-place ``PATCH`` for an existing Drive file ID.

        Raises:
          - ``DriveBoundaryError`` if ``file_id`` is outside ``<native_drive_subdir>`` or ``verify_parent_relpath``.
          - ``DriveNotFoundError`` if ``file_id`` is missing or trashed remotely.
          - ``DriveConflictError`` if remote ``version`` or ``md5Checksum`` drifted from expected baseline.
        """
        fid = validate_file_id(file_id, label="file_id")
        norm = normalize_relpath(relpath)
        validated_props = validate_app_properties(app_props)
        src = Path(local_path)
        if not src.is_file():
            raise FileNotFoundError(f"Local file does not exist: {src}")

        local_md5, local_size = compute_file_md5_and_size(src)
        mime = _guess_mime_type(norm, mime_type)

        remote = self.get_file_metadata(fid)
        if remote is None or remote.get("trashed") is True:
            raise DriveNotFoundError(f"Drive file {fid} not found or trashed", status_code=404)

        if verify_boundary:
            in_scope, _ = self.verify_file_scope(
                fid,
                expected_parent_relpath=verify_parent_relpath,
                allow_subfolders=allow_subfolders,
                allow_trashed=False,
            )
            if not in_scope:
                raise DriveBoundaryError(
                    f"Refused to PATCH file {fid}: outside active scope {self.native_drive_subdir!r}"
                    + (f"/{verify_parent_relpath}" if verify_parent_relpath else "")
                )

        r_md5 = str(remote.get("md5Checksum") or "").lower()
        try:
            r_size = int(remote.get("size") or -1)
        except (TypeError, ValueError):
            r_size = -1
        if r_md5 == local_md5 and r_size == local_size:
            out = dict(remote)
            out["_conflict"] = False
            out["_action"] = "unchanged"
            return out

        norm_expected_md5 = expected_md5.lower() if isinstance(expected_md5, str) and expected_md5 else None
        if norm_expected_md5 is not None and r_md5 != norm_expected_md5:
            raise DriveConflictError(f"Remote MD5 drifted for file {fid}", status_code=409)
        if expected_version is not None and not _remote_version_matches(remote, expected_version):
            raise DriveConflictError(f"Remote version drifted for file {fid}", status_code=409)

        updated = self._patch_resumable_file(
            fid,
            norm,
            src,
            local_md5=local_md5,
            local_size=local_size,
            mime_type=mime,
            app_props=validated_props,
            session_uri=session_uri,
            offset=offset if session_uri else 0,
            chunk_size=chunk_size,
            on_session_created=on_session_created,
            on_chunk_confirmed=on_chunk_confirmed,
        )
        out = dict(updated)
        out["_conflict"] = False
        out["_action"] = "updated"
        return out

    def upsert_by_file_id(
        self,
        relpath: str,
        local_path: Path | str,
        *,
        expected_file_id: str | None = None,
        expected_md5: str | None = None,
        expected_version: str | None = None,
        pregen_id: str | None = None,
        app_props: dict[str, str] | None = None,
        session_uri: str | None = None,
        offset: int = 0,
        chunk_size: int = DEFAULT_UPLOAD_CHUNK_BYTES,
        mime_type: str | None = None,
        conflict_timestamp: str | None = None,
        on_session_created: Callable[[str], None] | None = None,
        on_chunk_confirmed: Callable[[int], None] | None = None,
    ) -> dict[str, Any]:
        """Update an editable file in-place via ``PATCH`` or create a ``.conflict-<ts>`` copy on remote drift.

        Semantics:
        - When ``expected_file_id`` is provided: inspect remote ``md5Checksum`` / ``trashed``.
          - If remote already matches local MD5/size: return remote metadata without uploading.
          - If ``expected_md5`` is provided and remote MD5 differs: preserve remote untouched and
            upload local version to a sibling ``.conflict-<ts>`` file.
          - Otherwise: ``PATCH`` update ``expected_file_id`` in-place and verify ``md5Checksum``.
        - When ``expected_file_id`` is omitted (or missing/trashed remotely):
          - Check existing non-trashed file(s) at ``relpath``.
          - If a unique match exists (and does not conflict with ``expected_md5``): ``PATCH`` it in-place.
          - If remote changed relative to ``expected_md5``: upload sibling ``.conflict-<ts>`` copy.
          - Otherwise create a new file with ``pregen_id``.
        """
        norm = normalize_relpath(relpath)
        validated_props = validate_app_properties(app_props)
        src = Path(local_path)
        if not src.is_file():
            raise FileNotFoundError(f"Local file does not exist: {src}")

        local_md5, local_size = compute_file_md5_and_size(src)
        mime = _guess_mime_type(norm, mime_type)
        norm_expected_md5 = expected_md5.lower() if isinstance(expected_md5, str) and expected_md5 else None

        def _upload_conflict_copy() -> dict[str, Any]:
            c_relpath = conflict_relpath(norm, conflict_timestamp)
            created = self.upload_new_immutable(
                c_relpath,
                src,
                pregen_id=pregen_id,
                app_props=validated_props,
                chunk_size=chunk_size,
                mime_type=mime,
                on_session_created=on_session_created,
                on_chunk_confirmed=on_chunk_confirmed,
            )
            out = dict(created)
            out["_conflict"] = True
            out["_conflict_relpath"] = c_relpath
            out["_action"] = "conflict_copy"
            return out

        def _matches_local(meta: dict[str, Any]) -> bool:
            r_md5 = str(meta.get("md5Checksum") or "").lower()
            try:
                r_size = int(meta.get("size") or -1)
            except (TypeError, ValueError):
                r_size = -1
            return r_md5 == local_md5 and r_size == local_size

        def _patch_target(target_meta: dict[str, Any], *, resume_uri: str | None = None) -> dict[str, Any]:
            if _matches_local(target_meta):
                out = dict(target_meta)
                out["_conflict"] = False
                out["_action"] = "unchanged"
                return out
            r_md5 = str(target_meta.get("md5Checksum") or "").lower()
            if norm_expected_md5 is not None and r_md5 != norm_expected_md5:
                return _upload_conflict_copy()
            if expected_version is not None and not _remote_version_matches(target_meta, expected_version):
                return _upload_conflict_copy()
            updated = self._patch_resumable_file(
                str(target_meta["id"]),
                norm,
                src,
                local_md5=local_md5,
                local_size=local_size,
                mime_type=mime,
                app_props=validated_props,
                session_uri=resume_uri,
                offset=offset if resume_uri else 0,
                chunk_size=chunk_size,
                on_session_created=on_session_created,
                on_chunk_confirmed=on_chunk_confirmed,
            )
            out = dict(updated)
            out["_conflict"] = False
            out["_action"] = "updated"
            return out

        # Case 1: explicit expected_file_id
        if expected_file_id:
            fid = validate_file_id(expected_file_id, label="expected_file_id")
            remote = self.get_file_metadata(fid)
            if remote is not None and remote.get("trashed") is not True:
                return _patch_target(remote, resume_uri=session_uri)

        # Case 2: crash recovery if pregen_id was already created before
        if pregen_id:
            validated_pregen = validate_file_id(pregen_id, label="pregen_id")
            existing_pregen = self.get_file_metadata(validated_pregen)
            if existing_pregen is not None:
                if existing_pregen.get("trashed") is True:
                    raise DriveConflictError(f"Pre-generated file ID {validated_pregen} already exists in trash")
                if _matches_local(existing_pregen):
                    out = dict(existing_pregen)
                    out["_conflict"] = False
                    out["_action"] = "created"
                    return out
                # Mutable file was edited locally after this job's pregen_id already landed on Drive:
                # PATCH the pregen_id file in-place to the current local content instead of raising
                # DriveChecksumError forever on retries.
                updated = self._patch_resumable_file(
                    str(existing_pregen["id"]),
                    norm,
                    src,
                    local_md5=local_md5,
                    local_size=local_size,
                    mime_type=mime,
                    app_props=validated_props,
                    session_uri=None,
                    offset=0,
                    chunk_size=chunk_size,
                    on_session_created=on_session_created,
                    on_chunk_confirmed=on_chunk_confirmed,
                )
                out = dict(updated)
                out["_conflict"] = False
                out["_action"] = "updated"
                return out

        # Case 3: lookup existing non-trashed file(s) at relpath to prevent duplicate copies
        existing = self.find_files(norm)
        if len(existing) == 1:
            return _patch_target(existing[0])
        if len(existing) > 1:
            if norm_expected_md5 is not None:
                matched = [m for m in existing if str(m.get("md5Checksum") or "").lower() == norm_expected_md5]
                if len(matched) == 1:
                    return _patch_target(matched[0])
                return _upload_conflict_copy()
            existing.sort(key=lambda m: (str(m.get("modifiedTime") or ""), str(m.get("id") or "")), reverse=True)
            return _patch_target(existing[0])

        # Case 4: no existing file -> create new with pregen_id
        created = self.upload_new_immutable(
            norm,
            src,
            pregen_id=pregen_id,
            app_props=validated_props,
            session_uri=session_uri if not expected_file_id else None,
            offset=offset if not expected_file_id else 0,
            chunk_size=chunk_size,
            mime_type=mime,
            on_session_created=on_session_created,
            on_chunk_confirmed=on_chunk_confirmed,
        )
        out = dict(created)
        out["_conflict"] = False
        out["_action"] = "created"
        return out

    def upload_archive(
        self,
        relpath: str,
        local_path: Path | str,
        *,
        chunk_mb: int = 64,
        pregen_id: str | None = None,
        app_props: dict[str, str] | None = None,
        session_uri: str | None = None,
        offset: int = 0,
        mime_type: str | None = None,
        on_session_created: Callable[[str], None] | None = None,
        on_chunk_confirmed: Callable[[int], None] | None = None,
    ) -> dict[str, Any]:
        """Resumable upload for large/content-addressed archives (``plugins/objects/``, ``env-cache/``).

        Skips upload if a non-trashed remote file at ``relpath`` already has matching MD5 and size.
        Verifies server ``md5Checksum`` after upload; raises ``DriveChecksumError`` on mismatch.
        """
        norm = normalize_relpath(relpath)
        validated_props = validate_app_properties(app_props)
        src = Path(local_path)
        if not src.is_file():
            raise FileNotFoundError(f"Local archive does not exist: {src}")

        local_md5, local_size = compute_file_md5_and_size(src)
        mime = _guess_mime_type(norm, mime_type or ("application/gzip" if norm.endswith(".gz") else None))
        chunk_bytes = align_chunk_size(max(1, int(chunk_mb)) * 1024 * 1024)

        existing = self.find_files(norm)
        for item in existing:
            r_md5 = str(item.get("md5Checksum") or "").lower()
            try:
                r_size = int(item.get("size") or -1)
            except (TypeError, ValueError):
                r_size = -1
            if r_md5 == local_md5 and r_size == local_size:
                out = dict(item)
                out["_skipped"] = True
                out["_action"] = "skipped"
                return out

        if existing:
            existing.sort(key=lambda m: (str(m.get("modifiedTime") or ""), str(m.get("id") or "")), reverse=True)
            updated = self._patch_resumable_file(
                str(existing[0]["id"]),
                norm,
                src,
                local_md5=local_md5,
                local_size=local_size,
                mime_type=mime,
                app_props=validated_props,
                session_uri=session_uri,
                offset=offset,
                chunk_size=chunk_bytes,
                on_session_created=on_session_created,
                on_chunk_confirmed=on_chunk_confirmed,
            )
            out = dict(updated)
            out["_skipped"] = False
            out["_action"] = "updated"
            return out

        created = self.upload_new_immutable(
            norm,
            src,
            pregen_id=pregen_id,
            app_props=validated_props,
            session_uri=session_uri,
            offset=offset,
            chunk_size=chunk_bytes,
            mime_type=mime,
            on_session_created=on_session_created,
            on_chunk_confirmed=on_chunk_confirmed,
        )
        out = dict(created)
        out["_skipped"] = False
        out["_action"] = "created"
        return out

    def trash_by_file_id(
        self,
        file_id: str,
        *,
        verify_boundary: bool = True,
    ) -> dict[str, Any]:
        """Controlled soft-delete (``trashed=true``).

        Strictly restricted to ``warmup/`` explicit deletes and ``env-cache/`` pruning.
        By default verifies that ``file_id`` resides under ``<native_drive_subdir>`` before trashing.
        """
        fid = validate_file_id(file_id)
        if verify_boundary:
            meta = self.get_file_metadata(fid, fields="id,name,parents,trashed,mimeType")
            if meta is None:
                raise DriveNotFoundError(f"Drive file {fid} not found", status_code=404)
            in_subdir, _ = self.verify_under_subdir(fid, allow_trashed=True)
            if not in_subdir:
                raise DriveBoundaryError(
                    f"Refused to trash file {fid}: not inside active Drive subdir {self.native_drive_subdir!r}"
                )

        resp = self._authed_request(
            "PATCH",
            f"{DRIVE_API_BASE}/files/{urllib.parse.quote(fid, safe='')}",
            params={"fields": "id,name,parents,trashed,modifiedTime"},
            json_body={"trashed": True},
            retryable=True,
        )
        if resp.status_code != 200:
            self._raise_http_error(resp, context="trash_by_file_id")
        return self._parse_json(resp, context="trash_by_file_id")

    # ------------------------------------------------------------------
    # Streaming Downloads (urllib stdlib + optional httpx pool)
    # ------------------------------------------------------------------

    def _should_use_httpx_download(self, expected_size: int | None) -> bool:
        if not self._use_httpx:
            return False
        if self._httpx_client is not None:
            return True
        # Never bypass urllib monkeypatches or custom urlopen hooks
        if self._custom_urlopen is not None or urllib.request.urlopen is not _STDLIB_URLOPEN:
            return False
        if expected_size is not None and expected_size < self._httpx_download_min_bytes:
            return False
        try:
            import httpx  # noqa: F401
        except ImportError:
            return False
        return True

    def _stream_download_urllib(
        self,
        url: str,
        dest_fh: Any,
        *,
        chunk_size: int,
    ) -> tuple[str, int]:
        validate_google_url(url)
        token = self.get_access_token()
        refreshed = False
        attempt = 0

        while attempt < self.max_retries:
            dest_fh.seek(0)
            dest_fh.truncate(0)
            digest = hashlib.md5()
            written = 0
            req = urllib.request.Request(
                url,
                headers={"Authorization": f"Bearer {token}"},
                method="GET",
            )
            try:
                with self._open_urllib(req) as resp:
                    while True:
                        buf = resp.read(chunk_size)
                        if not buf:
                            break
                        dest_fh.write(buf)
                        digest.update(buf)
                        written += len(buf)
                return digest.hexdigest().lower(), written
            except urllib.error.HTTPError as exc:
                status = int(exc.code)
                hdrs = {k.lower(): v for k, v in (exc.headers.items() if exc.headers else ())}
                try:
                    exc.close()
                except Exception:
                    pass
                if status == 401 and not refreshed:
                    refreshed = True
                    token = self.get_access_token(force_refresh=True, failed_token=token)
                    continue
                if status == 401:
                    raise DriveAuthError("Drive download rejected refreshed Bearer token (HTTP 401)", status_code=401) from None
                if status == 404:
                    raise DriveNotFoundError("Drive download target not found (HTTP 404)", status_code=404) from None
                if status in _RETRYABLE_HTTP_STATUSES and attempt + 1 < self.max_retries:
                    self._sleeper(self._backoff_seconds(attempt, hdrs))
                    attempt += 1
                    continue
                raise DriveClientError(f"Drive download failed (HTTP {status})", status_code=status) from None
            except DriveSecurityError:
                raise
            except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as exc:
                if attempt + 1 >= self.max_retries:
                    raise DriveClientError(self._redact(f"Drive download network error: {exc}")) from None
                self._sleeper(self._backoff_seconds(attempt))
                attempt += 1
        raise DriveClientError("Drive download exhausted retries")

    def _stream_download_httpx(
        self,
        url: str,
        dest_fh: Any,
        *,
        chunk_size: int,
    ) -> tuple[str, int]:
        import httpx

        validate_google_url(url)
        owns_client = self._httpx_client is None
        client = self._httpx_client or httpx.Client(timeout=self.timeout, follow_redirects=False)
        token = self.get_access_token()
        refreshed = False
        attempt = 0

        try:
            while attempt < self.max_retries:
                dest_fh.seek(0)
                dest_fh.truncate(0)
                digest = hashlib.md5()
                written = 0
                current_url = url
                current_headers = {"Authorization": f"Bearer {token}"}
                retry_without_penalty = False
                try:
                    # Follow at most 3 Google-only redirects explicitly
                    for _ in range(4):
                        validate_google_url(current_url)
                        with client.stream("GET", current_url, headers=current_headers) as resp:
                            if resp.status_code in {301, 302, 303, 307, 308} and resp.headers.get("location"):
                                next_url = urllib.parse.urljoin(current_url, resp.headers["location"])
                                validate_google_url(next_url)
                                old_host = (urllib.parse.urlsplit(current_url).hostname or "").lower()
                                new_host = (urllib.parse.urlsplit(next_url).hostname or "").lower()
                                if old_host != new_host:
                                    current_headers = {}
                                current_url = next_url
                                continue
                            if resp.status_code == 401 and not refreshed:
                                refreshed = True
                                token = self.get_access_token(force_refresh=True, failed_token=token)
                                retry_without_penalty = True
                                break
                            if resp.status_code == 401:
                                raise DriveAuthError(
                                    "Drive download rejected refreshed Bearer token (HTTP 401)", status_code=401
                                )
                            if resp.status_code == 404:
                                raise DriveNotFoundError(
                                    "Drive download target not found (HTTP 404)", status_code=404
                                )
                            if resp.status_code in _RETRYABLE_HTTP_STATUSES and attempt + 1 < self.max_retries:
                                hdrs = {k.lower(): v for k, v in resp.headers.items()}
                                self._sleeper(self._backoff_seconds(attempt, hdrs))
                                break
                            if resp.status_code not in {200, 206}:
                                raise DriveClientError(
                                    f"Drive download failed (HTTP {resp.status_code})", status_code=resp.status_code
                                )
                            for buf in resp.iter_bytes(chunk_size=chunk_size):
                                if not buf:
                                    continue
                                dest_fh.write(buf)
                                digest.update(buf)
                                written += len(buf)
                            return digest.hexdigest().lower(), written
                    if not retry_without_penalty:
                        attempt += 1
                except (DriveClientError, DriveSecurityError):
                    raise
                except Exception as exc:
                    if attempt + 1 >= self.max_retries:
                        raise DriveClientError(self._redact(f"Drive httpx download failed: {exc}")) from None
                    self._sleeper(self._backoff_seconds(attempt))
                    attempt += 1
            raise DriveClientError("Drive httpx download exhausted retries")
        finally:
            if owns_client:
                client.close()

    def download_file(
        self,
        file_id: str,
        target_path: Path | str,
        *,
        expected_md5: str | None = None,
        expected_size: int | None = None,
        chunk_size: int = DEFAULT_DOWNLOAD_CHUNK_BYTES,
        atomic: bool = True,
    ) -> dict[str, Any]:
        """Download a Drive file to ``target_path`` with streaming MD5/size verification."""
        fid = validate_file_id(file_id)
        target = Path(target_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        url = f"{DRIVE_API_BASE}/files/{urllib.parse.quote(fid, safe='')}?alt=media"
        use_httpx = self._should_use_httpx_download(expected_size)

        if atomic:
            fd, tmp_name = tempfile.mkstemp(prefix=".drive-dl-", suffix=".tmp", dir=str(target.parent))
            tmp_path = Path(tmp_name)
        else:
            fd = -1
            tmp_path = target

        try:
            if atomic:
                fh_ctx = os.fdopen(fd, "wb")
            else:
                fh_ctx = target.open("wb")
            with fh_ctx as fh:
                if use_httpx:
                    actual_md5, actual_size = self._stream_download_httpx(url, fh, chunk_size=chunk_size)
                else:
                    actual_md5, actual_size = self._stream_download_urllib(url, fh, chunk_size=chunk_size)
                fh.flush()

            if expected_size is not None and actual_size != int(expected_size):
                raise DriveChecksumError(
                    f"Downloaded size mismatch for {fid}: expected {expected_size}, got {actual_size}"
                )
            if expected_md5 is not None and actual_md5 != expected_md5.lower():
                raise DriveChecksumError(
                    f"Downloaded MD5 mismatch for {fid}: expected {expected_md5}, got {actual_md5}"
                )
            if atomic:
                os.replace(tmp_path, target)
            return {"file_id": fid, "path": str(target), "size": actual_size, "md5": actual_md5}
        except BaseException:
            if atomic:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass
            raise

    def download_relpath(
        self,
        relpath: str,
        target_path: Path | str,
        *,
        verify_md5: bool = True,
        chunk_size: int = DEFAULT_DOWNLOAD_CHUNK_BYTES,
    ) -> dict[str, Any] | None:
        """Download ``<native_drive_subdir>/<relpath>`` if present; return ``None`` if not found."""
        meta = self.find_file(relpath)
        if meta is None:
            return None
        expected_md5 = str(meta.get("md5Checksum") or "").lower() or None if verify_md5 else None
        expected_size = int(meta["size"]) if meta.get("size") is not None else None
        result = self.download_file(
            str(meta["id"]),
            target_path,
            expected_md5=expected_md5,
            expected_size=expected_size,
            chunk_size=chunk_size,
        )
        result["meta"] = meta
        return result

    def download_bytes(self, file_id: str, *, expected_md5: str | None = None) -> bytes:
        """Download a small Drive file into memory and optionally verify MD5."""
        fid = validate_file_id(file_id)
        resp = self._authed_request(
            "GET",
            f"{DRIVE_API_BASE}/files/{urllib.parse.quote(fid, safe='')}",
            params={"alt": "media"},
            retryable=True,
        )
        if resp.status_code != 200:
            self._raise_http_error(resp, context="download_bytes")
        actual_md5 = hashlib.md5(resp.body).hexdigest().lower()
        if expected_md5 is not None and actual_md5 != expected_md5.lower():
            raise DriveChecksumError(
                f"Downloaded bytes MD5 mismatch for {fid}: expected {expected_md5}, got {actual_md5}"
            )
        return resp.body

    def download_range(
        self,
        file_id: str,
        start: int,
        end: int,
    ) -> tuple[bytes, int | None]:
        """Fetch an inclusive byte range ``[start, end]`` via HTTP Range, returning ``(data, total_size)``."""
        fid = validate_file_id(file_id)
        if start < 0 or end < start:
            raise DriveValidationError(f"Invalid byte range [{start}, {end}]")
        expected_max = end - start + 1
        resp = self._authed_request(
            "GET",
            f"{DRIVE_API_BASE}/files/{urllib.parse.quote(fid, safe='')}",
            params={"alt": "media"},
            headers={"Range": f"bytes={start}-{end}"},
            retryable=True,
        )
        if resp.status_code == 206:
            cr = resp.headers.get("content-range") or ""
            m = _CONTENT_RANGE_RE.search(cr)
            if not m:
                raise DriveClientError(f"Drive Range response for {fid} missing valid Content-Range header")
            r_start = int(m.group(1))
            r_end = int(m.group(2))
            r_total = None if m.group(3) == "*" else int(m.group(3))
            if r_start != start or r_end < r_start or r_end > end:
                raise DriveClientError(
                    f"Drive Range response bounds mismatch for {fid}: requested {start}-{end}, got {r_start}-{r_end}"
                )
            if len(resp.body) != (r_end - r_start + 1):
                raise DriveClientError(
                    f"Drive Range short read for {fid}: expected {r_end - r_start + 1}, got {len(resp.body)}"
                )
            return resp.body, r_total
        if resp.status_code == 200:
            if start != 0 or len(resp.body) > expected_max:
                raise DriveClientError(
                    f"Drive returned unexpected HTTP 200 ({len(resp.body)} bytes) for Range {start}-{end} on {fid}"
                )
            return resp.body, len(resp.body)
        if resp.status_code == 416:
            cr = resp.headers.get("content-range") or ""
            m = _CONTENT_RANGE_UNSAT_RE.search(cr)
            total = int(m.group(1)) if m else 0
            return b"", total
        self._raise_http_error(resp, context="download_range")
        raise AssertionError("unreachable")
