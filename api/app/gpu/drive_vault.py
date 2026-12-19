"""Scoped VPS persistent keyring (vault) for Google Drive client-side encryption.

Specification: ``docs/specs/DRIVE_CLIENT_SIDE_ENCRYPTION.md`` (§4.1, §4.3).

Security invariants:
- Strictly isolated per ``(owner_id, drive_account_id, native_drive_subdir)`` via
  ``scope_digest = SHA256(compact_utf8_json([owner_id, drive_account_id, native_drive_subdir]))``.
- Independent from credential ``ENCRYPTION_KEY`` (never imports ``app.security``).
- Stored solely at ``${DATA_DIR}/vault/<scope_digest>/drive-vault.json`` with directory
  mode ``0700``, file mode ``0600``, symlink rejection (including ``O_NOFOLLOW``),
  cross-process file locking, and atomic temp-write + ``fsync`` + ``os.replace`` + dir ``fsync``.
- Fail-closed: missing or corrupted vaults are NEVER silently recreated or overwritten.
- Key lifecycle: ``pending`` -> ``active`` -> ``decrypt_only``. Every version tracks its
  own ``backup_confirmed_at``; unconfirmed keys cannot be activated.
"""

from __future__ import annotations

import contextlib
import errno
import hashlib
import hmac
import json
import os
import re
import secrets
import stat
import threading
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..config import settings as app_settings
from ..filelocks import file_lock
from .drive_crypto import (
    FormatError,
    InvalidKeyError,
    compute_key_id,
    decode_key_b64url,
    encode_key_b64url,
    format_key_file,
    generate_master_key,
    parse_key_file,
    parse_strict_json_object,
)
from .native_drive_scope import validate_native_drive_subdir

VAULT_FORMAT = "CGS-DRIVE-VAULT-1"
VAULT_VERSION = 1
VAULT_FILENAME = "drive-vault.json"
VAULT_LOCK_FILENAME = "drive-vault.lock"

KEY_STATE_PENDING = "pending"
KEY_STATE_ACTIVE = "active"
KEY_STATE_DECRYPT_ONLY = "decrypt_only"
VALID_KEY_STATES = frozenset({KEY_STATE_PENDING, KEY_STATE_ACTIVE, KEY_STATE_DECRYPT_ONLY})

_HEX32_RE = re.compile(r"^[0-9a-f]{32}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_THREAD_LOCKS_GUARD = threading.Lock()
_THREAD_LOCKS: dict[str, threading.RLock] = {}


# ---------------------------------------------------------------------------
# Exceptions (never include raw key material in messages)
# ---------------------------------------------------------------------------


class DriveVaultError(Exception):
    """Base error for Drive client-side encryption vault operations."""


class VaultSecurityError(DriveVaultError):
    """Filesystem security invariant violated (symlink, non-regular file, loose permissions)."""


class VaultMissingError(DriveVaultError):
    """Vault file does not exist for the requested scope."""


class VaultCorruptError(DriveVaultError):
    """Vault file exists but is malformed, structurally invalid, or inconsistent."""


class VaultScopeMismatchError(VaultCorruptError):
    """Vault file's embedded scope does not match the requested scope."""


class VaultKeyNotFoundError(DriveVaultError):
    """Requested key_id does not exist in this scope's vault."""


class VaultKeyConflictError(DriveVaultError):
    """Imported key collides with an existing key_id using different key material."""


class VaultBackupMismatchError(DriveVaultError):
    """Submitted backup content does not match the target key version in this scope."""


class VaultBackupUnconfirmedError(DriveVaultError):
    """Attempted to activate a key version whose backup has not been confirmed."""


class VaultNoActiveKeyError(DriveVaultError):
    """No confirmed active key is set for this scope."""


class VaultStateError(DriveVaultError):
    """Invalid key lifecycle transition (e.g. discarding non-pending key or duplicate pending key)."""


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _validate_scope_component(value: str, label: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a string")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{label} cannot be empty")
    if len(cleaned) > 256:
        raise ValueError(f"{label} exceeds maximum length")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in cleaned):
        raise ValueError(f"{label} contains control characters")
    return cleaned


def _validate_key_id(key_id: str) -> str:
    if not isinstance(key_id, str) or not _HEX32_RE.fullmatch(key_id):
        raise InvalidKeyError("key_id must be 32 lowercase hex characters")
    return key_id


def _validate_iso_timestamp(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise VaultCorruptError(f"Invalid {label} timestamp in vault")
    try:
        datetime.fromisoformat(value)
    except ValueError as exc:
        raise VaultCorruptError(f"Unparseable {label} timestamp in vault") from exc
    return value


@dataclass(frozen=True)
class VaultScope:
    """Strict isolation tuple: ``(owner_id, drive_account_id, native_drive_subdir)``."""

    owner_id: str
    drive_account_id: str
    native_drive_subdir: str

    def __post_init__(self) -> None:
        owner = _validate_scope_component(self.owner_id, "owner_id")
        account = _validate_scope_component(self.drive_account_id, "drive_account_id")
        subdir = validate_native_drive_subdir(self.native_drive_subdir)
        object.__setattr__(self, "owner_id", owner)
        object.__setattr__(self, "drive_account_id", account)
        object.__setattr__(self, "native_drive_subdir", subdir)

    @property
    def digest(self) -> str:
        """SHA-256 hex digest of compact UTF-8 JSON array ``[owner_id, drive_account_id, native_drive_subdir]``."""
        encoded = json.dumps(
            [self.owner_id, self.drive_account_id, self.native_drive_subdir],
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def to_dict(self) -> dict[str, str]:
        return {
            "owner_id": self.owner_id,
            "drive_account_id": self.drive_account_id,
            "native_drive_subdir": self.native_drive_subdir,
        }


def compute_scope_digest(owner_id: str, drive_account_id: str, native_drive_subdir: str) -> str:
    """Compute canonical scope digest for ``(owner_id, drive_account_id, native_drive_subdir)``."""
    return VaultScope(owner_id, drive_account_id, native_drive_subdir).digest


@dataclass(frozen=True)
class KeyVersionInfo:
    """Non-secret metadata for a single key version in the vault."""

    key_id: str
    state: str
    created_at: str
    backup_confirmed_at: str | None

    @property
    def backup_confirmed(self) -> bool:
        return self.backup_confirmed_at is not None

    def to_dict(self) -> dict[str, Any]:
        return {
            "key_id": self.key_id,
            "state": self.state,
            "created_at": self.created_at,
            "backup_confirmed_at": self.backup_confirmed_at,
            "backup_confirmed": self.backup_confirmed,
        }


@dataclass(frozen=True)
class VaultStatus:
    """Non-secret summary of a scoped vault suitable for status APIs and diagnostics."""

    scope: VaultScope
    scope_digest: str
    vault_present: bool
    active_key_id: str | None
    keys: tuple[KeyVersionInfo, ...]
    updated_at: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "scope_digest": self.scope_digest,
            "vault_present": self.vault_present,
            "active_key_id": self.active_key_id,
            "keys": [entry.to_dict() for entry in self.keys],
            "updated_at": self.updated_at,
        }


@dataclass(frozen=True)
class GeneratedKeyResult:
    """One-time result returned when generating a new ``pending`` key version.

    ``__repr__`` redacts ``backup_json`` so raw key material is never printed in logs/tracebacks.
    """

    key_info: KeyVersionInfo
    backup_json: str

    def __repr__(self) -> str:
        return f"GeneratedKeyResult(key_info={self.key_info!r}, backup_json='<redacted>')"


@dataclass(frozen=True)
class ImportKeyResult:
    """Result returned when importing a ``CGS-VAULT-KEY-1`` backup file."""

    key_info: KeyVersionInfo
    already_existed: bool


@dataclass
class _VaultEntry:
    key_id: str
    raw_key: bytes
    state: str
    created_at: str
    backup_confirmed_at: str | None

    def __repr__(self) -> str:
        return f"_VaultEntry(key_id={self.key_id!r}, state={self.state!r}, raw_key='<redacted>')"

    def to_info(self) -> KeyVersionInfo:
        return KeyVersionInfo(
            key_id=self.key_id,
            state=self.state,
            created_at=self.created_at,
            backup_confirmed_at=self.backup_confirmed_at,
        )

    def to_disk_dict(self) -> dict[str, Any]:
        return {
            "key_id": self.key_id,
            "key": encode_key_b64url(self.raw_key),
            "state": self.state,
            "created_at": self.created_at,
            "backup_confirmed_at": self.backup_confirmed_at,
        }


@dataclass
class _VaultDocument:
    scope: VaultScope
    active_key_id: str | None
    entries: list[_VaultEntry]
    updated_at: str

    def __repr__(self) -> str:
        return (
            f"_VaultDocument(scope_digest={self.scope.digest!r}, "
            f"active_key_id={self.active_key_id!r}, key_count={len(self.entries)})"
        )

    def find(self, key_id: str) -> _VaultEntry | None:
        for entry in self.entries:
            if hmac.compare_digest(entry.key_id, key_id):
                return entry
        return None

    def to_status(self) -> VaultStatus:
        return VaultStatus(
            scope=self.scope,
            scope_digest=self.scope.digest,
            vault_present=True,
            active_key_id=self.active_key_id,
            keys=tuple(entry.to_info() for entry in self.entries),
            updated_at=self.updated_at,
        )

    def to_disk_bytes(self) -> bytes:
        payload = {
            "format": VAULT_FORMAT,
            "version": VAULT_VERSION,
            "scope": self.scope.to_dict(),
            "scope_digest": self.scope.digest,
            "active_key_id": self.active_key_id,
            "keys": [entry.to_disk_dict() for entry in self.entries],
            "updated_at": self.updated_at,
        }
        return (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


# ---------------------------------------------------------------------------
# Filesystem Security & Atomic I/O Helpers
# ---------------------------------------------------------------------------


def _thread_lock_for(path: Path) -> threading.RLock:
    key = str(path)
    with _THREAD_LOCKS_GUARD:
        lock = _THREAD_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _THREAD_LOCKS[key] = lock
        return lock


def _reject_symlink(path: Path, label: str) -> None:
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return
    except OSError as exc:
        raise VaultSecurityError(f"Cannot inspect {label}: {exc.strerror or exc}") from exc
    if stat.S_ISLNK(st.st_mode):
        raise VaultSecurityError(f"Refusing symlink for {label}")


def _assert_secure_dir(path: Path, label: str, *, enforce_mode: bool = True) -> None:
    _reject_symlink(path, label)
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return
    if not stat.S_ISDIR(st.st_mode):
        raise VaultSecurityError(f"Expected directory for {label}")
    if enforce_mode and os.name != "nt":
        if stat.S_IMODE(st.st_mode) & 0o077:
            raise VaultSecurityError(f"Insecure permissions on {label}; expected 0700")


def _ensure_secure_dir(path: Path, label: str) -> None:
    _reject_symlink(path, label)
    if path.exists():
        _assert_secure_dir(path, label, enforce_mode=True)
        return
    try:
        os.mkdir(path, 0o700)
    except FileExistsError:
        _assert_secure_dir(path, label, enforce_mode=True)
        return
    if os.name != "nt":
        os.chmod(path, 0o700)
    _assert_secure_dir(path, label, enforce_mode=True)


def _fsync_directory(dir_path: Path) -> None:
    if os.name == "nt":
        return
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(dir_path, flags)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _open_regular_file_nofollow(path: Path, flags: int, mode: int = 0o600, *, label: str) -> int:
    _reject_symlink(path, label)
    open_flags = flags | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, open_flags, mode)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise VaultSecurityError(f"Refusing symlink for {label}") from exc
        if exc.errno == errno.ENOENT:
            raise FileNotFoundError(str(path)) from exc
        raise
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise VaultSecurityError(f"Expected regular file for {label}")
        if os.name != "nt" and (stat.S_IMODE(st.st_mode) & 0o077):
            raise VaultSecurityError(f"Insecure permissions on {label}; expected 0600")
        return fd
    except Exception:
        os.close(fd)
        raise


def _read_regular_file_strict(path: Path, *, label: str) -> bytes:
    fd = _open_regular_file_nofollow(path, os.O_RDONLY, label=label)
    try:
        with os.fdopen(fd, "rb") as handle:
            return handle.read()
    except Exception:
        # os.fdopen takes ownership once created; only close if fdopen itself failed.
        raise


def _atomic_write_secure_file(target_path: Path, data: bytes, *, label: str) -> None:
    parent = target_path.parent
    _assert_secure_dir(parent, f"{label} directory", enforce_mode=True)
    _reject_symlink(target_path, label)

    tmp_name = f".{target_path.name}.{os.getpid()}.{secrets.token_hex(8)}.tmp"
    tmp_path = parent / tmp_name
    create_flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(tmp_path, create_flags, 0o600)
    try:
        if os.name != "nt":
            os.fchmod(fd, 0o600)
        view = memoryview(data)
        written = 0
        while written < len(view):
            written += os.write(fd, view[written:])
        os.fsync(fd)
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
        _fsync_directory(parent)
    except Exception:
        with contextlib.suppress(OSError):
            os.unlink(tmp_path)
        raise


# ---------------------------------------------------------------------------
# Vault Document Parsing & Invariant Validation
# ---------------------------------------------------------------------------


def _parse_vault_document(raw: bytes, expected_scope: VaultScope) -> _VaultDocument:
    if not raw:
        raise VaultCorruptError("Vault file is empty")
    try:
        obj = parse_strict_json_object(raw)
    except FormatError as exc:
        raise VaultCorruptError(f"Vault file JSON is corrupted: {exc}") from exc

    if obj.get("format") != VAULT_FORMAT:
        raise VaultCorruptError(f"Unsupported vault format: {obj.get('format')!r}")
    if obj.get("version") != VAULT_VERSION or isinstance(obj.get("version"), bool):
        raise VaultCorruptError(f"Unsupported vault version: {obj.get('version')!r}")

    scope_obj = obj.get("scope")
    if not isinstance(scope_obj, dict):
        raise VaultCorruptError("Vault scope metadata is missing or invalid")
    try:
        stored_scope = VaultScope(
            owner_id=scope_obj.get("owner_id", ""),
            drive_account_id=scope_obj.get("drive_account_id", ""),
            native_drive_subdir=scope_obj.get("native_drive_subdir", ""),
        )
    except ValueError as exc:
        raise VaultCorruptError(f"Vault scope metadata is invalid: {exc}") from exc

    stored_digest = obj.get("scope_digest")
    if not isinstance(stored_digest, str) or not _HEX64_RE.fullmatch(stored_digest):
        raise VaultCorruptError("Vault scope_digest is missing or invalid")
    if stored_digest != stored_scope.digest:
        raise VaultCorruptError("Vault scope_digest does not match embedded scope")
    if stored_scope != expected_scope or not hmac.compare_digest(stored_digest, expected_scope.digest):
        raise VaultScopeMismatchError("Vault scope does not match requested scope")

    active_key_id = obj.get("active_key_id")
    if active_key_id is not None:
        if not isinstance(active_key_id, str) or not _HEX32_RE.fullmatch(active_key_id):
            raise VaultCorruptError("Vault active_key_id is invalid")

    updated_at = _validate_iso_timestamp(obj.get("updated_at"), "updated_at")

    raw_keys = obj.get("keys")
    if not isinstance(raw_keys, list):
        raise VaultCorruptError("Vault keys list is missing or invalid")

    entries: list[_VaultEntry] = []
    seen_ids: set[str] = set()
    active_entries: list[_VaultEntry] = []

    for item in raw_keys:
        if not isinstance(item, dict):
            raise VaultCorruptError("Vault key entry must be an object")
        kid = item.get("key_id")
        if not isinstance(kid, str) or not _HEX32_RE.fullmatch(kid):
            raise VaultCorruptError("Vault key entry has invalid key_id")
        if kid in seen_ids:
            raise VaultCorruptError(f"Duplicate key_id in vault: {kid}")
        seen_ids.add(kid)

        encoded_key = item.get("key")
        try:
            raw_key = decode_key_b64url(encoded_key)
        except InvalidKeyError as exc:
            raise VaultCorruptError(f"Vault key material is invalid for key_id={kid}") from exc

        computed_kid = compute_key_id(raw_key).hex()
        if not hmac.compare_digest(computed_kid, kid):
            raise VaultCorruptError(f"Vault key fingerprint mismatch for key_id={kid}")

        state = item.get("state")
        if not isinstance(state, str) or state not in VALID_KEY_STATES:
            raise VaultCorruptError(f"Vault key entry has invalid state: {state!r}")

        created_at = _validate_iso_timestamp(item.get("created_at"), "created_at")
        raw_confirmed = item.get("backup_confirmed_at")
        backup_confirmed_at = (
            None if raw_confirmed is None else _validate_iso_timestamp(raw_confirmed, "backup_confirmed_at")
        )

        if state == KEY_STATE_ACTIVE and backup_confirmed_at is None:
            raise VaultCorruptError(f"Active key_id={kid} is missing backup confirmation")

        entry = _VaultEntry(
            key_id=kid,
            raw_key=raw_key,
            state=state,
            created_at=created_at,
            backup_confirmed_at=backup_confirmed_at,
        )
        entries.append(entry)
        if state == KEY_STATE_ACTIVE:
            active_entries.append(entry)

    if len(active_entries) > 1:
        raise VaultCorruptError("Vault contains multiple active keys")
    if active_key_id is None:
        if active_entries:
            raise VaultCorruptError("Vault has an active key entry but active_key_id is null")
    else:
        if len(active_entries) != 1 or not hmac.compare_digest(active_entries[0].key_id, active_key_id):
            raise VaultCorruptError("Vault active_key_id does not match active key entry")

    return _VaultDocument(
        scope=stored_scope,
        active_key_id=active_key_id,
        entries=entries,
        updated_at=updated_at,
    )


# ---------------------------------------------------------------------------
# DriveVaultStore
# ---------------------------------------------------------------------------


class DriveVaultStore:
    """Persistent, scope-isolated keyring manager backed by ``${DATA_DIR}/vault/<scope_digest>/``."""

    def __init__(self, *, data_dir: Path | str | None = None, vault_root: Path | str | None = None) -> None:
        if data_dir is not None and vault_root is not None:
            raise ValueError("Specify at most one of data_dir or vault_root")
        if vault_root is not None:
            self._data_dir: Path | None = None
            self._vault_root = Path(vault_root)
        elif data_dir is not None:
            self._data_dir = Path(data_dir)
            self._vault_root = self._data_dir / "vault"
        else:
            self._data_dir = app_settings.data_dir if app_settings.drive_vault_dir is None else None
            self._vault_root = app_settings.resolved_drive_vault_dir

    @property
    def vault_root(self) -> Path:
        return self._vault_root

    def scope_dir(self, scope: VaultScope) -> Path:
        return self._vault_root / scope.digest

    def vault_path(self, scope: VaultScope) -> Path:
        return self.scope_dir(scope) / VAULT_FILENAME

    def lock_path(self, scope: VaultScope) -> Path:
        return self.scope_dir(scope) / VAULT_LOCK_FILENAME

    def _validate_base_dirs_for_read(self, scope: VaultScope) -> tuple[Path, Path]:
        if self._data_dir is not None:
            _reject_symlink(self._data_dir, "data_dir")
        _assert_secure_dir(self._vault_root, "vault_root", enforce_mode=True)
        sdir = self.scope_dir(scope)
        _assert_secure_dir(sdir, "scope_dir", enforce_mode=True)
        vpath = self.vault_path(scope)
        _reject_symlink(vpath, "drive-vault.json")
        return sdir, vpath

    def _prepare_dirs_for_write(self, scope: VaultScope) -> tuple[Path, Path]:
        if self._data_dir is not None:
            _reject_symlink(self._data_dir, "data_dir")
            self._data_dir.mkdir(parents=True, exist_ok=True)
            _reject_symlink(self._data_dir, "data_dir")
        else:
            self._vault_root.parent.mkdir(parents=True, exist_ok=True)
        _ensure_secure_dir(self._vault_root, "vault_root")
        sdir = self.scope_dir(scope)
        _ensure_secure_dir(sdir, "scope_dir")
        return sdir, self.vault_path(scope)

    @contextlib.contextmanager
    def _scope_lock(self, scope: VaultScope, *, create_dirs: bool) -> Iterator[None]:
        lpath = self.lock_path(scope)
        tlock = _thread_lock_for(lpath)
        with tlock:
            if create_dirs:
                self._prepare_dirs_for_write(scope)
            else:
                sdir, _ = self._validate_base_dirs_for_read(scope)
                if not sdir.exists():
                    yield
                    return

            _reject_symlink(lpath, "drive-vault.lock")
            open_flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
            try:
                fd = os.open(lpath, open_flags, 0o600)
            except OSError as exc:
                if exc.errno == errno.ELOOP:
                    raise VaultSecurityError("Refusing symlink for drive-vault.lock") from exc
                raise
            try:
                st = os.fstat(fd)
                if not stat.S_ISREG(st.st_mode):
                    raise VaultSecurityError("Expected regular file for drive-vault.lock")
                if os.name != "nt":
                    if stat.S_IMODE(st.st_mode) & 0o077:
                        os.fchmod(fd, 0o600)
                handle = os.fdopen(fd, "r+b")
            except Exception:
                os.close(fd)
                raise

            with handle:
                with file_lock(handle, blocking=True):
                    yield

    def _load_unlocked(self, scope: VaultScope) -> _VaultDocument:
        _, vpath = self._validate_base_dirs_for_read(scope)
        try:
            raw = _read_regular_file_strict(vpath, label="drive-vault.json")
        except FileNotFoundError as exc:
            raise VaultMissingError(f"Vault not initialized for scope {scope.digest}") from exc
        return _parse_vault_document(raw, scope)

    def _load_or_init_unlocked(self, scope: VaultScope, *, allow_create: bool) -> _VaultDocument:
        _, vpath = self._validate_base_dirs_for_read(scope)
        try:
            raw = _read_regular_file_strict(vpath, label="drive-vault.json")
        except FileNotFoundError as exc:
            if not allow_create:
                raise VaultMissingError(f"Vault missing for scope {scope.digest}; refusing automatic recreation") from exc
            return _VaultDocument(
                scope=scope,
                active_key_id=None,
                entries=[],
                updated_at=_utcnow_iso(),
            )
        # Existing file MUST parse cleanly; corrupt files are NEVER overwritten.
        return _parse_vault_document(raw, scope)

    def _save_unlocked(self, doc: _VaultDocument) -> None:
        doc.updated_at = _utcnow_iso()
        _, vpath = self._prepare_dirs_for_write(doc.scope)
        _atomic_write_secure_file(vpath, doc.to_disk_bytes(), label="drive-vault.json")

    # ------------------------------------------------------------------
    # Public Read APIs
    # ------------------------------------------------------------------

    def vault_exists(self, scope: VaultScope) -> bool:
        """Return True if a regular vault file exists for ``scope`` (fails closed on symlinks/bad perms)."""
        _, vpath = self._validate_base_dirs_for_read(scope)
        try:
            st = os.lstat(vpath)
        except FileNotFoundError:
            return False
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
            raise VaultSecurityError("Invalid drive-vault.json file type")
        if os.name != "nt" and (stat.S_IMODE(st.st_mode) & 0o077):
            raise VaultSecurityError("Insecure permissions on drive-vault.json; expected 0600")
        return True

    def get_status(self, scope: VaultScope) -> VaultStatus:
        """Return non-secret vault status. Raises ``VaultCorruptError`` / ``VaultSecurityError`` on corruption."""
        with self._scope_lock(scope, create_dirs=False):
            try:
                doc = self._load_unlocked(scope)
            except VaultMissingError:
                return VaultStatus(
                    scope=scope,
                    scope_digest=scope.digest,
                    vault_present=False,
                    active_key_id=None,
                    keys=(),
                    updated_at=None,
                )
            return doc.to_status()

    def get_keyring(self, scope: VaultScope, *, include_pending: bool = False) -> dict[str, bytes]:
        """Return ``{key_id_hex: mk_bytes}`` strictly for ``scope``."""
        with self._scope_lock(scope, create_dirs=False):
            doc = self._load_unlocked(scope)
            allowed_states = VALID_KEY_STATES if include_pending else {KEY_STATE_ACTIVE, KEY_STATE_DECRYPT_ONLY}
            return {entry.key_id: entry.raw_key for entry in doc.entries if entry.state in allowed_states}

    def get_active_key(self, scope: VaultScope) -> tuple[str, bytes]:
        """Return ``(active_key_id, mk_bytes)`` for ``scope``; fails closed if none is active."""
        with self._scope_lock(scope, create_dirs=False):
            doc = self._load_unlocked(scope)
            if doc.active_key_id is None:
                raise VaultNoActiveKeyError(f"No active encryption key configured for scope {scope.digest}")
            entry = doc.find(doc.active_key_id)
            if entry is None or entry.state != KEY_STATE_ACTIVE or entry.backup_confirmed_at is None:
                raise VaultCorruptError("Active key invariant violated")
            return entry.key_id, entry.raw_key

    def get_key_by_id(self, scope: VaultScope, key_id: str, *, allow_pending: bool = False) -> bytes:
        """Return raw 32-byte master key for ``key_id`` strictly within ``scope``."""
        kid = _validate_key_id(key_id)
        with self._scope_lock(scope, create_dirs=False):
            doc = self._load_unlocked(scope)
            entry = doc.find(kid)
            if entry is None:
                raise VaultKeyNotFoundError(f"Key {kid} not found in scope {scope.digest}")
            if not allow_pending and entry.state == KEY_STATE_PENDING:
                raise VaultStateError(f"Key {kid} is still pending backup confirmation")
            return entry.raw_key

    def select_keys_for_session(
        self,
        scope: VaultScope,
        required_key_ids: Iterable[str] = (),
        *,
        include_active: bool = True,
    ) -> dict[str, bytes]:
        """Select minimal non-pending key subset for a Colab session strictly within ``scope``."""
        requested = {_validate_key_id(kid) for kid in required_key_ids}
        with self._scope_lock(scope, create_dirs=False):
            doc = self._load_unlocked(scope)
            selected: dict[str, bytes] = {}
            if include_active and doc.active_key_id is not None:
                active = doc.find(doc.active_key_id)
                if active is not None and active.state == KEY_STATE_ACTIVE:
                    selected[active.key_id] = active.raw_key
            for kid in sorted(requested):
                entry = doc.find(kid)
                if entry is not None and entry.state in {KEY_STATE_ACTIVE, KEY_STATE_DECRYPT_ONLY}:
                    selected[entry.key_id] = entry.raw_key
            return selected

    # ------------------------------------------------------------------
    # Public Lifecycle Write APIs
    # ------------------------------------------------------------------

    def generate_key(
        self,
        scope: VaultScope,
        *,
        replace_pending: bool = False,
        allow_create: bool = True,
    ) -> GeneratedKeyResult:
        """Generate a new 32-byte master key in ``pending`` state and return one-time ``.key`` backup JSON."""
        with self._scope_lock(scope, create_dirs=allow_create):
            doc = self._load_or_init_unlocked(scope, allow_create=allow_create)
            pending_entries = [e for e in doc.entries if e.state == KEY_STATE_PENDING]
            if pending_entries:
                if not replace_pending:
                    raise VaultStateError(
                        "A pending key already exists; confirm its backup or discard it before generating a new key"
                    )
                doc.entries = [e for e in doc.entries if e.state != KEY_STATE_PENDING]

            mk = generate_master_key()
            kid = compute_key_id(mk).hex()
            if doc.find(kid) is not None:
                raise VaultKeyConflictError(f"Generated key_id {kid} collides with existing vault entry")

            entry = _VaultEntry(
                key_id=kid,
                raw_key=mk,
                state=KEY_STATE_PENDING,
                created_at=_utcnow_iso(),
                backup_confirmed_at=None,
            )
            doc.entries.append(entry)
            self._save_unlocked(doc)
            return GeneratedKeyResult(
                key_info=entry.to_info(),
                backup_json=format_key_file(mk),
            )

    def discard_pending_key(self, scope: VaultScope, key_id: str | None = None) -> list[str]:
        """Discard unactivated ``pending`` key version(s). Refuses to discard active or historical keys."""
        target_kid = _validate_key_id(key_id) if key_id is not None else None
        with self._scope_lock(scope, create_dirs=False):
            doc = self._load_unlocked(scope)
            if target_kid is not None:
                entry = doc.find(target_kid)
                if entry is None:
                    raise VaultKeyNotFoundError(f"Key {target_kid} not found in scope {scope.digest}")
                if entry.state != KEY_STATE_PENDING:
                    raise VaultStateError(
                        f"Cannot discard key {target_kid} in state {entry.state!r}; only pending keys can be discarded"
                    )
                doc.entries = [e for e in doc.entries if not hmac.compare_digest(e.key_id, target_kid)]
                discarded = [target_kid]
            else:
                discarded = [e.key_id for e in doc.entries if e.state == KEY_STATE_PENDING]
                if not discarded:
                    return []
                doc.entries = [e for e in doc.entries if e.state != KEY_STATE_PENDING]

            self._save_unlocked(doc)
            return discarded

    def confirm_backup(self, scope: VaultScope, key_id: str, backup_content: bytes | str) -> KeyVersionInfo:
        """Verify full ``CGS-VAULT-KEY-1`` backup content against ``key_id`` in ``scope`` and record confirmation."""
        target_kid = _validate_key_id(key_id)
        parsed_kid, parsed_mk = parse_key_file(backup_content)
        if not hmac.compare_digest(parsed_kid, target_kid):
            raise VaultBackupMismatchError("Submitted backup key_id does not match requested key_id")

        with self._scope_lock(scope, create_dirs=False):
            doc = self._load_unlocked(scope)
            entry = doc.find(target_kid)
            if entry is None:
                raise VaultKeyNotFoundError(f"Key {target_kid} not found in scope {scope.digest}")
            if not hmac.compare_digest(entry.raw_key, parsed_mk):
                raise VaultBackupMismatchError("Submitted backup key material does not match stored key")

            if entry.backup_confirmed_at is None:
                entry.backup_confirmed_at = _utcnow_iso()
                self._save_unlocked(doc)
            return entry.to_info()

    def import_key(
        self,
        scope: VaultScope,
        backup_content: bytes | str,
        *,
        allow_create: bool = True,
    ) -> ImportKeyResult:
        """Strictly validate and import a ``CGS-VAULT-KEY-1`` key file as ``decrypt_only``.

        Never automatically replaces ``active_key_id`` and never inherits backup confirmation
        from any other key version. Rejects fingerprint collisions with differing key material.
        """
        parsed_kid, parsed_mk = parse_key_file(backup_content)

        with self._scope_lock(scope, create_dirs=allow_create):
            doc = self._load_or_init_unlocked(scope, allow_create=allow_create)
            existing = doc.find(parsed_kid)
            if existing is not None:
                if not hmac.compare_digest(existing.raw_key, parsed_mk):
                    raise VaultKeyConflictError(
                        f"Key fingerprint {parsed_kid} already exists with different key material"
                    )
                return ImportKeyResult(key_info=existing.to_info(), already_existed=True)

            entry = _VaultEntry(
                key_id=parsed_kid,
                raw_key=parsed_mk,
                state=KEY_STATE_DECRYPT_ONLY,
                created_at=_utcnow_iso(),
                backup_confirmed_at=None,
            )
            doc.entries.append(entry)
            self._save_unlocked(doc)
            return ImportKeyResult(key_info=entry.to_info(), already_existed=False)

    def activate_key(self, scope: VaultScope, key_id: str) -> KeyVersionInfo:
        """Atomically activate a backup-confirmed key version, demoting any previous active key to ``decrypt_only``."""
        target_kid = _validate_key_id(key_id)
        with self._scope_lock(scope, create_dirs=False):
            doc = self._load_unlocked(scope)
            target = doc.find(target_kid)
            if target is None:
                raise VaultKeyNotFoundError(f"Key {target_kid} not found in scope {scope.digest}")
            if target.backup_confirmed_at is None:
                raise VaultBackupUnconfirmedError(
                    f"Key {target_kid} cannot be activated before its backup is confirmed"
                )
            if target.state == KEY_STATE_ACTIVE and doc.active_key_id == target_kid:
                return target.to_info()

            for entry in doc.entries:
                if entry.state == KEY_STATE_ACTIVE and not hmac.compare_digest(entry.key_id, target_kid):
                    entry.state = KEY_STATE_DECRYPT_ONLY
            target.state = KEY_STATE_ACTIVE
            doc.active_key_id = target_kid
            self._save_unlocked(doc)
            return target.to_info()

    @contextlib.contextmanager
    def _dual_scope_locks(
        self,
        src_scope: VaultScope,
        dst_scope: VaultScope,
        *,
        create_dst_dirs: bool,
    ) -> Iterator[None]:
        """Acquire two scope locks ordered strictly by ``scope.digest`` to prevent deadlocks (§3.1)."""
        if src_scope == dst_scope:
            raise ValueError("Source and target VaultScope must be distinct")
        ordered = sorted(
            [(src_scope, False), (dst_scope, create_dst_dirs)],
            key=lambda pair: pair[0].digest,
        )
        first_scope, first_create = ordered[0]
        second_scope, second_create = ordered[1]
        with self._scope_lock(first_scope, create_dirs=first_create):
            with self._scope_lock(second_scope, create_dirs=second_create):
                yield

    def inspect_scope_overlap(
        self,
        src_scope: VaultScope,
        dst_scope: VaultScope,
    ) -> dict[str, list[str]]:
        """Read-only comparison of overlapping key fingerprints between two scopes (§3.1).

        Never returns raw key material. Detects identical vs conflicting key bytes and
        any overlapping ``pending`` keys on the target scope.
        """
        with self._dual_scope_locks(src_scope, dst_scope, create_dst_dirs=False):
            try:
                src_doc = self._load_unlocked(src_scope)
            except VaultMissingError:
                src_doc = None
            try:
                dst_doc = self._load_unlocked(dst_scope)
            except VaultMissingError:
                dst_doc = None

            if src_doc is None or dst_doc is None:
                return {
                    "conflicting_key_ids": [],
                    "target_pending_overlap_key_ids": [],
                    "shared_identical_key_ids": [],
                }

            conflicting: list[str] = []
            target_pending: list[str] = []
            shared_identical: list[str] = []
            for s_entry in src_doc.entries:
                d_entry = dst_doc.find(s_entry.key_id)
                if d_entry is None:
                    continue
                if not hmac.compare_digest(s_entry.raw_key, d_entry.raw_key):
                    conflicting.append(s_entry.key_id)
                elif d_entry.state == KEY_STATE_PENDING:
                    target_pending.append(s_entry.key_id)
                else:
                    shared_identical.append(s_entry.key_id)
            return {
                "conflicting_key_ids": sorted(conflicting),
                "target_pending_overlap_key_ids": sorted(target_pending),
                "shared_identical_key_ids": sorted(shared_identical),
            }

    def copy_keys_as_decrypt_only(
        self,
        src_scope: VaultScope,
        dst_scope: VaultScope,
        key_ids: Iterable[str],
    ) -> dict[str, Any]:
        """Atomically copy specified usable keys from ``src_scope`` to ``dst_scope`` as ``decrypt_only`` (§3.1).

        Invariants:
        - Locks both scopes in deterministic ``scope.digest`` order and holds locks only for local disk I/O.
        - Never copies ``pending`` keys from source.
        - Newly imported keys in ``dst_scope`` are strictly ``decrypt_only`` with ``backup_confirmed_at=None``.
        - Identical keys already in ``dst_scope`` keep their existing ``state`` and ``backup_confirmed_at``
          untouched; ``pending`` target collisions raise ``VaultStateError``; differing key bytes raise
          ``VaultKeyConflictError``.
        - ``dst_scope.active_key_id`` is never overwritten or modified.
        """
        requested = sorted({_validate_key_id(kid) for kid in key_ids})
        if not requested:
            st = self.get_status(dst_scope)
            return {
                "imported_key_ids": [],
                "already_present_key_ids": [],
                "target_active_key_id": st.active_key_id,
                "target_key_ids": sorted(
                    k.key_id for k in st.keys if k.state in {KEY_STATE_ACTIVE, KEY_STATE_DECRYPT_ONLY}
                ),
            }

        with self._dual_scope_locks(src_scope, dst_scope, create_dst_dirs=True):
            src_doc = self._load_unlocked(src_scope)
            dst_doc = self._load_or_init_unlocked(dst_scope, allow_create=True)
            orig_active_kid = dst_doc.active_key_id

            # Fail closed if ANY overlapping key_id across the two vaults has conflicting key material.
            for s_entry in src_doc.entries:
                d_existing = dst_doc.find(s_entry.key_id)
                if d_existing is not None and not hmac.compare_digest(s_entry.raw_key, d_existing.raw_key):
                    raise VaultKeyConflictError(
                        f"Key fingerprint {s_entry.key_id} exists in both vaults with different key material"
                    )

            imported: list[str] = []
            already_present: list[str] = []

            for kid in requested:
                src_entry = src_doc.find(kid)
                if src_entry is None:
                    raise VaultKeyNotFoundError(f"Key {kid} not found in source scope {src_scope.digest}")
                if src_entry.state == KEY_STATE_PENDING:
                    raise VaultStateError(f"Source key {kid} is pending backup confirmation and cannot be exported")

                dst_entry = dst_doc.find(kid)
                if dst_entry is not None:
                    if not hmac.compare_digest(dst_entry.raw_key, src_entry.raw_key):
                        raise VaultKeyConflictError(
                            f"Key fingerprint {kid} already exists in target vault with different key material"
                        )
                    if dst_entry.state == KEY_STATE_PENDING:
                        raise VaultStateError(
                            f"Target vault has pending key {kid}; confirm or discard it before migration"
                        )
                    already_present.append(kid)
                    continue

                dst_doc.entries.append(
                    _VaultEntry(
                        key_id=kid,
                        raw_key=src_entry.raw_key,
                        state=KEY_STATE_DECRYPT_ONLY,
                        created_at=_utcnow_iso(),
                        backup_confirmed_at=None,
                    )
                )
                imported.append(kid)

            if imported:
                self._save_unlocked(dst_doc)

            verified_doc = self._load_unlocked(dst_scope)
            if verified_doc.active_key_id != orig_active_kid:
                raise VaultCorruptError("Target vault active_key_id unexpectedly changed during key import")
            for kid in requested:
                v_entry = verified_doc.find(kid)
                if v_entry is None or v_entry.state not in {KEY_STATE_ACTIVE, KEY_STATE_DECRYPT_ONLY}:
                    raise VaultCorruptError(f"Readback verification failed for imported key {kid}")

            return {
                "imported_key_ids": imported,
                "already_present_key_ids": already_present,
                "target_active_key_id": verified_doc.active_key_id,
                "target_key_ids": sorted(
                    e.key_id
                    for e in verified_doc.entries
                    if e.state in {KEY_STATE_ACTIVE, KEY_STATE_DECRYPT_ONLY}
                ),
            }
