"""Unified symmetric client-side encryption container (.cgsenc v1) for Google Drive.

Zero FastAPI / SQLAlchemy dependencies: relies only on Python standard library and
``cryptography`` (with ``PIL`` lazily imported when generating thumbnails).

Specification: ``docs/specs/DRIVE_CLIENT_SIDE_ENCRYPTION.md`` (§2.1, §2.3, §3, §4.1).
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import io
import json
import os
import re
import struct
import tempfile
import unicodedata
import uuid
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

# ---------------------------------------------------------------------------
# Protocol Constants (§2.1, §2.3, §3.1 - §3.4, §4.1)
# ---------------------------------------------------------------------------

MAGIC = b"CGSENC"
FORMAT_VERSION = 1
HEADER_STRUCT = struct.Struct(">6sHHI16s12s12sIIH")
HEADER_SIZE = HEADER_STRUCT.size  # 64 bytes
WRAPPED_FK_SIZE = 48  # 32B FK + 16B GCM tag
CHUNK_SIZE = 65_536
GCM_TAG_SIZE = 16
CIPHER_CHUNK_SIZE = CHUNK_SIZE + GCM_TAG_SIZE  # 65,552 bytes
NONCE_SIZE = 12
SALT_SIZE = 12
KEY_SIZE = 32
KEY_ID_SIZE = 16

FLAG_HAS_THUMB = 0x0001
ALLOWED_FLAGS_MASK = FLAG_HAS_THUMB

MIN_ENC_META_LEN = 17
MAX_ENC_META_LEN = 65_552  # 64 KiB + 16B tag
MIN_ENC_THUMB_LEN = 17
MAX_ENC_THUMB_LEN = 131_088  # 128 KiB + 16B tag
MAX_THUMB_PLAIN_BYTES = 131_072  # 128 KiB
THUMB_MAX_EDGE = 480
THUMB_QUALITY = 80
THUMB_MAX_PIXELS = 40_000_000
INITIAL_HEADER_READ_BYTES = 65_536

KEY_ID_DOMAIN = b"CGSENC/v1/key-id"
HKDF_INFO_WRAP = b"CGSENC/v1/wrap"
HKDF_INFO_META = b"CGSENC/v1/meta"
HKDF_INFO_THUMB = b"CGSENC/v1/thumb"
HKDF_INFO_CHUNK = b"CGSENC/v1/chunk"
ZERO_NONCE = b"\x00" * NONCE_SIZE

KEY_FILE_FORMAT = "CGS-VAULT-KEY-1"
DRIVE_ENCRYPTED_MIME = "application/octet-stream"
DRIVE_ENCRYPTED_EXT = ".cgsenc"
ALLOWED_APP_PROPERTIES = frozenset({"cgs_enc", "cgs_cat", "cgs_kid"})
LEGACY_X25519_SCHEME = "x25519-aes256gcm-v1"

CATEGORIES: tuple[str, ...] = ("output", "workflow", "archived", "warmup", "input", "user")
CATEGORY_SET = frozenset(CATEGORIES)

# Matching order per §2.1: specific directories first, remaining user/ last.
CATEGORY_PLAIN_ROOTS: dict[str, str] = {
    "output": "output",
    "workflow": "user/default/workflows",
    "archived": "workflows-archived",
    "warmup": "warmup",
    "input": "input",
    "user": "user",
}

CATEGORY_ENC_DIRS: dict[str, str] = {
    "output": "output/_enc",
    "workflow": "user/_enc_workflows",
    "archived": "workflows-archived/_enc",
    "warmup": "warmup/_enc",
    "input": "input/_enc",
    "user": "user/_enc",
}

RESERVED_ENC_NAMESPACES: tuple[str, ...] = tuple(CATEGORY_ENC_DIRS.values())

_HEX32_RE = re.compile(r"^[0-9a-f]{32}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_DRIVE_LETTER_RE = re.compile(r"^[A-Za-z]:")
_B64URL_UNPADDED_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_MIME_RE = re.compile(r"^[A-Za-z0-9!#$&^_.+-]+/[A-Za-z0-9!#$&^_.+-]+(?:\s*;[^\r\n\x00-\x1f\x7f]*)?$")
_RANGE_HEADER_RE = re.compile(r"^\s*bytes\s*=\s*(.+?)\s*$", re.IGNORECASE)
_SINGLE_RANGE_RE = re.compile(r"^(\d*)-(\d*)$")


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class DriveCryptoError(Exception):
    """Base error for .cgsenc container operations."""


class InvalidKeyError(DriveCryptoError):
    """Invalid raw key material or malformed CGS-VAULT-KEY-1 backup file."""


class MissingKeyError(DriveCryptoError):
    """Required key_id is not present in the provided keyring."""

    def __init__(self, key_id_hex: str, message: str | None = None) -> None:
        self.key_id_hex = key_id_hex
        super().__init__(message or f"Missing decryption key for key_id={key_id_hex}")


class UnsupportedVersionError(DriveCryptoError):
    """Container magic matches CGSENC, but version is unsupported."""

    def __init__(self, version: int) -> None:
        self.version = version
        super().__init__(f"Unsupported CGSENC container version: {version}")


class LegacyCiphertextError(DriveCryptoError):
    """Detected legacy X25519 experimental ciphertext; must be isolated."""


class FormatError(DriveCryptoError):
    """Malformed container header, framing, metadata JSON, path, or length."""


class AuthenticationError(DriveCryptoError):
    """AEAD authentication tag verification failed."""


class IntegrityError(DriveCryptoError):
    """Plaintext total length or SHA-256 verification failed."""


class SourceChangedError(DriveCryptoError):
    """Local source file changed between pass 1 and pass 2 of sealing."""


class RangeNotSatisfiableError(DriveCryptoError):
    """HTTP Range cannot be satisfied for the plaintext length (HTTP 416)."""

    def __init__(self, plain_size: int, message: str | None = None) -> None:
        self.plain_size = plain_size
        self.content_range = f"bytes */{plain_size}"
        super().__init__(message or f"Range not satisfiable for plain_size={plain_size}")


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ContainerHeader:
    version: int
    flags: int
    chunk_size: int
    key_id: bytes
    salt: bytes
    wrap_nonce: bytes
    enc_meta_len: int
    enc_thumb_len: int
    reserved: int
    raw_bytes: bytes

    @property
    def key_id_hex(self) -> str:
        return self.key_id.hex()

    @property
    def has_thumb(self) -> bool:
        return bool(self.flags & FLAG_HAS_THUMB)

    @property
    def meta_offset(self) -> int:
        return HEADER_SIZE + WRAPPED_FK_SIZE

    @property
    def thumb_offset(self) -> int:
        return self.meta_offset + self.enc_meta_len

    @property
    def data_offset(self) -> int:
        return self.thumb_offset + self.enc_thumb_len


@dataclass(frozen=True)
class ContainerMetadata:
    cat: str
    relpath: str
    plain_size: int
    plain_sha256: str
    mime: str
    raw: dict[str, Any]

    @property
    def filename(self) -> str:
        return self.relpath.rsplit("/", 1)[-1]

    @property
    def workspace_relpath(self) -> str:
        return to_workspace_relpath(self.cat, self.relpath)


@dataclass(frozen=True)
class OpenedContainer:
    header: ContainerHeader
    metadata: ContainerMetadata
    thumb_webp: bytes | None
    chunk_key: bytes
    expected_file_length: int
    chunk_count: int


@dataclass(frozen=True)
class ByteRange:
    start: int
    end: int

    @property
    def length(self) -> int:
        return self.end - self.start + 1


@dataclass(frozen=True)
class CipherRangePlan:
    plain_start: int
    plain_end: int
    first_chunk: int
    last_chunk: int
    cipher_start: int
    cipher_end: int
    first_chunk_trim_start: int
    last_chunk_trim_end: int

    @property
    def plain_length(self) -> int:
        return self.plain_end - self.plain_start + 1

    @property
    def cipher_length(self) -> int:
        return self.cipher_end - self.cipher_start + 1


@dataclass(frozen=True)
class SealedResult:
    header: ContainerHeader
    metadata: ContainerMetadata
    cipher_size: int
    cipher_sha256: str
    cipher_md5: str
    has_thumb: bool


@dataclass(frozen=True)
class CandidateInspection:
    status: str  # "plaintext" | "v1_candidate" | "legacy_x25519" | "unsupported_version" | "corrupt" | "property_conflict"
    is_encrypted_candidate: bool
    reason: str | None = None
    header: ContainerHeader | None = None


# ---------------------------------------------------------------------------
# Strict JSON Helpers (§3.3, §4.1)
# ---------------------------------------------------------------------------


def _no_duplicate_keys_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, val in pairs:
        if key in obj:
            raise FormatError(f"Duplicate JSON key: {key!r}")
        obj[key] = val
    return obj


def _reject_non_finite_constant(token: str) -> Any:
    raise FormatError(f"Non-finite JSON number not allowed: {token!r}")


def parse_strict_json_object(raw: bytes | str) -> dict[str, Any]:
    """Parse a strict UTF-8 JSON object rejecting BOM, duplicate keys, and NaN/Infinity."""
    if isinstance(raw, (bytes, bytearray, memoryview)):
        raw_bytes = bytes(raw)
        if raw_bytes.startswith(b"\xef\xbb\xbf"):
            raise FormatError("UTF-8 BOM is not allowed in strict JSON")
        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise FormatError("Invalid UTF-8 in JSON payload") from exc
    elif isinstance(raw, str):
        if raw.startswith("\ufeff"):
            raise FormatError("UTF-8 BOM is not allowed in strict JSON")
        text = raw
    else:
        raise FormatError("JSON input must be bytes or str")

    try:
        parsed = json.loads(
            text,
            object_pairs_hook=_no_duplicate_keys_hook,
            parse_constant=_reject_non_finite_constant,
        )
    except FormatError:
        raise
    except (ValueError, TypeError) as exc:
        raise FormatError(f"Invalid JSON payload: {exc}") from exc

    if not isinstance(parsed, dict):
        raise FormatError("JSON payload must be an object")
    return parsed


# ---------------------------------------------------------------------------
# Key Derivation & Key File Helpers (§3.1, §4.1)
# ---------------------------------------------------------------------------


def _validate_raw_key(key: bytes, *, label: str = "MK") -> bytes:
    if not isinstance(key, (bytes, bytearray, memoryview)):
        raise InvalidKeyError(f"{label} must be bytes")
    key_bytes = bytes(key)
    if len(key_bytes) != KEY_SIZE:
        raise InvalidKeyError(f"{label} must be exactly {KEY_SIZE} bytes, got {len(key_bytes)}")
    return key_bytes


def generate_master_key() -> bytes:
    """Generate a cryptographically random 32-byte master key."""
    return os.urandom(KEY_SIZE)


def compute_key_id(mk: bytes) -> bytes:
    """Return the 16-byte key_id = SHA256(b'CGSENC/v1/key-id' || MK)[:16]."""
    mk_bytes = _validate_raw_key(mk, label="MK")
    return hashlib.sha256(KEY_ID_DOMAIN + mk_bytes).digest()[:KEY_ID_SIZE]


def key_id_hex(mk: bytes) -> str:
    """Return the 32-character lowercase hex fingerprint for MK."""
    return compute_key_id(mk).hex()


def hkdf_sha256(ikm: bytes, salt: bytes, info: bytes, length: int = KEY_SIZE) -> bytes:
    """RFC 5869 HKDF-SHA256 with explicit Extract + Expand."""
    if len(salt) != SALT_SIZE:
        raise FormatError(f"salt must be {SALT_SIZE} bytes")
    return HKDF(
        algorithm=hashes.SHA256(),
        length=length,
        salt=salt,
        info=info,
    ).derive(ikm)


def encode_key_b64url(mk: bytes) -> str:
    """Encode a 32-byte key as unpadded Base64url."""
    mk_bytes = _validate_raw_key(mk, label="MK")
    return base64.urlsafe_b64encode(mk_bytes).decode("ascii").rstrip("=")


def decode_key_b64url(encoded: str) -> bytes:
    """Strictly decode an unpadded Base64url 32-byte key."""
    if not isinstance(encoded, str) or not encoded:
        raise InvalidKeyError("Key encoding must be a non-empty string")
    if "=" in encoded or not _B64URL_UNPADDED_RE.fullmatch(encoded):
        raise InvalidKeyError("Key must be unpadded Base64url")
    padded = encoded + ("=" * ((4 - len(encoded) % 4) % 4))
    try:
        raw = base64.urlsafe_b64decode(padded.encode("ascii"))
    except (ValueError, TypeError) as exc:
        raise InvalidKeyError("Invalid Base64url key encoding") from exc
    if len(raw) != KEY_SIZE:
        raise InvalidKeyError(f"Decoded key must be {KEY_SIZE} bytes, got {len(raw)}")
    # Reject non-canonical trailing bits.
    if encode_key_b64url(raw) != encoded:
        raise InvalidKeyError("Non-canonical Base64url key encoding")
    return raw


def format_key_file(mk: bytes) -> str:
    """Serialize a master key into the CGS-VAULT-KEY-1 JSON backup format (§4.1)."""
    mk_bytes = _validate_raw_key(mk, label="MK")
    payload = {
        "format": KEY_FILE_FORMAT,
        "key_id": compute_key_id(mk_bytes).hex(),
        "key": encode_key_b64url(mk_bytes),
    }
    return json.dumps(payload, separators=(",", ":"), ensure_ascii=False)


def parse_key_file(raw: bytes | str) -> tuple[str, bytes]:
    """Parse and validate a CGS-VAULT-KEY-1 backup file, returning (key_id_hex, mk)."""
    try:
        obj = parse_strict_json_object(raw)
    except FormatError as exc:
        raise InvalidKeyError(f"Invalid key file JSON: {exc}") from exc

    if obj.get("format") != KEY_FILE_FORMAT:
        raise InvalidKeyError(f"Unsupported key file format: {obj.get('format')!r}")
    declared_kid = obj.get("key_id")
    if not isinstance(declared_kid, str) or not _HEX32_RE.fullmatch(declared_kid):
        raise InvalidKeyError("Key file key_id must be 32 lowercase hex characters")
    encoded_key = obj.get("key")
    if not isinstance(encoded_key, str):
        raise InvalidKeyError("Key file missing key field")
    mk = decode_key_b64url(encoded_key)
    computed_kid = compute_key_id(mk).hex()
    if not hmac.compare_digest(computed_kid, declared_kid):
        raise InvalidKeyError("Key file key_id does not match key material")
    return computed_kid, mk


def _lookup_key(keyring: Mapping[bytes | str, bytes], key_id: bytes) -> bytes:
    kid_hex = key_id.hex()
    raw = keyring.get(key_id)
    if raw is None:
        raw = keyring.get(kid_hex)
    if raw is None:
        raise MissingKeyError(kid_hex)
    mk = _validate_raw_key(raw, label="MK")
    if not hmac.compare_digest(compute_key_id(mk), key_id):
        raise InvalidKeyError(f"Keyring entry for key_id={kid_hex} does not match its fingerprint")
    return mk


# ---------------------------------------------------------------------------
# Path Validation & Category Mapping (§2.1, §2.3, §3.3)
# ---------------------------------------------------------------------------


def validate_category(cat: str) -> str:
    if not isinstance(cat, str) or cat not in CATEGORY_SET:
        raise FormatError(f"Invalid category: {cat!r}")
    return cat


def _has_control_or_unsafe_chars(text: str) -> bool:
    for ch in text:
        code = ord(ch)
        if code < 0x20 or code == 0x7F or unicodedata.category(ch) == "Cc":
            return True
    return False


def validate_relpath(cat: str, relpath: str) -> str:
    """Validate a canonical relative POSIX path within the given category (§2.1, §3.3)."""
    validate_category(cat)
    if not isinstance(relpath, str) or not relpath:
        raise FormatError("relpath must be a non-empty string")
    if len(relpath.encode("utf-8")) > 4096:
        raise FormatError("relpath exceeds maximum length")
    if "\\" in relpath:
        raise FormatError("Backslashes are not allowed in relpath")
    if relpath.startswith("/") or relpath.endswith("/"):
        raise FormatError("relpath must be relative without leading or trailing slash")
    if _has_control_or_unsafe_chars(relpath):
        raise FormatError("Control characters are not allowed in relpath")
    if _DRIVE_LETTER_RE.match(relpath):
        raise FormatError("Drive prefixes are not allowed in relpath")

    segments = relpath.split("/")
    for seg in segments:
        if not seg or seg in {".", ".."}:
            raise FormatError(f"Illegal path segment {seg!r} in relpath")
        if len(seg.encode("utf-8")) > 255:
            raise FormatError("Path segment exceeds 255 UTF-8 bytes")

    first = segments[0]
    # Prevent occupying managed encrypted namespaces or crossing category roots.
    if cat in {"output", "archived", "warmup", "input"} and first == "_enc":
        raise FormatError(f"relpath {relpath!r} occupies reserved managed directory '{cat}/_enc'")
    if cat == "user":
        if first in {"_enc", "_enc_workflows"}:
            raise FormatError(f"relpath {relpath!r} occupies reserved managed directory 'user/{first}'")
        if len(segments) >= 2 and segments[0] == "default" and segments[1] == "workflows":
            raise FormatError("relpath under 'user/default/workflows' must use category 'workflow'")
    return relpath


def to_workspace_relpath(cat: str, relpath: str) -> str:
    """Join category plain root with validated category-relative POSIX path."""
    validate_relpath(cat, relpath)
    return f"{CATEGORY_PLAIN_ROOTS[cat]}/{relpath}"


def classify_workspace_path(workspace_relpath: str) -> tuple[str, str]:
    """Classify a workspace-relative POSIX path into (cat, cat_relpath) per §2.1 priority."""
    if not isinstance(workspace_relpath, str) or not workspace_relpath:
        raise FormatError("workspace_relpath must be non-empty")
    if "\\" in workspace_relpath or workspace_relpath.startswith("/") or workspace_relpath.endswith("/"):
        raise FormatError("workspace_relpath must be a canonical relative POSIX path")
    if _has_control_or_unsafe_chars(workspace_relpath) or _DRIVE_LETTER_RE.match(workspace_relpath):
        raise FormatError("workspace_relpath contains forbidden characters or drive prefix")
    for reserved in RESERVED_ENC_NAMESPACES:
        if workspace_relpath == reserved or workspace_relpath.startswith(reserved + "/"):
            raise FormatError(f"Path occupies reserved managed namespace: {reserved}")

    # Priority order: dedicated directories first, remaining user/ last.
    order = ("output", "workflow", "archived", "warmup", "input", "user")
    for cat in order:
        root = CATEGORY_PLAIN_ROOTS[cat]
        prefix = root + "/"
        if workspace_relpath.startswith(prefix):
            sub = workspace_relpath[len(prefix) :]
            validate_relpath(cat, sub)
            return cat, sub
    raise FormatError(f"Path is outside managed categories: {workspace_relpath!r}")


def canonical_collision_key(relpath: str) -> str:
    """Return a normalized key (NFC + casefold) for detecting case & Unicode path collisions."""
    return unicodedata.normalize("NFC", relpath).casefold()


def safe_join_under_root(root_dir: Path | str, relpath: str, *, cat: str | None = None) -> Path:
    """Safely join a validated POSIX relpath under root_dir, rejecting symlinks and escapes."""
    if cat is not None:
        validate_relpath(cat, relpath)
    else:
        if not isinstance(relpath, str) or not relpath:
            raise FormatError("relpath must be non-empty")
        if "\\" in relpath or relpath.startswith("/") or relpath.endswith("/"):
            raise FormatError("Invalid relative POSIX path")
        if _has_control_or_unsafe_chars(relpath) or _DRIVE_LETTER_RE.match(relpath):
            raise FormatError("Unsafe characters in relpath")
        for seg in relpath.split("/"):
            if not seg or seg in {".", ".."}:
                raise FormatError(f"Illegal path segment: {seg!r}")

    root = Path(root_dir)
    if root.exists() and root.is_symlink():
        raise FormatError("Root directory cannot be a symlink")
    root_resolved = root.resolve()

    cur = root
    for seg in relpath.split("/"):
        cur = cur / seg
        if cur.is_symlink():
            raise FormatError(f"Symlink encountered in path: {cur}")

    target_resolved = cur.resolve()
    try:
        target_resolved.relative_to(root_resolved)
    except ValueError as exc:
        raise FormatError("Target path escapes root directory") from exc
    if target_resolved == root_resolved:
        raise FormatError("Target path cannot equal root directory")
    return cur


# ---------------------------------------------------------------------------
# Metadata Validation & Encoding (§3.3)
# ---------------------------------------------------------------------------


def validate_metadata(meta: Mapping[str, Any]) -> ContainerMetadata:
    """Validate metadata fields per §3.3 and return a typed ContainerMetadata."""
    if not isinstance(meta, Mapping):
        raise FormatError("Metadata must be a JSON object")

    cat = validate_category(meta.get("cat"))  # type: ignore[arg-type]
    relpath = validate_relpath(cat, meta.get("relpath"))  # type: ignore[arg-type]

    plain_size = meta.get("plain_size")
    if isinstance(plain_size, bool) or not isinstance(plain_size, int) or not (0 <= plain_size <= (1 << 62)):
        raise FormatError("Metadata plain_size must be a valid non-negative integer")

    plain_sha256 = meta.get("plain_sha256")
    if not isinstance(plain_sha256, str) or not _HEX64_RE.fullmatch(plain_sha256):
        raise FormatError("Metadata plain_sha256 must be 64 lowercase hex characters")

    mime = meta.get("mime")
    if not isinstance(mime, str) or not mime or len(mime) > 255 or not _MIME_RE.fullmatch(mime):
        raise FormatError(f"Metadata mime is invalid: {mime!r}")

    for int_field in ("width", "height", "duration_ms"):
        if int_field in meta and meta[int_field] is not None:
            val = meta[int_field]
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise FormatError(f"Metadata {int_field} must be a non-negative integer")

    for str_field in ("created_at", "modified_at"):
        if str_field in meta and meta[str_field] is not None:
            val = meta[str_field]
            if not isinstance(val, str) or _has_control_or_unsafe_chars(val):
                raise FormatError(f"Metadata {str_field} must be a safe string")

    return ContainerMetadata(
        cat=cat,
        relpath=relpath,
        plain_size=plain_size,
        plain_sha256=plain_sha256,
        mime=mime,
        raw=dict(meta),
    )


def encode_metadata(meta: Mapping[str, Any]) -> bytes:
    """Validate and serialize metadata to compact UTF-8 JSON (no trailing newline)."""
    validate_metadata(meta)
    try:
        encoded = json.dumps(
            meta,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise FormatError(f"Failed to serialize metadata JSON: {exc}") from exc
    if len(encoded) + GCM_TAG_SIZE < MIN_ENC_META_LEN or len(encoded) + GCM_TAG_SIZE > MAX_ENC_META_LEN:
        raise FormatError(f"Encrypted metadata length out of bounds: {len(encoded) + GCM_TAG_SIZE}")
    return encoded


def decode_metadata(raw_json_bytes: bytes) -> ContainerMetadata:
    """Strictly parse and validate decrypted metadata bytes."""
    parsed = parse_strict_json_object(raw_json_bytes)
    return validate_metadata(parsed)


# ---------------------------------------------------------------------------
# Fixed Header & Offset Math (§3.2, §3.4)
# ---------------------------------------------------------------------------


def chunk_count_for_size(plain_size: int) -> int:
    """Return N = max(1, ceil(plain_size / 65536))."""
    if isinstance(plain_size, bool) or not isinstance(plain_size, int) or plain_size < 0:
        raise FormatError("plain_size must be a non-negative integer")
    if plain_size == 0:
        return 1
    return (plain_size + CHUNK_SIZE - 1) // CHUNK_SIZE


def expected_file_length(header: ContainerHeader, plain_size: int) -> int:
    """Return exact expected total file length L = D + plain_size + 16 * N."""
    n = chunk_count_for_size(plain_size)
    return header.data_offset + plain_size + GCM_TAG_SIZE * n


def pack_header(
    *,
    key_id: bytes,
    salt: bytes,
    wrap_nonce: bytes,
    enc_meta_len: int,
    enc_thumb_len: int,
    has_thumb: bool,
) -> ContainerHeader:
    """Validate fields and pack the 64-byte big-endian fixed header P."""
    if len(key_id) != KEY_ID_SIZE:
        raise FormatError("key_id must be 16 bytes")
    if len(salt) != SALT_SIZE:
        raise FormatError("salt must be 12 bytes")
    if len(wrap_nonce) != NONCE_SIZE:
        raise FormatError("wrap_nonce must be 12 bytes")
    if not (MIN_ENC_META_LEN <= enc_meta_len <= MAX_ENC_META_LEN):
        raise FormatError(f"enc_meta_len out of range: {enc_meta_len}")
    if has_thumb:
        if not (MIN_ENC_THUMB_LEN <= enc_thumb_len <= MAX_ENC_THUMB_LEN):
            raise FormatError(f"enc_thumb_len out of range for flagged thumbnail: {enc_thumb_len}")
        flags = FLAG_HAS_THUMB
    else:
        if enc_thumb_len != 0:
            raise FormatError("enc_thumb_len must be 0 when FLAG_HAS_THUMB is unset")
        flags = 0

    raw = HEADER_STRUCT.pack(
        MAGIC,
        FORMAT_VERSION,
        flags,
        CHUNK_SIZE,
        key_id,
        salt,
        wrap_nonce,
        enc_meta_len,
        enc_thumb_len,
        0,
    )
    return ContainerHeader(
        version=FORMAT_VERSION,
        flags=flags,
        chunk_size=CHUNK_SIZE,
        key_id=key_id,
        salt=salt,
        wrap_nonce=wrap_nonce,
        enc_meta_len=enc_meta_len,
        enc_thumb_len=enc_thumb_len,
        reserved=0,
        raw_bytes=raw,
    )


def _looks_like_legacy_x25519(prefix: bytes) -> bool:
    head = prefix[:512]
    return LEGACY_X25519_SCHEME.encode("ascii") in head


def parse_header(prefix_bytes: bytes) -> ContainerHeader:
    """Parse and strictly validate the 64-byte fixed header P."""
    if not isinstance(prefix_bytes, (bytes, bytearray, memoryview)):
        raise FormatError("Header input must be bytes")
    raw = bytes(prefix_bytes[:HEADER_SIZE])
    if len(raw) < HEADER_SIZE:
        if _looks_like_legacy_x25519(bytes(prefix_bytes)):
            raise LegacyCiphertextError("Detected legacy x25519-aes256gcm-v1 object")
        raise FormatError(f"Truncated header: expected {HEADER_SIZE} bytes, got {len(raw)}")

    magic, version, flags, chunk_size, key_id, salt, wrap_nonce, enc_meta_len, enc_thumb_len, reserved = (
        HEADER_STRUCT.unpack(raw)
    )
    if magic != MAGIC:
        if _looks_like_legacy_x25519(bytes(prefix_bytes)):
            raise LegacyCiphertextError("Detected legacy x25519-aes256gcm-v1 object")
        raise FormatError(f"Invalid container magic: {magic!r}")
    if version != FORMAT_VERSION:
        raise UnsupportedVersionError(version)
    if flags & ~ALLOWED_FLAGS_MASK:
        raise FormatError(f"Unsupported header flags: 0x{flags:04x}")
    if chunk_size != CHUNK_SIZE:
        raise FormatError(f"Unsupported chunk_size: {chunk_size}")
    if reserved != 0:
        raise FormatError(f"Non-zero reserved header field: {reserved}")
    if not (MIN_ENC_META_LEN <= enc_meta_len <= MAX_ENC_META_LEN):
        raise FormatError(f"enc_meta_len out of range: {enc_meta_len}")

    has_thumb = bool(flags & FLAG_HAS_THUMB)
    if has_thumb:
        if not (MIN_ENC_THUMB_LEN <= enc_thumb_len <= MAX_ENC_THUMB_LEN):
            raise FormatError(f"enc_thumb_len out of range: {enc_thumb_len}")
    else:
        if enc_thumb_len != 0:
            raise FormatError(f"enc_thumb_len must be 0 when thumbnail flag is 0, got {enc_thumb_len}")

    return ContainerHeader(
        version=version,
        flags=flags,
        chunk_size=chunk_size,
        key_id=key_id,
        salt=salt,
        wrap_nonce=wrap_nonce,
        enc_meta_len=enc_meta_len,
        enc_thumb_len=enc_thumb_len,
        reserved=reserved,
        raw_bytes=raw,
    )


# ---------------------------------------------------------------------------
# Chunk AAD / Nonce & Open Header (§3.2, §3.4)
# ---------------------------------------------------------------------------


def _chunk_nonce_and_aad(header_raw: bytes, index: int, is_final: bool) -> tuple[bytes, bytes]:
    final_flag = 1 if is_final else 0
    nonce = struct.pack(">QI", index, final_flag)
    aad = header_raw + b"chk" + struct.pack(">QB", index, final_flag)
    return nonce, aad


def open_header(
    prefix_bytes: bytes,
    keyring: Mapping[bytes | str, bytes],
    *,
    total_file_size: int | None = None,
) -> OpenedContainer:
    """Authenticate header P, wrapped FK (W), metadata (M), and optional thumbnail (T)."""
    header = parse_header(prefix_bytes)
    if total_file_size is not None and total_file_size < header.data_offset + GCM_TAG_SIZE:
        raise FormatError(
            f"File too short ({total_file_size}B) for header offset ({header.data_offset}B) + minimum tail tag"
        )
    if len(prefix_bytes) < header.data_offset:
        raise FormatError(
            f"Insufficient prefix bytes: need {header.data_offset}, got {len(prefix_bytes)}"
        )

    mk = _lookup_key(keyring, header.key_id)
    wrap_key = hkdf_sha256(mk, header.salt, HKDF_INFO_WRAP)

    w_bytes = bytes(prefix_bytes[HEADER_SIZE : header.meta_offset])
    m_bytes = bytes(prefix_bytes[header.meta_offset : header.thumb_offset])
    t_bytes = bytes(prefix_bytes[header.thumb_offset : header.data_offset])

    try:
        fk = AESGCM(wrap_key).decrypt(header.wrap_nonce, w_bytes, header.raw_bytes)
    except InvalidTag as exc:
        raise AuthenticationError("Failed to unwrap file key (W tag mismatch)") from exc
    if len(fk) != KEY_SIZE:
        raise FormatError("Unwrapped file key has invalid length")

    meta_key = hkdf_sha256(fk, header.salt, HKDF_INFO_META)
    thumb_key = hkdf_sha256(fk, header.salt, HKDF_INFO_THUMB)
    chunk_key = hkdf_sha256(fk, header.salt, HKDF_INFO_CHUNK)

    try:
        meta_plain = AESGCM(meta_key).decrypt(ZERO_NONCE, m_bytes, header.raw_bytes + b"meta")
    except InvalidTag as exc:
        raise AuthenticationError("Metadata authentication failed (M tag mismatch)") from exc
    metadata = decode_metadata(meta_plain)

    thumb_webp: bytes | None = None
    if header.has_thumb:
        try:
            thumb_webp = AESGCM(thumb_key).decrypt(ZERO_NONCE, t_bytes, header.raw_bytes + b"thmb")
        except InvalidTag as exc:
            raise AuthenticationError("Thumbnail authentication failed (T tag mismatch)") from exc
        if len(thumb_webp) > MAX_THUMB_PLAIN_BYTES:
            raise FormatError(f"Decrypted thumbnail exceeds 128 KiB limit: {len(thumb_webp)}")

    exp_len = expected_file_length(header, metadata.plain_size)
    if total_file_size is not None and total_file_size != exp_len:
        raise FormatError(
            f"Container size mismatch: actual={total_file_size}, expected={exp_len}"
        )

    return OpenedContainer(
        header=header,
        metadata=metadata,
        thumb_webp=thumb_webp,
        chunk_key=chunk_key,
        expected_file_length=exp_len,
        chunk_count=chunk_count_for_size(metadata.plain_size),
    )


# ---------------------------------------------------------------------------
# Thumbnail Generation (§3.3)
# ---------------------------------------------------------------------------


def generate_webp_thumbnail(
    source: bytes | Path | str,
    *,
    max_edge: int = THUMB_MAX_EDGE,
    quality: int = THUMB_QUALITY,
    max_bytes: int = MAX_THUMB_PLAIN_BYTES,
    max_pixels: int = THUMB_MAX_PIXELS,
) -> bytes | None:
    """Generate a bounded WebP thumbnail (<=128 KiB) via lazy Pillow import.

    Degrades quality or shrinks dimensions if needed; returns ``None`` if the
    image exceeds pixel limits, fails to decode, or still exceeds ``max_bytes``.
    """
    try:
        from PIL import Image, ImageOps
    except ImportError:
        return None

    try:
        if isinstance(source, (bytes, bytearray, memoryview)):
            ctx = Image.open(io.BytesIO(bytes(source)))
        else:
            ctx = Image.open(source)
        with ctx as img:
            w, h = img.size
            if w <= 0 or h <= 0 or (w * h) > max_pixels:
                return None
            img = ImageOps.exif_transpose(img)
            if img.mode not in {"RGB", "RGBA"}:
                img = img.convert("RGBA" if "A" in img.getbands() else "RGB")

            edges = [max_edge, min(max_edge, 360), min(max_edge, 240)]
            seen_edges: list[int] = []
            for edge in edges:
                if edge > 0 and edge not in seen_edges:
                    seen_edges.append(edge)

            for edge_idx, edge in enumerate(seen_edges):
                resized = img.copy()
                resized.thumbnail((edge, edge), Image.Resampling.LANCZOS)
                qualities = [quality, 65, 50, 35, 25] if edge_idx == 0 else [60, 40, 25]
                for q in qualities:
                    buf = io.BytesIO()
                    resized.save(buf, format="WEBP", quality=q, method=4)
                    data = buf.getvalue()
                    if 0 < len(data) <= max_bytes:
                        return data
    except Exception:
        return None
    return None


# ---------------------------------------------------------------------------
# Encryption / Sealing (§3.1 - §3.3, §3.5)
# ---------------------------------------------------------------------------


def _seal_header_section(
    *,
    mk: bytes,
    meta_dict: Mapping[str, Any],
    thumb_webp: bytes | None,
    fk: bytes | None = None,
    salt: bytes | None = None,
    wrap_nonce: bytes | None = None,
) -> tuple[ContainerHeader, bytes, bytes, bytes, bytes, bytes]:
    mk_bytes = _validate_raw_key(mk, label="MK")
    fk_bytes = _validate_raw_key(fk, label="FK") if fk is not None else os.urandom(KEY_SIZE)
    salt_bytes = bytes(salt) if salt is not None else os.urandom(SALT_SIZE)
    wrap_nonce_bytes = bytes(wrap_nonce) if wrap_nonce is not None else os.urandom(NONCE_SIZE)

    if len(salt_bytes) != SALT_SIZE:
        raise FormatError(f"salt must be {SALT_SIZE} bytes")
    if len(wrap_nonce_bytes) != NONCE_SIZE:
        raise FormatError(f"wrap_nonce must be {NONCE_SIZE} bytes")

    meta_bytes = encode_metadata(meta_dict)
    enc_meta_len = len(meta_bytes) + GCM_TAG_SIZE

    has_thumb = thumb_webp is not None
    if has_thumb:
        if not isinstance(thumb_webp, (bytes, bytearray, memoryview)) or len(thumb_webp) == 0:
            raise FormatError("thumb_webp must be non-empty bytes when provided")
        thumb_plain = bytes(thumb_webp)
        if len(thumb_plain) > MAX_THUMB_PLAIN_BYTES:
            raise FormatError(f"thumb_webp exceeds {MAX_THUMB_PLAIN_BYTES} bytes")
        enc_thumb_len = len(thumb_plain) + GCM_TAG_SIZE
    else:
        thumb_plain = b""
        enc_thumb_len = 0

    key_id = compute_key_id(mk_bytes)
    header = pack_header(
        key_id=key_id,
        salt=salt_bytes,
        wrap_nonce=wrap_nonce_bytes,
        enc_meta_len=enc_meta_len,
        enc_thumb_len=enc_thumb_len,
        has_thumb=has_thumb,
    )

    wrap_key = hkdf_sha256(mk_bytes, salt_bytes, HKDF_INFO_WRAP)
    meta_key = hkdf_sha256(fk_bytes, salt_bytes, HKDF_INFO_META)
    thumb_key = hkdf_sha256(fk_bytes, salt_bytes, HKDF_INFO_THUMB)
    chunk_key = hkdf_sha256(fk_bytes, salt_bytes, HKDF_INFO_CHUNK)

    w_bytes = AESGCM(wrap_key).encrypt(wrap_nonce_bytes, fk_bytes, header.raw_bytes)
    m_bytes = AESGCM(meta_key).encrypt(ZERO_NONCE, meta_bytes, header.raw_bytes + b"meta")
    t_bytes = (
        AESGCM(thumb_key).encrypt(ZERO_NONCE, thumb_plain, header.raw_bytes + b"thmb")
        if has_thumb
        else b""
    )
    return header, w_bytes, m_bytes, t_bytes, chunk_key, meta_bytes


def encrypt_bytes(
    plaintext: bytes,
    *,
    mk: bytes,
    cat: str,
    relpath: str,
    mime: str,
    thumb_webp: bytes | None = None,
    extra_meta: Mapping[str, Any] | None = None,
    _fk: bytes | None = None,
    _salt: bytes | None = None,
    _wrap_nonce: bytes | None = None,
) -> bytes:
    """Encrypt an in-memory byte payload into a complete .cgsenc v1 container.

    ``_fk``, ``_salt``, and ``_wrap_nonce`` are reserved strictly for deterministic
    test vectors (§3.5); production callers must leave them as ``None``.
    """
    if not isinstance(plaintext, (bytes, bytearray, memoryview)):
        raise FormatError("plaintext must be bytes")
    data = bytes(plaintext)
    plain_size = len(data)
    plain_sha256 = hashlib.sha256(data).hexdigest()

    meta_dict: dict[str, Any] = {
        "cat": cat,
        "relpath": relpath,
        "plain_size": plain_size,
        "plain_sha256": plain_sha256,
        "mime": mime,
    }
    if extra_meta:
        for k, v in extra_meta.items():
            if k not in meta_dict:
                meta_dict[k] = v

    header, w_bytes, m_bytes, t_bytes, chunk_key, _ = _seal_header_section(
        mk=mk,
        meta_dict=meta_dict,
        thumb_webp=thumb_webp,
        fk=_fk,
        salt=_salt,
        wrap_nonce=_wrap_nonce,
    )

    out = bytearray()
    out.extend(header.raw_bytes)
    out.extend(w_bytes)
    out.extend(m_bytes)
    out.extend(t_bytes)

    aead = AESGCM(chunk_key)
    n = chunk_count_for_size(plain_size)
    for i in range(n):
        start = i * CHUNK_SIZE
        chunk = data[start : start + CHUNK_SIZE]
        nonce, aad = _chunk_nonce_and_aad(header.raw_bytes, i, is_final=(i == n - 1))
        out.extend(aead.encrypt(nonce, chunk, aad))
    return bytes(out)


def _write_sealed_from_stable_file(
    src_path: Path,
    dst_path: Path,
    *,
    mk: bytes,
    cat: str,
    relpath: str,
    mime: str,
    plain_size: int,
    plain_sha256: str,
    thumb_webp: bytes | None,
    extra_meta: Mapping[str, Any] | None,
    expected_stat: os.stat_result | None,
) -> SealedResult:
    meta_dict: dict[str, Any] = {
        "cat": cat,
        "relpath": relpath,
        "plain_size": plain_size,
        "plain_sha256": plain_sha256,
        "mime": mime,
    }
    if extra_meta:
        for k, v in extra_meta.items():
            if k not in meta_dict:
                meta_dict[k] = v
    metadata = validate_metadata(meta_dict)

    header, w_bytes, m_bytes, t_bytes, chunk_key, _ = _seal_header_section(
        mk=mk,
        meta_dict=meta_dict,
        thumb_webp=thumb_webp,
    )

    if dst_path.is_symlink():
        raise FormatError("Refusing to seal into destination symlink")
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".cgsenc-seal-", dir=str(dst_path.parent))
    tmp_path = Path(tmp_name)
    try:
        os.chmod(tmp_path, 0o600)
        cipher_sha = hashlib.sha256()
        cipher_md5 = hashlib.md5()
        cipher_size = 0

        def _write_out(fh: BinaryIO, block: bytes) -> None:
            nonlocal cipher_size
            fh.write(block)
            cipher_sha.update(block)
            cipher_md5.update(block)
            cipher_size += len(block)

        aead = AESGCM(chunk_key)
        n = chunk_count_for_size(plain_size)

        with os.fdopen(fd, "wb") as out_fh:
            fd = -1  # ownership transferred to out_fh
            _write_out(out_fh, header.raw_bytes)
            _write_out(out_fh, w_bytes)
            _write_out(out_fh, m_bytes)
            if t_bytes:
                _write_out(out_fh, t_bytes)

            pass2_sha = hashlib.sha256()
            pass2_read = 0
            with src_path.open("rb") as in_fh:
                if plain_size == 0:
                    extra = in_fh.read(1)
                    if extra:
                        raise SourceChangedError("Source file grew after pass 1")
                    nonce, aad = _chunk_nonce_and_aad(header.raw_bytes, 0, is_final=True)
                    _write_out(out_fh, aead.encrypt(nonce, b"", aad))
                else:
                    for i in range(n):
                        want = min(CHUNK_SIZE, plain_size - pass2_read)
                        buf = bytearray()
                        while len(buf) < want:
                            piece = in_fh.read(want - len(buf))
                            if not piece:
                                raise SourceChangedError("Source file shrank during pass 2")
                            buf.extend(piece)
                        chunk = bytes(buf)
                        pass2_sha.update(chunk)
                        pass2_read += len(chunk)
                        nonce, aad = _chunk_nonce_and_aad(header.raw_bytes, i, is_final=(i == n - 1))
                        _write_out(out_fh, aead.encrypt(nonce, chunk, aad))
                    # Ensure file did not grow past plain_size.
                    if in_fh.read(1):
                        raise SourceChangedError("Source file grew during pass 2")

            if pass2_read != plain_size or pass2_sha.hexdigest() != plain_sha256:
                raise SourceChangedError("Source file content changed between pass 1 and pass 2")
            if expected_stat is not None:
                st2 = src_path.stat()
                if st2.st_size != expected_stat.st_size or st2.st_mtime_ns != expected_stat.st_mtime_ns:
                    raise SourceChangedError("Source file stat changed during sealing")

            out_fh.flush()
            os.fsync(out_fh.fileno())

        os.replace(tmp_path, dst_path)
        return SealedResult(
            header=header,
            metadata=metadata,
            cipher_size=cipher_size,
            cipher_sha256=cipher_sha.hexdigest(),
            cipher_md5=cipher_md5.hexdigest(),
            has_thumb=header.has_thumb,
        )
    except Exception:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def encrypt_file(
    src_path: Path | str,
    dst_path: Path | str,
    *,
    mk: bytes,
    cat: str,
    relpath: str,
    mime: str,
    thumb_webp: bytes | None = None,
    auto_thumbnail: bool = False,
    extra_meta: Mapping[str, Any] | None = None,
) -> SealedResult:
    """Two-pass streaming local file sealing with source-change detection (§3.3)."""
    src = Path(src_path)
    dst = Path(dst_path)
    validate_relpath(cat, relpath)

    st1 = src.stat()
    pass1_sha = hashlib.sha256()
    plain_size = 0
    with src.open("rb") as fh:
        while True:
            block = fh.read(CHUNK_SIZE)
            if not block:
                break
            pass1_sha.update(block)
            plain_size += len(block)
    plain_sha256 = pass1_sha.hexdigest()

    resolved_thumb = thumb_webp
    if resolved_thumb is None and auto_thumbnail and cat != "workflow" and mime.startswith("image/"):
        resolved_thumb = generate_webp_thumbnail(src)

    return _write_sealed_from_stable_file(
        src,
        dst,
        mk=mk,
        cat=cat,
        relpath=relpath,
        mime=mime,
        plain_size=plain_size,
        plain_sha256=plain_sha256,
        thumb_webp=resolved_thumb,
        extra_meta=extra_meta,
        expected_stat=st1,
    )


def encrypt_stream(
    src_stream: BinaryIO,
    dst_path: Path | str,
    *,
    mk: bytes,
    cat: str,
    relpath: str,
    mime: str,
    thumb_webp: bytes | None = None,
    auto_thumbnail: bool = False,
    extra_meta: Mapping[str, Any] | None = None,
    temp_dir: Path | str | None = None,
) -> SealedResult:
    """Seal a non-seekable input stream via a restricted temporary snapshot (§3.3)."""
    dst = Path(dst_path)
    validate_relpath(cat, relpath)
    snap_parent = Path(temp_dir) if temp_dir is not None else dst.parent
    snap_parent.mkdir(parents=True, exist_ok=True)
    fd, snap_name = tempfile.mkstemp(prefix=".cgsenc-snap-", dir=str(snap_parent))
    snap_path = Path(snap_name)
    try:
        os.chmod(snap_path, 0o600)
        sha = hashlib.sha256()
        plain_size = 0
        with os.fdopen(fd, "wb") as snap_fh:
            fd = -1
            while True:
                block = src_stream.read(CHUNK_SIZE)
                if not block:
                    break
                snap_fh.write(block)
                sha.update(block)
                plain_size += len(block)
            snap_fh.flush()

        resolved_thumb = thumb_webp
        if resolved_thumb is None and auto_thumbnail and cat != "workflow" and mime.startswith("image/"):
            resolved_thumb = generate_webp_thumbnail(snap_path)

        return _write_sealed_from_stable_file(
            snap_path,
            dst,
            mk=mk,
            cat=cat,
            relpath=relpath,
            mime=mime,
            plain_size=plain_size,
            plain_sha256=sha.hexdigest(),
            thumb_webp=resolved_thumb,
            extra_meta=extra_meta,
            expected_stat=None,
        )
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            snap_path.unlink(missing_ok=True)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Full Streaming Decryption & Verification (§3.2, §3.4)
# ---------------------------------------------------------------------------


def _read_exact(stream: BinaryIO, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        piece = stream.read(n - len(buf))
        if not piece:
            break
        buf.extend(piece)
    return bytes(buf)


def open_stream_header(
    src_stream: BinaryIO,
    keyring: Mapping[bytes | str, bytes],
    *,
    total_file_size: int | None = None,
) -> OpenedContainer:
    """Read and authenticate header + W + M + T from the start of a stream."""
    raw_header = _read_exact(src_stream, HEADER_SIZE)
    header = parse_header(raw_header)
    rem_len = header.data_offset - HEADER_SIZE
    rem_bytes = _read_exact(src_stream, rem_len)
    if len(rem_bytes) != rem_len:
        raise FormatError(f"Truncated container header payload: expected {rem_len}, got {len(rem_bytes)}")
    return open_header(raw_header + rem_bytes, keyring, total_file_size=total_file_size)


def iter_decrypt_chunks(src_stream: BinaryIO, opened: OpenedContainer) -> Iterator[bytes]:
    """Stream-decrypt chunks 0..N-1 positioned at ``opened.header.data_offset``.

    Each chunk is authenticated BEFORE its plaintext bytes are yielded.
    Verifies exact chunk lengths, absence of trailing bytes, total plain_size,
    and full plaintext SHA-256 before returning normally.
    """
    aead = AESGCM(opened.chunk_key)
    meta = opened.metadata
    header_raw = opened.header.raw_bytes
    n = opened.chunk_count
    plain_size = meta.plain_size
    running_sha = hashlib.sha256()
    total_plain = 0

    for i in range(n):
        is_final = i == n - 1
        if plain_size == 0:
            expected_plain_len = 0
        elif not is_final:
            expected_plain_len = CHUNK_SIZE
        else:
            rem = plain_size % CHUNK_SIZE
            expected_plain_len = CHUNK_SIZE if rem == 0 else rem

        expected_cipher_len = expected_plain_len + GCM_TAG_SIZE
        cipher_chunk = _read_exact(src_stream, expected_cipher_len)
        if len(cipher_chunk) != expected_cipher_len:
            raise FormatError(
                f"Truncated chunk {i}: expected {expected_cipher_len} bytes, got {len(cipher_chunk)}"
            )
        nonce, aad = _chunk_nonce_and_aad(header_raw, i, is_final=is_final)
        try:
            plain_chunk = aead.decrypt(nonce, cipher_chunk, aad)
        except InvalidTag as exc:
            raise AuthenticationError(f"Chunk {i} authentication failed") from exc
        if len(plain_chunk) != expected_plain_len:
            raise IntegrityError(
                f"Chunk {i} plaintext length mismatch: expected {expected_plain_len}, got {len(plain_chunk)}"
            )
        running_sha.update(plain_chunk)
        total_plain += len(plain_chunk)
        if plain_chunk:
            yield plain_chunk

    # Reject any trailing bytes beyond chunk N-1.
    if src_stream.read(1):
        raise FormatError("Unexpected trailing data after final chunk")

    if total_plain != plain_size:
        raise IntegrityError(f"Plaintext size mismatch: expected {plain_size}, got {total_plain}")
    actual_sha = running_sha.hexdigest()
    if not hmac.compare_digest(actual_sha, meta.plain_sha256):
        raise IntegrityError(
            f"Plaintext SHA-256 mismatch: expected {meta.plain_sha256}, got {actual_sha}"
        )


def decrypt_bytes(
    ciphertext: bytes,
    keyring: Mapping[bytes | str, bytes],
) -> tuple[OpenedContainer, bytes]:
    """Decrypt and fully verify an in-memory .cgsenc v1 container."""
    buf = io.BytesIO(ciphertext)
    opened = open_stream_header(buf, keyring, total_file_size=len(ciphertext))
    parts = list(iter_decrypt_chunks(buf, opened))
    return opened, b"".join(parts)


def decrypt_stream(
    src_stream: BinaryIO,
    keyring: Mapping[bytes | str, bytes],
    *,
    out_stream: BinaryIO | None = None,
    total_file_size: int | None = None,
) -> OpenedContainer:
    """Stream-decrypt and fully verify a container, optionally writing plaintext to ``out_stream``."""
    opened = open_stream_header(src_stream, keyring, total_file_size=total_file_size)
    for chunk in iter_decrypt_chunks(src_stream, opened):
        if out_stream is not None:
            out_stream.write(chunk)
    return opened


def decrypt_file(
    src_path: Path | str,
    keyring: Mapping[bytes | str, bytes],
    *,
    dst_path: Path | str | None = None,
    verify_only: bool = False,
    allow_overwrite: bool = False,
) -> OpenedContainer:
    """Verify or atomically decrypt a .cgsenc file to ``dst_path`` (§3.4)."""
    src = Path(src_path)
    total_size = src.stat().st_size

    if verify_only or dst_path is None:
        with src.open("rb") as in_fh:
            return decrypt_stream(in_fh, keyring, out_stream=None, total_file_size=total_size)

    dst = Path(dst_path)
    if dst.is_symlink():
        raise FormatError("Refusing to write through destination symlink")
    if dst.exists() and not allow_overwrite:
        raise FileExistsError(f"Destination already exists: {dst}")

    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".cgsenc-dec-", dir=str(dst.parent))
    tmp_path = Path(tmp_name)
    try:
        os.chmod(tmp_path, 0o600)
        with src.open("rb") as in_fh, os.fdopen(fd, "wb") as out_fh:
            fd = -1
            opened = decrypt_stream(in_fh, keyring, out_stream=out_fh, total_file_size=total_size)
            out_fh.flush()
            os.fsync(out_fh.fileno())
        if not allow_overwrite and dst.exists():
            raise FileExistsError(f"Destination appeared concurrently: {dst}")
        os.replace(tmp_path, dst)
        return opened
    except Exception:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


# ---------------------------------------------------------------------------
# HTTP Range Normalization & Partial Decryption (§3.4)
# ---------------------------------------------------------------------------


def parse_http_range(range_header: str | None, plain_size: int) -> ByteRange | None:
    """Normalize an HTTP Range header against ``plain_size`` per §3.4.

    Returns:
      - ``None`` when no Range header is supplied, unit is not ``bytes``, or
        multi-range is requested (per §3.4, multi-range degrades to full 200).
      - ``ByteRange(start, end)`` inclusive plaintext interval ``[S, E]``.
    Raises:
      - ``RangeNotSatisfiableError`` (416) when the single range is unsatisfiable.
    """
    if not range_header or not isinstance(range_header, str):
        return None
    m = _RANGE_HEADER_RE.match(range_header)
    if not m:
        return None
    spec = m.group(1)
    if "," in spec:
        # Multi-range: ignore Range and return full 200 per §3.4.
        return None
    sm = _SINGLE_RANGE_RE.fullmatch(spec)
    if not sm:
        raise RangeNotSatisfiableError(plain_size, f"Malformed range spec: {spec!r}")
    start_s, end_s = sm.group(1), sm.group(2)
    if not start_s and not end_s:
        raise RangeNotSatisfiableError(plain_size, "Empty range spec")

    if plain_size <= 0:
        raise RangeNotSatisfiableError(plain_size, "Empty resource cannot satisfy byte range")

    if not start_s:
        # Suffix range: bytes=-suffix
        suffix = int(end_s)
        if suffix <= 0:
            raise RangeNotSatisfiableError(plain_size, "Zero suffix range")
        start = max(0, plain_size - suffix)
        end = plain_size - 1
    else:
        start = int(start_s)
        if start >= plain_size:
            raise RangeNotSatisfiableError(plain_size, f"Range start {start} >= plain_size {plain_size}")
        if not end_s:
            end = plain_size - 1
        else:
            end = int(end_s)
            if end < start:
                raise RangeNotSatisfiableError(plain_size, f"Range end {end} < start {start}")
            end = min(end, plain_size - 1)
    return ByteRange(start=start, end=end)


def compute_cipher_range(opened: OpenedContainer, byte_range: ByteRange) -> CipherRangePlan:
    """Map inclusive plaintext range ``[S, E]`` to exact ciphertext byte range per §3.4."""
    plain_size = opened.metadata.plain_size
    s, e = byte_range.start, byte_range.end
    if plain_size <= 0 or s < 0 or e < s or e >= plain_size:
        raise RangeNotSatisfiableError(plain_size)

    d = opened.header.data_offset
    total_len = opened.expected_file_length
    i0 = s // CHUNK_SIZE
    i1 = e // CHUNK_SIZE
    cipher_start = d + i0 * CIPHER_CHUNK_SIZE
    cipher_end = min(total_len - 1, d + (i1 + 1) * CIPHER_CHUNK_SIZE - 1)
    first_trim_start = s - i0 * CHUNK_SIZE
    last_trim_end = (e - i1 * CHUNK_SIZE) + 1
    return CipherRangePlan(
        plain_start=s,
        plain_end=e,
        first_chunk=i0,
        last_chunk=i1,
        cipher_start=cipher_start,
        cipher_end=cipher_end,
        first_chunk_trim_start=first_trim_start,
        last_chunk_trim_end=last_trim_end,
    )


def iter_decrypt_cipher_range(
    cipher_slice_stream: BinaryIO,
    opened: OpenedContainer,
    plan: CipherRangePlan,
) -> Iterator[bytes]:
    """Authenticate chunks ``i0..i1`` from ``cipher_slice_stream`` and yield trimmed plaintext."""
    aead = AESGCM(opened.chunk_key)
    header_raw = opened.header.raw_bytes
    n = opened.chunk_count
    plain_size = opened.metadata.plain_size
    bytes_yielded = 0

    for i in range(plan.first_chunk, plan.last_chunk + 1):
        is_final = i == n - 1
        if not is_final:
            expected_plain_len = CHUNK_SIZE
        else:
            rem = plain_size % CHUNK_SIZE
            expected_plain_len = CHUNK_SIZE if rem == 0 else rem
        expected_cipher_len = expected_plain_len + GCM_TAG_SIZE

        cipher_chunk = _read_exact(cipher_slice_stream, expected_cipher_len)
        if len(cipher_chunk) != expected_cipher_len:
            raise FormatError(
                f"Short ciphertext slice on chunk {i}: expected {expected_cipher_len}, got {len(cipher_chunk)}"
            )
        nonce, aad = _chunk_nonce_and_aad(header_raw, i, is_final=is_final)
        try:
            plain_chunk = aead.decrypt(nonce, cipher_chunk, aad)
        except InvalidTag as exc:
            raise AuthenticationError(f"Range chunk {i} authentication failed") from exc

        lo = plan.first_chunk_trim_start if i == plan.first_chunk else 0
        hi = plan.last_chunk_trim_end if i == plan.last_chunk else len(plain_chunk)
        piece = plain_chunk[lo:hi]
        bytes_yielded += len(piece)
        if piece:
            yield piece

    if cipher_slice_stream.read(1):
        raise FormatError("Unexpected trailing ciphertext bytes in range slice")
    if bytes_yielded != plan.plain_length:
        raise IntegrityError(
            f"Decrypted range length mismatch: expected {plan.plain_length}, got {bytes_yielded}"
        )


# ---------------------------------------------------------------------------
# Drive Naming, App Properties & Candidate Isolation (§2.3)
# ---------------------------------------------------------------------------


def generate_encrypted_filename() -> str:
    """Return a random UUID object name ``<uuid>.cgsenc``."""
    return f"{uuid.uuid4()}{DRIVE_ENCRYPTED_EXT}"


def build_drive_app_properties(cat: str, key_id: bytes | str) -> dict[str, str]:
    """Build the strictly allow-listed Drive appProperties for a .cgsenc object (§2.3)."""
    validate_category(cat)
    if isinstance(key_id, (bytes, bytearray, memoryview)):
        if len(key_id) != KEY_ID_SIZE:
            raise FormatError("key_id must be 16 bytes")
        kid_hex = bytes(key_id).hex()
    elif isinstance(key_id, str) and _HEX32_RE.fullmatch(key_id):
        kid_hex = key_id
    else:
        raise FormatError("key_id must be 16 bytes or 32 lowercase hex chars")
    return {
        "cgs_enc": "1",
        "cgs_cat": cat,
        "cgs_kid": kid_hex,
    }


def _is_in_managed_enc_dir(parent_relpath: str | None) -> bool:
    if not parent_relpath:
        return False
    norm = parent_relpath.strip("/")
    return any(norm == ns or norm.startswith(ns + "/") for ns in RESERVED_ENC_NAMESPACES)


def inspect_drive_candidate(
    *,
    name: str | None = None,
    parent_relpath: str | None = None,
    app_properties: Mapping[str, Any] | None = None,
    prefix_bytes: bytes | None = None,
) -> CandidateInspection:
    """Classify a Drive object and isolate corrupt, conflicting, or legacy X25519 objects (§2.3)."""
    props = dict(app_properties) if isinstance(app_properties, Mapping) else {}
    has_enc_prop = "cgs_enc" in props or "cgs_cat" in props or "cgs_kid" in props
    has_enc_ext = bool(isinstance(name, str) and name.lower().endswith(DRIVE_ENCRYPTED_EXT))
    in_enc_dir = _is_in_managed_enc_dir(parent_relpath)
    has_legacy_prop = any(
        isinstance(v, str) and LEGACY_X25519_SCHEME in v for v in props.values()
    )

    if has_legacy_prop or (prefix_bytes is not None and _looks_like_legacy_x25519(prefix_bytes)):
        return CandidateInspection(
            status="legacy_x25519",
            is_encrypted_candidate=True,
            reason="Detected legacy x25519-aes256gcm-v1 experimental ciphertext",
        )

    is_candidate = has_enc_prop or has_enc_ext or in_enc_dir
    if not is_candidate:
        # Even without properties/extension/dir, magic CGSENC must still be detected if prefix supplied.
        if prefix_bytes is not None and bytes(prefix_bytes[: len(MAGIC)]) == MAGIC:
            is_candidate = True
        else:
            return CandidateInspection(status="plaintext", is_encrypted_candidate=False)

    # Validate appProperties consistency if any encryption properties exist.
    if has_enc_prop:
        if props.get("cgs_enc") != "1":
            return CandidateInspection(
                status="property_conflict",
                is_encrypted_candidate=True,
                reason=f"Invalid cgs_enc property value: {props.get('cgs_enc')!r}",
            )
        if "cgs_cat" in props and props["cgs_cat"] not in CATEGORY_SET:
            return CandidateInspection(
                status="property_conflict",
                is_encrypted_candidate=True,
                reason=f"Invalid cgs_cat property value: {props.get('cgs_cat')!r}",
            )
        if "cgs_kid" in props and (
            not isinstance(props["cgs_kid"], str) or not _HEX32_RE.fullmatch(props["cgs_kid"])
        ):
            return CandidateInspection(
                status="property_conflict",
                is_encrypted_candidate=True,
                reason="Invalid cgs_kid property format",
            )

    if prefix_bytes is None:
        return CandidateInspection(status="v1_candidate", is_encrypted_candidate=True)

    try:
        header = parse_header(prefix_bytes)
    except LegacyCiphertextError as exc:
        return CandidateInspection(status="legacy_x25519", is_encrypted_candidate=True, reason=str(exc))
    except UnsupportedVersionError as exc:
        return CandidateInspection(status="unsupported_version", is_encrypted_candidate=True, reason=str(exc))
    except FormatError as exc:
        return CandidateInspection(status="corrupt", is_encrypted_candidate=True, reason=str(exc))

    if "cgs_kid" in props and props["cgs_kid"] != header.key_id_hex:
        return CandidateInspection(
            status="property_conflict",
            is_encrypted_candidate=True,
            reason=f"cgs_kid property ({props['cgs_kid']}) mismatches header key_id ({header.key_id_hex})",
            header=header,
        )

    return CandidateInspection(status="v1_candidate", is_encrypted_candidate=True, header=header)


def verify_app_properties(
    opened: OpenedContainer,
    app_properties: Mapping[str, Any] | None,
) -> None:
    """Verify any present Drive appProperties match the authenticated container header/metadata (§2.3).

    Missing properties are tolerated (containers remain self-identifying via header),
    but conflicting values raise ``FormatError``.
    """
    if not app_properties:
        return
    if "cgs_enc" in app_properties and app_properties["cgs_enc"] != "1":
        raise FormatError(f"Conflicting cgs_enc appProperty: {app_properties['cgs_enc']!r}")
    if "cgs_cat" in app_properties and app_properties["cgs_cat"] != opened.metadata.cat:
        raise FormatError(
            f"Conflicting cgs_cat appProperty: {app_properties['cgs_cat']!r} != {opened.metadata.cat!r}"
        )
    if "cgs_kid" in app_properties and app_properties["cgs_kid"] != opened.header.key_id_hex:
        raise FormatError(
            f"Conflicting cgs_kid appProperty: {app_properties['cgs_kid']!r} != {opened.header.key_id_hex!r}"
        )
