#!/usr/bin/env python3
"""Standalone offline recovery tool for Colab GPU Studio .cgsenc v1 containers.

Requires ONLY Python 3.11+ standard library and ``cryptography``; zero dependency on
Studio services, ``api/``, network, database, or Google Drive credentials.

Usage:
    python scripts/cgs_decrypt.py inspect [--key-file current.key ...] --input ./downloaded/
    python scripts/cgs_decrypt.py verify  --key-file current.key [--key-file old.key ...] --input ./downloaded/
    python scripts/cgs_decrypt.py decrypt --key-file current.key [--key-file old.key ...] \\
        --input ./downloaded/ --output ./restored/
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import hmac
import json
import os
import re
import struct
import sys
import tempfile
import unicodedata
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

# ---------------------------------------------------------------------------
# Protocol Constants (.cgsenc v1 — §2.1, §3.1 - §3.4, §4.1, §8)
# ---------------------------------------------------------------------------

MAGIC = b"CGSENC"
FORMAT_VERSION = 1
HEADER_STRUCT = struct.Struct(">6sHHI16s12s12sIIH")
HEADER_SIZE = HEADER_STRUCT.size  # 64 bytes
WRAPPED_FK_SIZE = 48
CHUNK_SIZE = 65_536
GCM_TAG_SIZE = 16
NONCE_SIZE = 12
SALT_SIZE = 12
KEY_SIZE = 32
KEY_ID_SIZE = 16

FLAG_HAS_THUMB = 0x0001
ALLOWED_FLAGS_MASK = FLAG_HAS_THUMB

MIN_ENC_META_LEN = 17
MAX_ENC_META_LEN = 65_552
MIN_ENC_THUMB_LEN = 17
MAX_ENC_THUMB_LEN = 131_088
MAX_THUMB_PLAIN_BYTES = 131_072

KEY_ID_DOMAIN = b"CGSENC/v1/key-id"
HKDF_INFO_WRAP = b"CGSENC/v1/wrap"
HKDF_INFO_META = b"CGSENC/v1/meta"
HKDF_INFO_THUMB = b"CGSENC/v1/thumb"
HKDF_INFO_CHUNK = b"CGSENC/v1/chunk"
ZERO_NONCE = b"\x00" * NONCE_SIZE

KEY_FILE_FORMAT = "CGS-VAULT-KEY-1"
DRIVE_ENCRYPTED_EXT = ".cgsenc"
LEGACY_X25519_SCHEME = "x25519-aes256gcm-v1"
MANIFEST_FILENAME = "cgs_restore_manifest.json"

CATEGORIES: tuple[str, ...] = ("output", "workflow", "archived", "warmup", "input", "user")
CATEGORY_SET = frozenset(CATEGORIES)
CATEGORY_PLAIN_ROOTS: dict[str, str] = {
    "output": "output",
    "workflow": "user/default/workflows",
    "archived": "workflows-archived",
    "warmup": "warmup",
    "input": "input",
    "user": "user",
}

_HEX32_RE = re.compile(r"^[0-9a-f]{32}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_DRIVE_LETTER_RE = re.compile(r"^[A-Za-z]:")
_B64URL_UNPADDED_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_MIME_RE = re.compile(r"^[A-Za-z0-9!#$&^_.+-]+/[A-Za-z0-9!#$&^_.+-]+(?:\s*;[^\r\n\x00-\x1f\x7f]*)?$")


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class CgsError(Exception):
    """Base error for offline .cgsenc operations."""


class InvalidKeyError(CgsError):
    """Malformed CGS-VAULT-KEY-1 file or key material conflict."""


class MissingKeyError(CgsError):
    """Required decryption key_id was not supplied."""

    def __init__(self, key_id_hex: str) -> None:
        self.key_id_hex = key_id_hex
        super().__init__(f"missing decryption key for key_id={key_id_hex}")


class UnsupportedVersionError(CgsError):
    """Magic is CGSENC, but format version is not supported."""

    def __init__(self, version: int) -> None:
        self.version = version
        super().__init__(f"unsupported CGSENC version: {version}")


class LegacyCiphertextError(CgsError):
    """Detected legacy x25519-aes256gcm-v1 experimental ciphertext."""


class FormatError(CgsError):
    """Malformed header, framing, metadata JSON, path, or length."""


class AuthenticationError(CgsError):
    """AEAD authentication tag mismatch."""


class IntegrityError(CgsError):
    """Plaintext total length or SHA-256 verification failed."""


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
    def workspace_relpath(self) -> str:
        return f"{CATEGORY_PLAIN_ROOTS[self.cat]}/{self.relpath}"


@dataclass(frozen=True)
class OpenedContainer:
    header: ContainerHeader
    metadata: ContainerMetadata
    thumb_webp: bytes | None
    chunk_key: bytes
    expected_file_length: int
    chunk_count: int


# ---------------------------------------------------------------------------
# Strict JSON, Key File & Path Helpers
# ---------------------------------------------------------------------------


def _no_duplicate_keys_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, val in pairs:
        if key in obj:
            raise FormatError(f"duplicate JSON key: {key!r}")
        obj[key] = val
    return obj


def _reject_non_finite_constant(token: str) -> Any:
    raise FormatError(f"non-finite JSON number not allowed: {token!r}")


def parse_strict_json_object(raw: bytes | str) -> dict[str, Any]:
    if isinstance(raw, (bytes, bytearray, memoryview)):
        raw_bytes = bytes(raw)
        if raw_bytes.startswith(b"\xef\xbb\xbf"):
            raise FormatError("UTF-8 BOM is not allowed")
        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise FormatError("invalid UTF-8") from exc
    elif isinstance(raw, str):
        if raw.startswith("\ufeff"):
            raise FormatError("UTF-8 BOM is not allowed")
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
        raise FormatError(f"invalid JSON: {exc}") from exc

    if not isinstance(parsed, dict):
        raise FormatError("JSON payload must be an object")
    return parsed


def compute_key_id(mk: bytes) -> bytes:
    if len(mk) != KEY_SIZE:
        raise InvalidKeyError(f"MK must be {KEY_SIZE} bytes")
    return hashlib.sha256(KEY_ID_DOMAIN + mk).digest()[:KEY_ID_SIZE]


def hkdf_sha256(ikm: bytes, salt: bytes, info: bytes, length: int = KEY_SIZE) -> bytes:
    return HKDF(algorithm=hashes.SHA256(), length=length, salt=salt, info=info).derive(ikm)


def decode_key_b64url(encoded: str) -> bytes:
    if not isinstance(encoded, str) or not encoded:
        raise InvalidKeyError("key encoding must be a non-empty string")
    if "=" in encoded or not _B64URL_UNPADDED_RE.fullmatch(encoded):
        raise InvalidKeyError("key must be unpadded Base64url")
    padded = encoded + ("=" * ((4 - len(encoded) % 4) % 4))
    try:
        raw = base64.urlsafe_b64decode(padded.encode("ascii"))
    except (ValueError, TypeError) as exc:
        raise InvalidKeyError("invalid Base64url key encoding") from exc
    if len(raw) != KEY_SIZE:
        raise InvalidKeyError(f"decoded key must be {KEY_SIZE} bytes, got {len(raw)}")
    reencoded = base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")
    if reencoded != encoded:
        raise InvalidKeyError("non-canonical Base64url key encoding")
    return raw


def parse_key_file(raw: bytes | str) -> tuple[str, bytes]:
    try:
        obj = parse_strict_json_object(raw)
    except FormatError as exc:
        raise InvalidKeyError(f"invalid key file JSON: {exc}") from exc
    if obj.get("format") != KEY_FILE_FORMAT:
        raise InvalidKeyError(f"unsupported key file format: {obj.get('format')!r}")
    declared_kid = obj.get("key_id")
    if not isinstance(declared_kid, str) or not _HEX32_RE.fullmatch(declared_kid):
        raise InvalidKeyError("key_id must be 32 lowercase hex characters")
    encoded_key = obj.get("key")
    if not isinstance(encoded_key, str):
        raise InvalidKeyError("key file missing key field")
    mk = decode_key_b64url(encoded_key)
    computed_kid = compute_key_id(mk).hex()
    if not hmac.compare_digest(computed_kid, declared_kid):
        raise InvalidKeyError("key_id does not match key material")
    return computed_kid, mk


def load_keyring(key_files: list[str]) -> dict[str, bytes]:
    """Load one or more CGS-VAULT-KEY-1 files, rejecting symlinks and fingerprint conflicts."""
    keyring: dict[str, bytes] = {}
    for raw_path in key_files:
        p = Path(raw_path)
        if p.is_symlink():
            raise InvalidKeyError(f"refusing symlink key file: {raw_path}")
        if not p.is_file():
            raise InvalidKeyError(f"key file not found: {raw_path}")
        kid, mk = parse_key_file(p.read_bytes())
        if kid in keyring and not hmac.compare_digest(keyring[kid], mk):
            raise InvalidKeyError(f"conflicting key material for key_id={kid}")
        keyring[kid] = mk
    return keyring


def _has_control_or_unsafe_chars(text: str) -> bool:
    for ch in text:
        code = ord(ch)
        if code < 0x20 or code == 0x7F or unicodedata.category(ch) == "Cc":
            return True
    return False


def validate_relpath(cat: str, relpath: str) -> str:
    if not isinstance(cat, str) or cat not in CATEGORY_SET:
        raise FormatError(f"invalid category: {cat!r}")
    if not isinstance(relpath, str) or not relpath:
        raise FormatError("relpath must be non-empty")
    if len(relpath.encode("utf-8")) > 4096:
        raise FormatError("relpath exceeds maximum length")
    if "\\" in relpath or relpath.startswith("/") or relpath.endswith("/"):
        raise FormatError("relpath must be a canonical relative POSIX path")
    if _has_control_or_unsafe_chars(relpath) or _DRIVE_LETTER_RE.match(relpath):
        raise FormatError("relpath contains unsafe characters or drive prefix")
    segments = relpath.split("/")
    for seg in segments:
        if not seg or seg in {".", ".."}:
            raise FormatError(f"illegal path segment: {seg!r}")
        if len(seg.encode("utf-8")) > 255:
            raise FormatError("path segment exceeds 255 bytes")
    first = segments[0]
    if cat in {"output", "archived", "warmup", "input"} and first == "_enc":
        raise FormatError(f"relpath occupies reserved directory '{cat}/_enc'")
    if cat == "user":
        if first in {"_enc", "_enc_workflows"}:
            raise FormatError(f"relpath occupies reserved directory 'user/{first}'")
        if len(segments) >= 2 and segments[0] == "default" and segments[1] == "workflows":
            raise FormatError("path under 'user/default/workflows' must use category 'workflow'")
    return relpath


def canonical_collision_key(relpath: str) -> str:
    return unicodedata.normalize("NFC", relpath).casefold()


def safe_join_under_root(root_dir: Path, workspace_relpath: str) -> Path:
    if root_dir.exists() and root_dir.is_symlink():
        raise FormatError("output root directory cannot be a symlink")
    root_resolved = root_dir.resolve()
    cur = root_dir
    for seg in workspace_relpath.split("/"):
        if not seg or seg in {".", ".."}:
            raise FormatError(f"illegal path segment: {seg!r}")
        cur = cur / seg
        if cur.is_symlink():
            raise FormatError(f"symlink encountered in destination path: {cur}")
    target_resolved = cur.resolve()
    try:
        target_resolved.relative_to(root_resolved)
    except ValueError as exc:
        raise FormatError("destination path escapes output root") from exc
    if target_resolved == root_resolved:
        raise FormatError("destination path equals output root")
    return cur


# ---------------------------------------------------------------------------
# Container Parsing & Streaming Decryption
# ---------------------------------------------------------------------------


def _looks_like_legacy_x25519(prefix: bytes) -> bool:
    return LEGACY_X25519_SCHEME.encode("ascii") in prefix[:512]


def chunk_count_for_size(plain_size: int) -> int:
    if plain_size == 0:
        return 1
    return (plain_size + CHUNK_SIZE - 1) // CHUNK_SIZE


def parse_header(prefix_bytes: bytes) -> ContainerHeader:
    raw = bytes(prefix_bytes[:HEADER_SIZE])
    if len(raw) < HEADER_SIZE:
        if _looks_like_legacy_x25519(bytes(prefix_bytes)):
            raise LegacyCiphertextError("legacy x25519-aes256gcm-v1 ciphertext")
        raise FormatError(f"truncated header ({len(raw)} < {HEADER_SIZE})")

    magic, version, flags, chunk_size, key_id, salt, wrap_nonce, enc_meta_len, enc_thumb_len, reserved = (
        HEADER_STRUCT.unpack(raw)
    )
    if magic != MAGIC:
        if _looks_like_legacy_x25519(bytes(prefix_bytes)):
            raise LegacyCiphertextError("legacy x25519-aes256gcm-v1 ciphertext")
        raise FormatError(f"invalid magic: {magic!r}")
    if version != FORMAT_VERSION:
        raise UnsupportedVersionError(version)
    if flags & ~ALLOWED_FLAGS_MASK:
        raise FormatError(f"unsupported header flags: 0x{flags:04x}")
    if chunk_size != CHUNK_SIZE:
        raise FormatError(f"unsupported chunk_size: {chunk_size}")
    if reserved != 0:
        raise FormatError(f"non-zero reserved field: {reserved}")
    if not (MIN_ENC_META_LEN <= enc_meta_len <= MAX_ENC_META_LEN):
        raise FormatError(f"enc_meta_len out of bounds: {enc_meta_len}")
    has_thumb = bool(flags & FLAG_HAS_THUMB)
    if has_thumb:
        if not (MIN_ENC_THUMB_LEN <= enc_thumb_len <= MAX_ENC_THUMB_LEN):
            raise FormatError(f"enc_thumb_len out of bounds: {enc_thumb_len}")
    elif enc_thumb_len != 0:
        raise FormatError(f"enc_thumb_len must be 0 when flags bit0=0, got {enc_thumb_len}")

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


def validate_metadata(meta: Mapping[str, Any]) -> ContainerMetadata:
    cat = meta.get("cat")
    relpath = meta.get("relpath")
    if not isinstance(cat, str) or not isinstance(relpath, str):
        raise FormatError("metadata missing cat or relpath")
    validate_relpath(cat, relpath)

    plain_size = meta.get("plain_size")
    if isinstance(plain_size, bool) or not isinstance(plain_size, int) or not (0 <= plain_size <= (1 << 62)):
        raise FormatError("metadata plain_size must be a valid non-negative integer")
    plain_sha256 = meta.get("plain_sha256")
    if not isinstance(plain_sha256, str) or not _HEX64_RE.fullmatch(plain_sha256):
        raise FormatError("metadata plain_sha256 must be 64 lowercase hex chars")
    mime = meta.get("mime")
    if not isinstance(mime, str) or not mime or len(mime) > 255 or not _MIME_RE.fullmatch(mime):
        raise FormatError(f"metadata mime invalid: {mime!r}")
    return ContainerMetadata(
        cat=cat,
        relpath=relpath,
        plain_size=plain_size,
        plain_sha256=plain_sha256,
        mime=mime,
        raw=dict(meta),
    )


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
    keyring: Mapping[str, bytes],
    *,
    total_file_size: int,
) -> OpenedContainer:
    raw_header = _read_exact(src_stream, HEADER_SIZE)
    header = parse_header(raw_header)
    if total_file_size < header.data_offset + GCM_TAG_SIZE:
        raise FormatError("file too short for header and minimum tail tag")

    rem_len = header.data_offset - HEADER_SIZE
    rem_bytes = _read_exact(src_stream, rem_len)
    if len(rem_bytes) != rem_len:
        raise FormatError("truncated header payload")

    mk = keyring.get(header.key_id_hex)
    if mk is None:
        raise MissingKeyError(header.key_id_hex)

    prefix = raw_header + rem_bytes
    w_bytes = prefix[HEADER_SIZE : header.meta_offset]
    m_bytes = prefix[header.meta_offset : header.thumb_offset]
    t_bytes = prefix[header.thumb_offset : header.data_offset]

    wrap_key = hkdf_sha256(mk, header.salt, HKDF_INFO_WRAP)
    try:
        fk = AESGCM(wrap_key).decrypt(header.wrap_nonce, w_bytes, header.raw_bytes)
    except InvalidTag as exc:
        raise AuthenticationError("wrapped file key authentication failed") from exc
    if len(fk) != KEY_SIZE:
        raise FormatError("unwrapped file key length invalid")

    meta_key = hkdf_sha256(fk, header.salt, HKDF_INFO_META)
    thumb_key = hkdf_sha256(fk, header.salt, HKDF_INFO_THUMB)
    chunk_key = hkdf_sha256(fk, header.salt, HKDF_INFO_CHUNK)

    try:
        meta_plain = AESGCM(meta_key).decrypt(ZERO_NONCE, m_bytes, header.raw_bytes + b"meta")
    except InvalidTag as exc:
        raise AuthenticationError("metadata authentication failed") from exc
    metadata = validate_metadata(parse_strict_json_object(meta_plain))

    thumb_webp: bytes | None = None
    if header.has_thumb:
        try:
            thumb_webp = AESGCM(thumb_key).decrypt(ZERO_NONCE, t_bytes, header.raw_bytes + b"thmb")
        except InvalidTag as exc:
            raise AuthenticationError("thumbnail authentication failed") from exc
        if len(thumb_webp) > MAX_THUMB_PLAIN_BYTES:
            raise FormatError("thumbnail exceeds 128 KiB limit")

    n_chunks = chunk_count_for_size(metadata.plain_size)
    exp_len = header.data_offset + metadata.plain_size + GCM_TAG_SIZE * n_chunks
    if total_file_size != exp_len:
        raise FormatError(f"container length mismatch: actual={total_file_size}, expected={exp_len}")

    return OpenedContainer(
        header=header,
        metadata=metadata,
        thumb_webp=thumb_webp,
        chunk_key=chunk_key,
        expected_file_length=exp_len,
        chunk_count=n_chunks,
    )


def iter_decrypt_chunks(src_stream: BinaryIO, opened: OpenedContainer) -> Iterator[bytes]:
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
            raise FormatError(f"truncated chunk {i}")

        final_flag = 1 if is_final else 0
        nonce = struct.pack(">QI", i, final_flag)
        aad = header_raw + b"chk" + struct.pack(">QB", i, final_flag)
        try:
            plain_chunk = aead.decrypt(nonce, cipher_chunk, aad)
        except InvalidTag as exc:
            raise AuthenticationError(f"chunk {i} authentication failed") from exc
        if len(plain_chunk) != expected_plain_len:
            raise IntegrityError(f"chunk {i} plaintext length mismatch")
        running_sha.update(plain_chunk)
        total_plain += len(plain_chunk)
        if plain_chunk:
            yield plain_chunk

    if src_stream.read(1):
        raise FormatError("unexpected trailing bytes after final chunk")
    if total_plain != plain_size:
        raise IntegrityError("plaintext total size mismatch")
    actual_sha = running_sha.hexdigest()
    if not hmac.compare_digest(actual_sha, meta.plain_sha256):
        raise IntegrityError("plaintext SHA-256 mismatch")


def _file_sha256_prefix(path: Path, length: int = 12) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            block = fh.read(CHUNK_SIZE)
            if not block:
                break
            h.update(block)
    return h.hexdigest()[:length]


# ---------------------------------------------------------------------------
# Input Discovery & Collision-Safe Destination Planning
# ---------------------------------------------------------------------------


def _is_candidate_file(path: Path) -> bool:
    if path.name.lower().endswith(DRIVE_ENCRYPTED_EXT):
        return True
    try:
        with path.open("rb") as fh:
            head = fh.read(512)
    except OSError:
        return False
    return head.startswith(MAGIC) or _looks_like_legacy_x25519(head)


def discover_inputs(input_path: Path) -> tuple[list[Path], list[dict[str, Any]]]:
    """Discover candidate files deterministically without following symlinks."""
    if input_path.is_symlink():
        raise FormatError(f"refusing symlink input path: {input_path}")
    if not input_path.exists():
        raise FormatError(f"input path does not exist: {input_path}")

    if input_path.is_file():
        return [input_path], []

    files: list[Path] = []
    symlink_conflicts: list[dict[str, Any]] = []
    for root, dirnames, filenames in os.walk(input_path, followlinks=False):
        root_p = Path(root)
        # Deterministic ordering & reject symlink directories.
        dirnames.sort()
        kept_dirs: list[str] = []
        for d in dirnames:
            dp = root_p / d
            if dp.is_symlink():
                symlink_conflicts.append(
                    {
                        "source": str(dp),
                        "status": "conflict",
                        "reason": "input_symlink_rejected",
                    }
                )
            else:
                kept_dirs.append(d)
        dirnames[:] = kept_dirs

        for fn in sorted(filenames):
            fp = root_p / fn
            if fp.is_symlink():
                symlink_conflicts.append(
                    {
                        "source": str(fp),
                        "status": "conflict",
                        "reason": "input_symlink_rejected",
                    }
                )
                continue
            if fp.is_file() and _is_candidate_file(fp):
                files.append(fp)
    return files, symlink_conflicts


def _preexisting_case_or_unicode_sibling(dest_path: Path, claimed_actual: set[Path]) -> Path | None:
    """Check if dest_path or a case/NFC-colliding sibling already exists on disk outside this run."""
    if dest_path.exists() or dest_path.is_symlink():
        if dest_path not in claimed_actual:
            return dest_path
    parent = dest_path.parent
    if not parent.is_dir() or parent.is_symlink():
        return None
    target_key = canonical_collision_key(dest_path.name)
    try:
        for child in parent.iterdir():
            if child in claimed_actual:
                continue
            if canonical_collision_key(child.name) == target_key:
                return child
    except OSError:
        return None
    return None


def _disambiguated_workspace_relpath(
    workspace_relpath: str,
    cipher_sha12: str,
    claimed_keys: set[str],
    output_root: Path,
    claimed_actual: set[Path],
) -> tuple[str, Path]:
    if "/" in workspace_relpath:
        parent_rel, filename = workspace_relpath.rsplit("/", 1)
    else:
        parent_rel, filename = "", workspace_relpath

    if "." in filename and not filename.startswith("."):
        stem, ext = filename.rsplit(".", 1)
        ext = "." + ext
    else:
        stem, ext = filename, ""

    attempt = 1
    while True:
        suffix = f"__dup_{cipher_sha12}" if attempt == 1 else f"__dup_{cipher_sha12}_{attempt}"
        cand_name = f"{stem}{suffix}{ext}"
        cand_rel = f"{parent_rel}/{cand_name}" if parent_rel else cand_name
        cand_key = canonical_collision_key(cand_rel)
        if cand_key not in claimed_keys:
            cand_path = safe_join_under_root(output_root, cand_rel)
            if _preexisting_case_or_unicode_sibling(cand_path, claimed_actual) is None:
                return cand_rel, cand_path
        attempt += 1


def _write_manifest_atomic(output_root: Path, entries: list[dict[str, Any]]) -> Path:
    output_root.mkdir(parents=True, exist_ok=True)
    target = output_root / MANIFEST_FILENAME
    idx = 2
    while target.exists() or target.is_symlink():
        target = output_root / f"cgs_restore_manifest_{idx}.json"
        idx += 1
    fd, tmp_name = tempfile.mkstemp(prefix=".cgs-manifest-", dir=str(output_root))
    tmp_path = Path(tmp_name)
    try:
        os.chmod(tmp_path, 0o600)
        payload = json.dumps(
            {"format": "CGS-RESTORE-MANIFEST-1", "entries": entries},
            indent=2,
            ensure_ascii=False,
        ).encode("utf-8")
        with os.fdopen(fd, "wb") as fh:
            fd = -1
            fh.write(payload + b"\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
        return target
    except Exception:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        tmp_path.unlink(missing_ok=True)
        raise


# ---------------------------------------------------------------------------
# Subcommand Executors
# ---------------------------------------------------------------------------


def _classify_exception(source: Path, exc: Exception) -> tuple[str, dict[str, Any]]:
    if isinstance(exc, MissingKeyError):
        return "missing_key", {
            "source": str(source),
            "status": "missing_key",
            "key_id": exc.key_id_hex,
            "reason": str(exc),
        }
    if isinstance(exc, UnsupportedVersionError):
        return "unsupported_version", {
            "source": str(source),
            "status": "unsupported_version",
            "version": exc.version,
            "reason": str(exc),
        }
    if isinstance(exc, LegacyCiphertextError):
        return "legacy_x25519", {
            "source": str(source),
            "status": "legacy_x25519",
            "reason": str(exc),
        }
    return "corrupt", {
        "source": str(source),
        "status": "corrupt",
        "reason": f"{type(exc).__name__}: {exc}",
    }


def _make_summary(command: str) -> dict[str, Any]:
    return {
        "command": command,
        "body_verified": command in {"verify", "decrypt"},
        "counts": {
            "ok": 0,
            "renamed_duplicates": 0,
            "missing_key": 0,
            "corrupt": 0,
            "unsupported_version": 0,
            "legacy_x25519": 0,
            "conflicts": 0,
        },
        "items": [],
        "manifest_path": None,
    }


def _exit_code_for_summary(summary: dict[str, Any]) -> int:
    c = summary["counts"]
    failures = (
        c["missing_key"]
        + c["corrupt"]
        + c["unsupported_version"]
        + c["legacy_x25519"]
        + c["conflicts"]
    )
    return 1 if failures > 0 else 0


def run_inspect(input_path: Path, keyring: Mapping[str, bytes]) -> dict[str, Any]:
    summary = _make_summary("inspect")
    files, sym_conflicts = discover_inputs(input_path)
    for sc in sym_conflicts:
        summary["counts"]["conflicts"] += 1
        summary["items"].append(sc)

    for src in files:
        try:
            total_size = src.stat().st_size
            with src.open("rb") as fh:
                opened = open_stream_header(fh, keyring, total_file_size=total_size)
            summary["counts"]["ok"] += 1
            summary["items"].append(
                {
                    "source": str(src),
                    "status": "ok_header",
                    "body_verified": False,
                    "key_id": opened.header.key_id_hex,
                    "cat": opened.metadata.cat,
                    "relpath": opened.metadata.relpath,
                    "workspace_relpath": opened.metadata.workspace_relpath,
                    "plain_size": opened.metadata.plain_size,
                    "plain_sha256": opened.metadata.plain_sha256,
                    "mime": opened.metadata.mime,
                    "has_thumb": opened.header.has_thumb,
                }
            )
        except Exception as exc:
            bucket, rec = _classify_exception(src, exc)
            summary["counts"][bucket] += 1
            summary["items"].append(rec)
    return summary


def run_verify(input_path: Path, keyring: Mapping[str, bytes]) -> dict[str, Any]:
    summary = _make_summary("verify")
    files, sym_conflicts = discover_inputs(input_path)
    for sc in sym_conflicts:
        summary["counts"]["conflicts"] += 1
        summary["items"].append(sc)

    for src in files:
        try:
            total_size = src.stat().st_size
            with src.open("rb") as fh:
                opened = open_stream_header(fh, keyring, total_file_size=total_size)
                for _ in iter_decrypt_chunks(fh, opened):
                    pass
            summary["counts"]["ok"] += 1
            summary["items"].append(
                {
                    "source": str(src),
                    "status": "verified",
                    "key_id": opened.header.key_id_hex,
                    "cat": opened.metadata.cat,
                    "relpath": opened.metadata.relpath,
                    "workspace_relpath": opened.metadata.workspace_relpath,
                    "plain_size": opened.metadata.plain_size,
                    "plain_sha256": opened.metadata.plain_sha256,
                }
            )
        except Exception as exc:
            bucket, rec = _classify_exception(src, exc)
            summary["counts"][bucket] += 1
            summary["items"].append(rec)
    return summary


def run_decrypt(input_path: Path, output_root: Path, keyring: Mapping[str, bytes]) -> dict[str, Any]:
    if output_root.exists() and output_root.is_symlink():
        raise FormatError(f"refusing symlink output directory: {output_root}")
    if output_root.exists() and not output_root.is_dir():
        raise FormatError(f"output path exists and is not a directory: {output_root}")

    summary = _make_summary("decrypt")
    files, sym_conflicts = discover_inputs(input_path)
    for sc in sym_conflicts:
        summary["counts"]["conflicts"] += 1
        summary["items"].append(sc)

    claimed_keys: dict[str, dict[str, str]] = {}
    claimed_actual: set[Path] = set()
    manifest_entries: list[dict[str, Any]] = []

    for src in files:
        tmp_path: Path | None = None
        fd = -1
        try:
            total_size = src.stat().st_size
            with src.open("rb") as fh:
                opened = open_stream_header(fh, keyring, total_file_size=total_size)
                ws_rel = opened.metadata.workspace_relpath
                canon_key = canonical_collision_key(ws_rel)
                target_path = safe_join_under_root(output_root, ws_rel)

                preexisting = _preexisting_case_or_unicode_sibling(target_path, claimed_actual)
                if preexisting is not None and canon_key not in claimed_keys:
                    summary["counts"]["conflicts"] += 1
                    rec = {
                        "source": str(src),
                        "status": "conflict",
                        "reason": "preexisting_target_not_overwritten",
                        "key_id": opened.header.key_id_hex,
                        "cat": opened.metadata.cat,
                        "logical_path": ws_rel,
                        "existing_path": str(preexisting),
                    }
                    summary["items"].append(rec)
                    manifest_entries.append(rec)
                    continue

                is_batch_collision = canon_key in claimed_keys
                collision_kind: str | None = None
                actual_ws_rel = ws_rel
                dest_path = target_path

                if is_batch_collision:
                    prior = claimed_keys[canon_key]
                    collision_kind = (
                        "same_path_duplicate"
                        if prior["workspace_relpath"] == ws_rel
                        else "case_or_unicode_collision"
                    )
                    cipher_sha12 = _file_sha256_prefix(src, 12)
                    actual_ws_rel, dest_path = _disambiguated_workspace_relpath(
                        ws_rel,
                        cipher_sha12,
                        set(claimed_keys.keys()),
                        output_root,
                        claimed_actual,
                    )

                # Create parent dirs safely (re-verifying no symlink along path).
                safe_join_under_root(output_root, actual_ws_rel)
                dest_path.parent.mkdir(parents=True, exist_ok=True)
                safe_join_under_root(output_root, actual_ws_rel)

                fd, tmp_name = tempfile.mkstemp(prefix=".cgs-dec-", dir=str(dest_path.parent))
                tmp_path = Path(tmp_name)
                os.chmod(tmp_path, 0o600)
                with os.fdopen(fd, "wb") as out_fh:
                    fd = -1
                    for chunk in iter_decrypt_chunks(fh, opened):
                        out_fh.write(chunk)
                    out_fh.flush()
                    os.fsync(out_fh.fileno())

                if dest_path.exists() or dest_path.is_symlink():
                    raise FormatError(f"destination appeared concurrently or is symlink: {dest_path}")
                os.replace(tmp_path, dest_path)
                tmp_path = None

                claimed_actual.add(dest_path)
                if not is_batch_collision:
                    claimed_keys[canon_key] = {
                        "workspace_relpath": ws_rel,
                        "dest_path": str(dest_path),
                        "source": str(src),
                    }
                    summary["counts"]["ok"] += 1
                    summary["items"].append(
                        {
                            "source": str(src),
                            "status": "decrypted",
                            "key_id": opened.header.key_id_hex,
                            "cat": opened.metadata.cat,
                            "logical_path": ws_rel,
                            "restored_path": str(dest_path),
                            "plain_size": opened.metadata.plain_size,
                            "plain_sha256": opened.metadata.plain_sha256,
                        }
                    )
                else:
                    claimed_keys[canonical_collision_key(actual_ws_rel)] = {
                        "workspace_relpath": actual_ws_rel,
                        "dest_path": str(dest_path),
                        "source": str(src),
                    }
                    # Multi-output same-path files are preserved with deterministic suffix + manifest.
                    # Non-output or case/Unicode collisions are ALSO preserved, and flagged as conflicts
                    # (non-zero exit) so the user explicitly reviews them.
                    entry = {
                        "source": str(src),
                        "key_id": opened.header.key_id_hex,
                        "cat": opened.metadata.cat,
                        "logical_path": ws_rel,
                        "restored_path": str(dest_path),
                        "restored_relpath": actual_ws_rel,
                        "plain_size": opened.metadata.plain_size,
                        "plain_sha256": opened.metadata.plain_sha256,
                        "collision_kind": collision_kind,
                    }
                    if opened.metadata.cat == "output" and collision_kind == "same_path_duplicate":
                        entry["status"] = "renamed_duplicate"
                        summary["counts"]["renamed_duplicates"] += 1
                    else:
                        entry["status"] = "conflict"
                        entry["reason"] = f"preserved_with_suffix:{collision_kind}"
                        summary["counts"]["conflicts"] += 1
                    summary["items"].append(entry)
                    manifest_entries.append(entry)
        except Exception as exc:
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
            if tmp_path is not None:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass
            # Symlink / path-escape at destination should be categorized as conflict if symlink.
            if isinstance(exc, FormatError) and "symlink" in str(exc).lower():
                summary["counts"]["conflicts"] += 1
                summary["items"].append(
                    {"source": str(src), "status": "conflict", "reason": str(exc)}
                )
            else:
                bucket, rec = _classify_exception(src, exc)
                summary["counts"][bucket] += 1
                summary["items"].append(rec)

    if manifest_entries:
        manifest_path = _write_manifest_atomic(output_root, manifest_entries)
        summary["manifest_path"] = str(manifest_path)

    return summary


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def _print_human_summary(summary: dict[str, Any]) -> None:
    cmd = summary["command"]
    c = summary["counts"]
    if cmd == "inspect":
        print("Note: inspect authenticates headers/metadata only; file body integrity is NOT verified.")
    for item in summary["items"]:
        status = item.get("status", "unknown")
        src = item.get("source", "")
        if status in {"ok_header", "verified"}:
            print(
                f"[{status}] {src} -> {item.get('workspace_relpath')} "
                f"(key={item.get('key_id')}, size={item.get('plain_size')})"
            )
        elif status in {"decrypted", "renamed_duplicate"}:
            print(
                f"[{status}] {src} -> {item.get('restored_path')} "
                f"(logical={item.get('logical_path')}, key={item.get('key_id')})"
            )
        elif status == "missing_key":
            print(f"[missing_key] {src} (key_id={item.get('key_id')})")
        else:
            print(f"[{status}] {src} ({item.get('reason', '')})")

    print(
        f"Summary ({cmd}): ok={c['ok']} renamed_duplicates={c['renamed_duplicates']} "
        f"missing_key={c['missing_key']} corrupt={c['corrupt']} "
        f"unsupported_version={c['unsupported_version']} legacy_x25519={c['legacy_x25519']} "
        f"conflicts={c['conflicts']}"
    )
    if summary.get("manifest_path"):
        print(f"Conflict/duplicate manifest written to: {summary['manifest_path']}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cgs_decrypt.py",
        description="Standalone offline inspect/verify/decrypt tool for .cgsenc v1 containers.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    for name in ("inspect", "verify", "decrypt"):
        sp = sub.add_parser(name, help=f"{name.capitalize()} .cgsenc v1 container(s)")
        sp.add_argument(
            "--key-file",
            action="append",
            default=[],
            dest="key_files",
            help="Path to a CGS-VAULT-KEY-1 JSON backup file (repeatable for multi-version keys).",
        )
        sp.add_argument(
            "--input",
            required=True,
            help="Input .cgsenc file or directory.",
        )
        if name == "decrypt":
            sp.add_argument(
                "--output",
                required=True,
                help="Output root directory for restored plaintext files.",
            )
        sp.add_argument(
            "--json",
            action="store_true",
            dest="as_json",
            help="Emit machine-readable JSON summary to stdout.",
        )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command in {"verify", "decrypt"} and not args.key_files:
        print(f"Error: --key-file is required for '{args.command}'", file=sys.stderr)
        return 2

    try:
        keyring = load_keyring(args.key_files)
    except InvalidKeyError as exc:
        print(f"Error loading key file: {exc}", file=sys.stderr)
        return 2

    input_path = Path(args.input)
    try:
        if args.command == "inspect":
            summary = run_inspect(input_path, keyring)
        elif args.command == "verify":
            summary = run_verify(input_path, keyring)
        else:
            summary = run_decrypt(input_path, Path(args.output), keyring)
    except CgsError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    if args.as_json:
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    else:
        _print_human_summary(summary)
    return _exit_code_for_summary(summary)


if __name__ == "__main__":
    sys.exit(main())
