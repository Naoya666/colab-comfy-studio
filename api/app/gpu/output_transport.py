"""Creation-mode output transport settings and optional X25519 + AES-256-GCM E2EE.

Controls how generated media artifacts are transferred from Colab instances to
the VPS in Creation mode (`mcp-chunks-v1`):

- ``binary`` (default): existing plaintext chunk transfer over TLS/WSS.
- ``e2ee``: per-execution X25519 ephemeral key agreement + HKDF-SHA256 +
  chunked AES-256-GCM encryption on Colab, decrypted and SHA-256 verified on
  the VPS before committing to LocalArtifactStore.

Only the X25519 public key crosses the Colab control plane in the job payload;
the per-execution private key stays encrypted at rest on the VPS and is
scrubbed once decryption succeeds or the execution terminates.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import re
from functools import wraps
from pathlib import Path
from typing import Any

from app.config import settings
from app.db import utc_isoformat, utcnow
from app.filelocks import file_lock
from app.security import decrypt_secret, encrypt_secret

log = logging.getLogger("studio.output_transport")

SETTINGS_PREFIX = "creation-output-transport:"
BINARY = "binary"
E2EE = "e2ee"
VALID_MODES = (BINARY, E2EE)
DEFAULT_MODE = BINARY

E2EE_SCHEME = "x25519-aes256gcm-v1"
E2EE_DEFAULT_CHUNK_SIZE = 1024 * 1024
E2EE_MIN_CHUNK_SIZE = 1024
E2EE_MAX_CHUNK_SIZE = 8 * 1024 * 1024
E2EE_GCM_TAG_BYTES = 16
E2EE_NONCE_PREFIX_BYTES = 8
E2EE_PUBKEY_BYTES = 32
E2EE_INFO_PREFIX = "colab-comfy-studio:e2ee:v1"

_ID_RE = re.compile(r"^[a-f0-9]{32}$")
_SHA256_RE = re.compile(r"^[a-f0-9]{64}$")


class OutputE2EEError(ValueError):
    """Raised when E2EE parameters, ciphertext, or authentication tags are invalid."""


def _base_store(store):
    return store.store if hasattr(store, "store") else store


def _settings_record_id(owner_id: str) -> str:
    return f"{SETTINGS_PREFIX}{owner_id}"


def e2ee_crypto_supported() -> bool:
    """Return True when the local Python cryptography stack supports X25519 + AES-256-GCM."""
    try:
        from cryptography.hazmat.primitives import hashes
        from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        from cryptography.hazmat.primitives.kdf.hkdf import HKDF

        priv = X25519PrivateKey.generate()
        pub = priv.public_key()
        shared = priv.exchange(pub)
        key = HKDF(algorithm=hashes.SHA256(), length=32, salt=b"probe", info=b"probe").derive(shared)
        AESGCM(key).encrypt(b"\x00" * 12, b"ok", b"")
        return True
    except Exception:
        return False


def e2ee_available() -> bool:
    """Return True when both crypto primitives and ENCRYPTION_KEY are ready."""
    return bool(settings.encryption_key) and e2ee_crypto_supported()


def drive_storage_enabled() -> bool:
    return os.getenv("GPU_STORAGE", "local").strip().lower() == "drive"


def normalize_mode(value: Any, *, default: str = DEFAULT_MODE) -> str:
    if isinstance(value, str):
        cleaned = value.strip().lower()
        if cleaned in VALID_MODES:
            return cleaned
    return default


def validate_mode(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError("传输方式必须为 binary（默认传输）或 e2ee（端到端加密传输）")
    cleaned = value.strip().lower()
    if cleaned not in VALID_MODES:
        raise ValueError("传输方式必须为 binary（默认传输）或 e2ee（端到端加密传输）")
    return cleaned


def _get_row(base, record_id: str, owner_id: str) -> dict | None:
    if base is None or not hasattr(base, "get"):
        return None
    try:
        try:
            row = base.get("settings", record_id, owner_id)
        except TypeError:
            row = base.get("settings", record_id)
    except Exception:
        return None
    return row if isinstance(row, dict) else None


def creation_output_transport_settings(store, owner_id: str) -> dict[str, Any]:
    base = _base_store(store)
    row = _get_row(base, _settings_record_id(owner_id), owner_id)
    mode = normalize_mode((row or {}).get("mode"))
    updated_at = (row or {}).get("updated_at")
    return {
        "mode": mode,
        "default": DEFAULT_MODE,
        "e2ee_available": e2ee_available(),
        "drive_storage_enabled": drive_storage_enabled(),
        "updated_at": updated_at if isinstance(updated_at, str) and updated_at else None,
    }


def get_creation_output_transport(store, owner_id: str) -> str:
    return creation_output_transport_settings(store, owner_id)["mode"]


def save_creation_output_transport_settings(store, owner_id: str, mode: Any) -> dict[str, Any]:
    validated = validate_mode(mode)
    if validated == E2EE and not e2ee_available():
        raise ValueError("端到端加密传输需要配置 ENCRYPTION_KEY 且当前运行环境支持 X25519 / AES-GCM")
    base = _base_store(store)
    record_id = _settings_record_id(owner_id)
    now_iso = utc_isoformat(utcnow())
    payload = {
        "kind": "creation_output_transport",
        "mode": validated,
        "updated_at": now_iso,
    }

    def _persist() -> None:
        existing = _get_row(base, record_id, owner_id)
        if existing:
            base.update("settings", record_id, payload, owner_id)
        else:
            base.create("settings", owner_id, payload, record_id=record_id)

    if hasattr(base, "dispatch_lock"):
        with base.dispatch_lock() as acquired:
            if not acquired:
                raise RuntimeError("调度正在同步，请稍后重试保存创作模式传输设置")
            _persist()
    else:
        _persist()

    return creation_output_transport_settings(base, owner_id)


def should_encrypt_creation_outputs(job: dict | None, mode: str) -> bool:
    """Return True when this job is a Creation-mode job eligible for E2EE output transfer."""
    if mode != E2EE or not isinstance(job, dict):
        return False
    if job.get("job_kind") == "image_reverse" or job.get("prep"):
        return False
    snapshot = job.get("snapshot")
    if isinstance(snapshot, dict):
        if snapshot.get("native_comfy") or snapshot.get("system_smoke") or snapshot.get("prep"):
            return False
    return True


def expected_ciphertext_size(plain_size: int, chunk_size: int) -> int:
    if (
        type(plain_size) is not int
        or type(chunk_size) is not int
        or plain_size <= 0
        or not E2EE_MIN_CHUNK_SIZE <= chunk_size <= E2EE_MAX_CHUNK_SIZE
    ):
        raise OutputE2EEError("invalid plaintext or chunk size")
    num_chunks = (plain_size + chunk_size - 1) // chunk_size
    return plain_size + num_chunks * E2EE_GCM_TAG_BYTES


def validate_output_e2ee_request(config: Any) -> dict[str, Any]:
    """Validate the public E2EE config placed into a worker payload."""
    if not isinstance(config, dict):
        raise OutputE2EEError("output_e2ee must be an object")
    if config.get("scheme") != E2EE_SCHEME:
        raise OutputE2EEError("unsupported output_e2ee scheme")
    raw_pub = config.get("recipient_pubkey")
    if not isinstance(raw_pub, str) or not raw_pub:
        raise OutputE2EEError("missing output_e2ee recipient_pubkey")
    try:
        pub_bytes = base64.b64decode(raw_pub, validate=True)
    except (ValueError, TypeError) as exc:
        raise OutputE2EEError("invalid output_e2ee recipient_pubkey encoding") from exc
    if len(pub_bytes) != E2EE_PUBKEY_BYTES:
        raise OutputE2EEError("invalid output_e2ee recipient_pubkey length")
    chunk_size = config.get("chunk_size", E2EE_DEFAULT_CHUNK_SIZE)
    if type(chunk_size) is not int or not E2EE_MIN_CHUNK_SIZE <= chunk_size <= E2EE_MAX_CHUNK_SIZE:
        raise OutputE2EEError("invalid output_e2ee chunk_size")
    return {
        "scheme": E2EE_SCHEME,
        "recipient_pubkey": base64.b64encode(pub_bytes).decode("ascii"),
        "chunk_size": chunk_size,
    }


def validate_artifact_e2ee_meta(meta: Any, plain_size: int) -> dict[str, Any]:
    """Validate per-artifact E2EE metadata returned from Colab meta.json."""
    if not isinstance(meta, dict):
        raise OutputE2EEError("artifact e2ee metadata must be an object")
    if meta.get("scheme") != E2EE_SCHEME:
        raise OutputE2EEError("unsupported artifact e2ee scheme")
    eph_b64 = meta.get("ephemeral_pubkey")
    nonce_b64 = meta.get("nonce_prefix")
    chunk_size = meta.get("chunk_size")
    cipher_size = meta.get("ciphertext_size")
    cipher_sha = meta.get("ciphertext_sha256")
    if not isinstance(eph_b64, str) or not isinstance(nonce_b64, str):
        raise OutputE2EEError("missing artifact e2ee key material")
    try:
        eph_bytes = base64.b64decode(eph_b64, validate=True)
        nonce_bytes = base64.b64decode(nonce_b64, validate=True)
    except (ValueError, TypeError) as exc:
        raise OutputE2EEError("invalid artifact e2ee base64 encoding") from exc
    if len(eph_bytes) != E2EE_PUBKEY_BYTES or len(nonce_bytes) != E2EE_NONCE_PREFIX_BYTES:
        raise OutputE2EEError("invalid artifact e2ee key or nonce length")
    if type(chunk_size) is not int or not E2EE_MIN_CHUNK_SIZE <= chunk_size <= E2EE_MAX_CHUNK_SIZE:
        raise OutputE2EEError("invalid artifact e2ee chunk_size")
    expected_size = expected_ciphertext_size(plain_size, chunk_size)
    if type(cipher_size) is not int or cipher_size != expected_size:
        raise OutputE2EEError("artifact ciphertext_size mismatch")
    if not isinstance(cipher_sha, str) or not _SHA256_RE.fullmatch(cipher_sha):
        raise OutputE2EEError("invalid artifact ciphertext_sha256")
    return {
        "scheme": E2EE_SCHEME,
        "ephemeral_pubkey": eph_bytes,
        "nonce_prefix": nonce_bytes,
        "chunk_size": chunk_size,
        "ciphertext_size": cipher_size,
        "ciphertext_sha256": cipher_sha,
    }


def _derive_aes_key(
    shared_secret: bytes,
    recipient_pub_raw: bytes,
    ephemeral_pub_raw: bytes,
    owner_id: str,
    execution_id: str,
    filename: str,
) -> bytes:
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF

    salt = recipient_pub_raw + ephemeral_pub_raw
    info = f"{E2EE_INFO_PREFIX}:{owner_id}:{execution_id}:{filename}".encode("utf-8")
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=salt, info=info).derive(shared_secret)


def generate_recipient_keypair() -> tuple[bytes, str]:
    """Generate a fresh X25519 keypair, returning ``(raw_private_32bytes, pubkey_b64)``."""
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey

    priv = X25519PrivateKey.generate()
    priv_raw = priv.private_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PrivateFormat.Raw,
        encryption_algorithm=serialization.NoEncryption(),
    )
    pub_raw = priv.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    return priv_raw, base64.b64encode(pub_raw).decode("ascii")


def ensure_execution_e2ee_keypair(repo, owner_id: str, execution_id: str) -> dict[str, Any]:
    """Create or reuse the per-execution X25519 keypair, storing private key encrypted in DB."""
    if repo is None or not owner_id or not execution_id:
        raise OutputE2EEError("missing execution context for E2EE keypair")
    execution = repo.get("executions", execution_id, owner_id)
    if not isinstance(execution, dict):
        raise OutputE2EEError("execution record not found for E2EE keypair")
    if (
        execution.get("output_transport_mode") == E2EE
        and execution.get("e2ee_scheme") == E2EE_SCHEME
        and isinstance(execution.get("e2ee_pubkey_b64"), str)
        and isinstance(execution.get("e2ee_privkey_enc"), str)
    ):
        return validate_output_e2ee_request(
            {
                "scheme": E2EE_SCHEME,
                "recipient_pubkey": execution["e2ee_pubkey_b64"],
                "chunk_size": E2EE_DEFAULT_CHUNK_SIZE,
            }
        )
    priv_raw, pub_b64 = generate_recipient_keypair()
    priv_enc = encrypt_secret(base64.b64encode(priv_raw).decode("ascii"))
    repo.update(
        "executions",
        execution_id,
        {
            "output_transport_mode": E2EE,
            "e2ee_scheme": E2EE_SCHEME,
            "e2ee_pubkey_b64": pub_b64,
            "e2ee_privkey_enc": priv_enc,
        },
        owner_id,
    )
    return {
        "scheme": E2EE_SCHEME,
        "recipient_pubkey": pub_b64,
        "chunk_size": E2EE_DEFAULT_CHUNK_SIZE,
    }


def execution_expects_e2ee(repo, owner_id: str, execution_id: str, job: dict | None = None) -> bool:
    """Return True if this execution was started with Creation E2EE enabled."""
    if isinstance(job, dict) and job.get("output_transport_mode") == E2EE:
        return True
    if repo is None or not hasattr(repo, "get") or not owner_id or not execution_id:
        return False
    try:
        execution = repo.get("executions", execution_id, owner_id)
    except Exception:
        return False
    return isinstance(execution, dict) and execution.get("output_transport_mode") == E2EE


def load_execution_e2ee_private_key(
    repo,
    owner_id: str,
    execution_id: str,
    *,
    fallback_privkey_raw: bytes | None = None,
) -> tuple[bytes, bytes]:
    """Load ``(priv_raw, pub_raw)`` for an E2EE execution, validating public key consistency."""
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey

    priv_raw: bytes | None = None
    expected_pub_raw: bytes | None = None

    if fallback_privkey_raw is not None:
        priv_raw = fallback_privkey_raw
    elif repo is not None and hasattr(repo, "get"):
        execution = repo.get("executions", execution_id, owner_id)
        if not isinstance(execution, dict):
            raise OutputE2EEError("E2EE execution record not found")
        priv_enc = execution.get("e2ee_privkey_enc")
        if not isinstance(priv_enc, str) or not priv_enc:
            raise OutputE2EEError("E2EE execution private key unavailable or already scrubbed")
        try:
            priv_raw = base64.b64decode(decrypt_secret(priv_enc), validate=True)
        except Exception as exc:
            raise OutputE2EEError("failed to decrypt E2EE execution private key") from exc
        pub_b64 = execution.get("e2ee_pubkey_b64")
        if isinstance(pub_b64, str) and pub_b64:
            try:
                expected_pub_raw = base64.b64decode(pub_b64, validate=True)
            except (ValueError, TypeError) as exc:
                raise OutputE2EEError("corrupted E2EE execution public key") from exc

    if not isinstance(priv_raw, bytes) or len(priv_raw) != E2EE_PUBKEY_BYTES:
        raise OutputE2EEError("invalid E2EE execution private key")
    priv = X25519PrivateKey.from_private_bytes(priv_raw)
    pub_raw = priv.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    if expected_pub_raw is not None and pub_raw != expected_pub_raw:
        raise OutputE2EEError("E2EE execution keypair mismatch")
    return priv_raw, pub_raw


def scrub_execution_e2ee_private_key(repo, owner_id: str, execution_id: str | None) -> None:
    """Clear the encrypted per-execution private key once it is no longer needed."""
    if repo is None or not hasattr(repo, "get") or not owner_id or not execution_id:
        return
    try:
        execution = repo.get("executions", execution_id, owner_id)
        if isinstance(execution, dict) and execution.get("e2ee_privkey_enc") is not None:
            repo.update("executions", execution_id, {"e2ee_privkey_enc": None}, owner_id)
    except Exception:
        log.debug("best-effort E2EE private key scrub skipped for execution=%s", execution_id)


def decrypt_ciphertext_file_to_artifact_store(
    *,
    cipher_path: Path,
    objects: Any,
    key: str,
    owner_id: str,
    execution_id: str,
    filename: str,
    plain_size: int,
    e2ee_meta: dict[str, Any],
    recipient_priv_raw: bytes,
    recipient_pub_raw: bytes,
) -> None:
    """Verify ciphertext digest, decrypt chunked AES-256-GCM stream, and write plaintext to LocalArtifactStore."""
    from cryptography.exceptions import InvalidTag
    from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    validated = validate_artifact_e2ee_meta(e2ee_meta, plain_size)
    chunk_size = validated["chunk_size"]
    cipher_size = validated["ciphertext_size"]
    expected_cipher_sha = validated["ciphertext_sha256"]
    nonce_prefix = validated["nonce_prefix"]
    eph_pub_raw = validated["ephemeral_pubkey"]

    if not cipher_path.is_file() or cipher_path.stat().st_size != cipher_size:
        raise OutputE2EEError("staged ciphertext size mismatch")

    actual_cipher_sha = hashlib.sha256()
    with cipher_path.open("rb") as fh:
        while block := fh.read(1024 * 1024):
            actual_cipher_sha.update(block)
    if actual_cipher_sha.hexdigest() != expected_cipher_sha:
        raise OutputE2EEError("staged ciphertext checksum mismatch")

    priv = X25519PrivateKey.from_private_bytes(recipient_priv_raw)
    shared = priv.exchange(X25519PublicKey.from_public_bytes(eph_pub_raw))
    aes_key = _derive_aes_key(shared, recipient_pub_raw, eph_pub_raw, owner_id, execution_id, filename)
    aead = AESGCM(aes_key)

    num_chunks = (plain_size + chunk_size - 1) // chunk_size
    plain_offset = 0
    with cipher_path.open("rb") as fh:
        for chunk_index in range(num_chunks):
            remaining = plain_size - plain_offset
            expected_plain_len = min(chunk_size, remaining)
            expected_ct_len = expected_plain_len + E2EE_GCM_TAG_BYTES
            ct_chunk = fh.read(expected_ct_len)
            if len(ct_chunk) != expected_ct_len:
                raise OutputE2EEError("truncated ciphertext chunk")
            is_final = 1 if chunk_index == num_chunks - 1 else 0
            nonce = nonce_prefix + chunk_index.to_bytes(4, "big")
            aad = f"{execution_id}:{filename}:{chunk_index}:{is_final}".encode("utf-8")
            try:
                plain_chunk = aead.decrypt(nonce, ct_chunk, aad)
            except InvalidTag as exc:
                raise OutputE2EEError("E2EE artifact authentication failed") from exc
            if len(plain_chunk) != expected_plain_len:
                raise OutputE2EEError("decrypted chunk length mismatch")
            objects.append(key, owner_id, execution_id, plain_offset, plain_chunk)
            plain_offset += len(plain_chunk)
        if fh.read(1):
            raise OutputE2EEError("unexpected trailing ciphertext bytes")


def _locked_staging(method):
    @wraps(method)
    def call(self, *args, **kwargs):
        lock_path = self.root / ".e2ee-staging.lock"
        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0), 0o600)
        with os.fdopen(fd, "a+b") as handle:
            with file_lock(handle):
                return method(self, *args, **kwargs)

    return call


class CipherStagingStore:
    """Resumable owner-bound ciphertext staging alongside LocalArtifactStore.

    Exposes ``append(key, owner, execution, offset, chunk)`` with the same
    signature as ``LocalArtifactStore`` so ``_stream_tunnel_artifact_chunks``
    can stream encrypted bytes directly without duplicating transport logic.
    """

    chunk_limit = 8 * 1024 * 1024

    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str, suffix: str) -> Path:
        if not isinstance(key, str) or not _ID_RE.fullmatch(key):
            raise OutputE2EEError("invalid ciphertext staging key")
        path = self.root / (key + suffix)
        if path.is_symlink() or path.resolve().parent != self.root:
            raise OutputE2EEError("ciphertext staging path escaped root")
        return path

    def _load(self, key: str, owner: str, execution: str) -> dict[str, Any]:
        meta = json.loads(self._path(key, ".e2ee.json").read_text(encoding="utf-8"))
        if meta.get("owner_id") != owner or meta.get("execution_id") != execution:
            raise OutputE2EEError("ciphertext staging ownership mismatch")
        return meta

    def _save(self, key: str, value: dict[str, Any]) -> None:
        temp = self._path(key, ".e2ee.tmp")
        with temp.open("w", encoding="utf-8") as handle:
            json.dump(value, handle, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        temp.replace(self._path(key, ".e2ee.json"))

    @_locked_staging
    def begin(self, key: str, owner: str, execution: str, ciphertext_size: int, ciphertext_sha256: str) -> Path:
        if type(ciphertext_size) is not int or ciphertext_size <= 0 or not _SHA256_RE.fullmatch(ciphertext_sha256):
            raise OutputE2EEError("invalid ciphertext staging parameters")
        meta_path = self._path(key, ".e2ee.json")
        data_path = self._path(key, ".e2ee.bin")
        expected = {
            "owner_id": owner,
            "execution_id": execution,
            "ciphertext_size": ciphertext_size,
            "ciphertext_sha256": ciphertext_sha256,
        }
        if meta_path.exists():
            existing = self._load(key, owner, execution)
            if any(existing.get(k) != expected[k] for k in expected):
                raise OutputE2EEError("ciphertext staging idempotency conflict")
            data_path.touch(exist_ok=True)
            return data_path
        data_path.touch(exist_ok=True)
        self._save(key, expected)
        return data_path

    @_locked_staging
    def offset(self, key: str, owner: str, execution: str) -> int:
        self._load(key, owner, execution)
        return self._path(key, ".e2ee.bin").stat().st_size

    @_locked_staging
    def append(self, key: str, owner: str, execution: str, offset: int, chunk: bytes) -> int:
        meta = self._load(key, owner, execution)
        if not isinstance(chunk, bytes) or not chunk or len(chunk) > self.chunk_limit:
            raise OutputE2EEError("invalid ciphertext chunk")
        path = self._path(key, ".e2ee.bin")
        current = path.stat().st_size
        if offset < 0 or offset + len(chunk) > meta["ciphertext_size"]:
            raise OutputE2EEError("ciphertext chunk out of bounds")
        with path.open("r+b") as handle:
            if offset < current:
                handle.seek(offset)
                if handle.read(len(chunk)) == chunk:
                    return current
                raise OutputE2EEError("ciphertext chunk replay conflict")
            if offset != current:
                raise OutputE2EEError("unexpected ciphertext upload offset")
            handle.seek(offset)
            handle.write(chunk)
            handle.flush()
            os.fsync(handle.fileno())
        return offset + len(chunk)

    @_locked_staging
    def cleanup(self, key: str) -> None:
        for suffix in (".e2ee.bin", ".e2ee.json", ".e2ee.tmp"):
            try:
                path = self._path(key, suffix)
                path.unlink(missing_ok=True)
            except (OutputE2EEError, OSError):
                pass

    @_locked_staging
    def cleanup_execution(self, owner: str, execution: str) -> int:
        """Remove all staged ciphertext files belonging to ``(owner, execution)``."""
        if not owner or not execution or not self.root.is_dir():
            return 0
        removed = 0
        for entry in list(self.root.iterdir()):
            if entry.is_symlink() or not entry.is_file() or not entry.name.endswith(".e2ee.json"):
                continue
            key = entry.name[: -len(".e2ee.json")]
            if not _ID_RE.fullmatch(key):
                continue
            try:
                meta = json.loads(entry.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(meta, dict) or meta.get("owner_id") != owner or meta.get("execution_id") != execution:
                continue
            for suffix in (".e2ee.bin", ".e2ee.tmp", ".e2ee.json"):
                try:
                    path = self._path(key, suffix)
                    if path.exists():
                        path.unlink(missing_ok=True)
                        removed += 1
                except (OutputE2EEError, OSError):
                    pass
        return removed


def cleanup_execution_e2ee_staging(owner_id: str, execution_id: str | None, root: Path | None = None) -> int:
    """Best-effort cleanup of staged E2EE ciphertext files for a terminated execution."""
    if not owner_id or not execution_id:
        return 0
    staging_root = Path(root) if root is not None else (settings.data_dir / "assets" / "artifacts")
    if not staging_root.is_dir() or staging_root.is_symlink():
        return 0
    try:
        return CipherStagingStore(staging_root).cleanup_execution(owner_id, execution_id)
    except Exception:
        log.debug("best-effort E2EE staging cleanup skipped for execution=%s", execution_id)
        return 0
