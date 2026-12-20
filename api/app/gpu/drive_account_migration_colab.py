"""Colab CPU exclusive relay orchestration, confidential secret channel, and eligibility for
cross-account Google Drive migration (Phase 3).

Specification: ``docs/specs/GOOGLE_DRIVE_CROSS_ACCOUNT_MIGRATION.md`` (§2.3, §3.3, §4.2,
§6.1–§6.3, §7.2, §8; test cases T05, T10, T11).

Key security & isolation invariants:
- Exclusive CPU runtime: allocates a fresh ``VARIANT_CPU`` instance strictly bound to
  ``(owner_id, job_id, lease_epoch)`` with ``model_transfer=False``, ``migration_relay=True``,
  and ``retention_mode="save"``. NEVER reuses idle model-transfer instances and NEVER leaves
  relay instances in ``retained_idle``.
- Rejects ``external_adopted`` runtimes and ``execute_code``-only backends lacking a controlled
  Colab CLI-tunnel Jupyter WSS ``stdin`` confidential channel.
- Pinned single Colab account per job/preview: auto-selection prefers qualified Target B and
  excludes Source A; manual selection validates eligibility. NEVER rotates across accounts.
- Strict secret boundaries (§3.3):
  * NEVER delivers Source/Target Refresh Tokens or Target B Access Token.
  * Delivers Source A short-lived Access Token + minimal per-file master keys ONLY in Stage 1:
    - ``plain_copy`` / ``cipher_passthrough``: ZERO master keys.
    - ``seal_plaintext``: ONLY Target B's backup-confirmed active master key.
    - ``reencrypt_ciphertext``: ONLY the current file's Source A read key + Target B's active key.
  * Delivers Target B's single-file resumable upload session URI ONLY in Stage 2 (ZERO tokens/keys).
  * All secrets travel strictly via single-use ``StdinSecretDelivery`` (``password=True``) ->
    anonymous pipe FD (``--secrets-fd``), never touching code, argv, env, disk, or logs.
- Pause / finish / cancel / credential revoke / lease loss immediately stops secret delivery and
  destroys the CPU instance; if remote deletion is unconfirmed, records ``pending_instance_reconcile``
  and blocks allocating any concurrent replacement worker.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import io
import json
import logging
import os
import re
import time
import uuid
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.errors import APIError

from . import ccu, drive_crypto, native_admission
from .account_health import account_allows_allocation_spec, colab_account_eligibility
from .colab import (
    STDIN_SECRET_PROMPT_PREFIX,
    ColabError,
    StdinSecretDeliveryError,
    runtime_status,
)
from .compute import GpuConfig, default_provider_factory
from .cu_guard import CuGuardService
from .drive import DriveStorage
from .drive_account_migration_worker import (
    MIGRATION_RELAY_PROTOCOL_VERSION,
    MIGRATION_RELAY_SECRET_FORMAT,
    MIGRATION_RELAY_TOKEN_REFRESH_FORMAT,
)
from .drive_encryption_session import MAX_KEY_BUNDLE_BYTES
from .instances import POOL_CPU_TRANSFER
from .mcp import MCPError, MCPGPUExecutor
from .native_external_adoption import is_external_adopted
from .repository import Repository
from .specs import CPU_TRANSFER_SPEC_KEY as PREP_SPEC_KEY
from .specs import spec_key

log = logging.getLogger("studio.drive_account_migration.colab")

MIGRATION_COLAB_CPU_TOGGLE_ENV = "DRIVE_MIGRATION_COLAB_CPU_ENABLED"
MIGRATION_RELAY_ACTIVE_LEASE_SECONDS = 90 * 60
MIGRATION_RELAY_POLL_INTERVAL_SECONDS = 0.5
MIGRATION_RELAY_STAGE_TIMEOUT_SECONDS = 3 * 3600
MIGRATION_RELAY_MAX_CONSECUTIVE_ALLOC_FAILURES = 3
DEFAULT_COLAB_VM_SCRATCH_BUDGET_BYTES = 60 * 1024 * 1024 * 1024  # 60 GiB conservative Colab CPU disk budget
DEFAULT_UPLOAD_SESSION_LIFETIME_SECONDS = 7 * 24 * 3600  # 1 week (§3.3)

_HEX32_RE = re.compile(r"^[0-9a-f]{32}$")
_UUID4_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$")
_FORBIDDEN_PAYLOAD_KEYS = frozenset(
    {
        "access_token",
        "source_access_token",
        "target_access_token",
        "refresh_token",
        "source_refresh_token",
        "target_refresh_token",
        "encrypted_refresh_token",
        "upload_url",
        "target_upload_url",
        "upload_session_ref",
        "keys",
        "master_key",
        "master_keys",
        "drive_encryption_keys",
        "secret_payload",
    }
)
_POLL_SAFE_STATUS_FIELDS = (
    "state",
    "phase",
    "bytes",
    "total",
    "speed",
    "confirmed_offset",
    "upload_bytes_sent",
    "source_bytes_downloaded",
    "source_sha256",
    "source_md5",
    "plain_size",
    "plain_sha256",
    "target_size",
    "target_sha256",
    "target_md5",
    "target_key_id",
    "logical_relpath",
    "peak_colab_staging_bytes",
    "retry_count",
    "upload_result",
    "error_code",
    "error_message",
    "updated_at",
)


def is_colab_cpu_feature_toggle_enabled() -> bool:
    """Independent release toggle for §3.3 Colab CPU relay (defaults True when stage >= phase3)."""
    raw = os.getenv(MIGRATION_COLAB_CPU_TOGGLE_ENV)
    if raw is None or not raw.strip():
        return True
    return raw.strip().lower() not in {"0", "false", "no", "off", "disabled"}


def is_real_colab_runtime_available(*, allow_custom_provider: bool = False) -> bool:
    """Return True when real Colab runtime conditions are enabled (§3.3)."""
    if allow_custom_provider:
        return True
    if os.getenv("STUDIO_OFFLINE_TEST") == "1":
        return False
    return bool(GpuConfig.from_env().real_enabled)


def _validate_uuid4(value: str) -> str:
    cleaned = str(value or "").strip().lower()
    if not _UUID4_RE.fullmatch(cleaned):
        raise MCPError(f"非法的 execution_id：{value!r}")
    return cleaned


def _b64_json(data: Mapping[str, Any]) -> str:
    raw = json.dumps(data, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return base64.b64encode(raw).decode("ascii")


def _walk_payload(value: Any) -> Iterable[tuple[str | None, Any]]:
    if isinstance(value, Mapping):
        for k, v in value.items():
            yield str(k), v
            yield from _walk_payload(v)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield None, item
            yield from _walk_payload(item)


def assert_no_secrets_in_relay_payload(payload: Mapping[str, Any]) -> None:
    """Fail-closed check ensuring zero tokens, upload URLs, or master keys appear in payload."""
    for key, val in _walk_payload(payload):
        if key is not None and key.strip().lower() in _FORBIDDEN_PAYLOAD_KEYS:
            raise MCPError(f"迁移中转公开载荷严禁包含敏感字段：{key}")
        if isinstance(val, str):
            if (
                "uploadType=resumable" in val
                or "/upload/drive/v3/files" in val
                or "CGS-VAULT-KEY-1" in val
                or MIGRATION_RELAY_SECRET_FORMAT in val
                or MIGRATION_RELAY_TOKEN_REFRESH_FORMAT in val
            ):
                raise MCPError("迁移中转公开载荷检测到疑似会话 URI 或密钥内容，已阻断")


@dataclass(frozen=True)
class RelaySecretBundle:
    """In-memory single-use secret bundle for one Colab CPU migration worker invocation (§3.3).

    Strictly enforces:
    - Never carries Refresh Tokens or Target B Access Token.
    - Stage 1 (``stage_item``): carries ``source_access_token`` + minimal per-file ``keys``
      (ZERO keys for ``plain_copy``/``cipher_passthrough``; Target B active key only for
      ``seal_plaintext``; single Source A read key + Target B active key for ``reencrypt_ciphertext``).
    - Stage 2 (``upload_staged``): carries ``target_upload_url`` ONLY (ZERO tokens, ZERO keys).
    - Redacts ``__repr__`` and exposes ``secret_needles()`` for WSS echo detection and test audits.
    """

    lease_id: str
    execution_id: str
    job_id: str
    item_id: str
    attempt: int
    action: str
    crypto_op: str
    source_access_token: str | None = None
    target_upload_url: str | None = None
    source_key_id: str | None = None
    target_key_id: str | None = None
    keys: Mapping[str, bytes] | None = None

    def __repr__(self) -> str:
        key_count = len(self.keys) if self.keys else 0
        return (
            f"RelaySecretBundle(lease_id={self.lease_id!r}, execution_id={self.execution_id!r}, "
            f"action={self.action!r}, crypto_op={self.crypto_op!r}, key_count={key_count}, "
            f"secrets='<redacted>')"
        )

    def validate_boundaries(self) -> None:
        key_map = dict(self.keys or {})
        if self.action == "stage_item":
            if not self.source_access_token or not isinstance(self.source_access_token, str):
                raise APIError("MISSING_SOURCE_TOKEN", "云端暂存阶段缺少源账号短期读取令牌", 409)
            if self.target_upload_url:
                raise APIError("FORBIDDEN_SECRET_BOUNDARY", "云端暂存阶段严禁提前下发目标上传会话 URI", 409)
            if self.crypto_op in {"plain_copy", "cipher_passthrough"}:
                if key_map:
                    raise APIError(
                        "FORBIDDEN_KEY_DELIVERY",
                        "明文复制或密文透传模式严禁向 Colab CPU 实例下发主密钥",
                        409,
                    )
            elif self.crypto_op == "seal_plaintext":
                if not self.target_key_id or set(key_map.keys()) != {self.target_key_id}:
                    raise APIError(
                        "FORBIDDEN_KEY_DELIVERY",
                        "加密明文模式仅允许向 Colab CPU 实例下发目标活动密钥",
                        409,
                    )
            elif self.crypto_op == "reencrypt_ciphertext":
                if (
                    not self.source_key_id
                    or not self.target_key_id
                    or set(key_map.keys()) != {self.source_key_id, self.target_key_id}
                ):
                    raise APIError(
                        "FORBIDDEN_KEY_DELIVERY",
                        "重加密模式仅允许向 Colab CPU 实例下发当前文件所需的源读钥与目标活动密钥",
                        409,
                    )
            else:
                raise APIError("UNSUPPORTED_CRYPTO_OP", f"未知的加密操作：{self.crypto_op}", 409)

            for kid, mk in key_map.items():
                if not _HEX32_RE.fullmatch(kid) or not isinstance(mk, (bytes, bytearray)) or len(mk) != 32:
                    raise APIError("INVALID_KEY_MATERIAL", "待下发主密钥格式或长度无效", 500)
                if drive_crypto.compute_key_id(bytes(mk)).hex() != kid:
                    raise APIError("INVALID_KEY_MATERIAL", "待下发主密钥指纹不匹配", 500)

        elif self.action == "upload_staged":
            if not self.target_upload_url or not isinstance(self.target_upload_url, str):
                raise APIError("MISSING_UPLOAD_URI", "云端上传阶段缺少目标单文件上传会话 URI", 409)
            if self.source_access_token:
                raise APIError("FORBIDDEN_SECRET_BOUNDARY", "云端上传阶段严禁下发源盘访问令牌", 409)
            if key_map:
                raise APIError("FORBIDDEN_KEY_DELIVERY", "云端上传阶段严禁下发任何主密钥", 409)
        else:
            raise APIError("VALIDATION_ERROR", f"未知的云端中转阶段：{self.action}", 422)

    def secret_needles(self) -> tuple[str, ...]:
        needles: list[str] = []
        if self.source_access_token:
            needles.append(self.source_access_token)
        if self.target_upload_url:
            needles.append(self.target_upload_url)
        for raw_mk in (self.keys or {}).values():
            if isinstance(raw_mk, (bytes, bytearray)) and len(raw_mk) == 32:
                needles.append(drive_crypto.encode_key_b64url(bytes(raw_mk)))
                needles.append(bytes(raw_mk).hex())
        return tuple(dict.fromkeys(n for n in needles if n))

    def contains_secret_material(self, data: str | bytes | bytearray) -> bool:
        if isinstance(data, (bytes, bytearray)):
            raw_b = bytes(data)
            for raw_mk in (self.keys or {}).values():
                if isinstance(raw_mk, (bytes, bytearray)) and len(raw_mk) == 32 and bytes(raw_mk) in raw_b:
                    return True
            for needle in self.secret_needles():
                if needle.encode("utf-8") in raw_b:
                    return True
            return False
        text = str(data)
        return any(needle in text for needle in self.secret_needles())

    def to_wire_json(self) -> str:
        self.validate_boundaries()
        encoded_keys = {
            kid: drive_crypto.encode_key_b64url(bytes(mk))
            for kid, mk in sorted((self.keys or {}).items())
        }
        doc: dict[str, Any] = {
            "format": MIGRATION_RELAY_SECRET_FORMAT,
            "protocol_version": MIGRATION_RELAY_PROTOCOL_VERSION,
            "lease_id": self.lease_id,
            "execution_id": self.execution_id,
            "job_id": self.job_id,
            "item_id": self.item_id,
            "attempt": int(self.attempt),
            "keys": encoded_keys,
        }
        if self.source_access_token is not None:
            doc["source_access_token"] = self.source_access_token
        if self.target_upload_url is not None:
            doc["target_upload_url"] = self.target_upload_url
        wire = json.dumps(doc, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
        if len(wire.encode("utf-8")) > MAX_KEY_BUNDLE_BYTES:
            raise APIError("RELAY_SECRET_BUNDLE_TOO_LARGE", "保密通道载荷超出匿名管道容量上限", 409)
        return wire


# ---------------------------------------------------------------------------
# Trusted Remote Bootstrap, Token Refresh, Poll, Cancel & Cleanup Code
# ---------------------------------------------------------------------------


def build_account_migration_relay_bootstrap_code(
    execution_id: str,
    payload: Mapping[str, Any],
    *,
    secret_delivery_prompt: str,
    worker_source: str | None = None,
) -> str:
    """Build fixed trusted Colab bootstrap code for a migration relay execution (§3.3).

    Never embeds tokens, upload session URIs, or master keys in code or disk files.
    Receives the secret bundle via ``getpass.getpass(secret_delivery_prompt)`` (Jupyter WSS
    ``password=True``) inside a local function scope and immediately pipes it into
    ``drive_account_migration_worker.py --secrets-fd <fd>``.
    """
    exec_id = _validate_uuid4(execution_id)
    if not isinstance(payload, Mapping):
        raise MCPError("迁移中转 payload 必须为对象")
    assert_no_secrets_in_relay_payload(payload)

    if not isinstance(secret_delivery_prompt, str) or not secret_delivery_prompt.startswith(
        f"{STDIN_SECRET_PROMPT_PREFIX}:"
    ):
        raise MCPError("迁移中转启动缺少合法的一次性 stdin 挑战提示")

    if worker_source is None:
        worker_source = Path(__file__).with_name("drive_account_migration_worker.py").read_text(encoding="utf-8")
    if (
        not worker_source
        or "MIGRATION_RELAY_PROTOCOL_VERSION = 1" not in worker_source
        or "--secrets-fd" not in worker_source
    ):
        raise MCPError("迁移中转 worker 源码缺少受控保密管道协议支持")

    crypto_bytes = Path(__file__).with_name("drive_crypto.py").read_bytes()
    crypto_b64 = base64.b64encode(crypto_bytes).decode("ascii")
    worker_b64 = base64.b64encode(worker_source.encode("utf-8")).decode("ascii")

    clean_payload = {**dict(payload), "execution_id": exec_id}
    assert_no_secrets_in_relay_payload(clean_payload)
    payload_b64 = _b64_json(clean_payload)
    requires_crypto = bool(clean_payload.get("requires_crypto", False))

    return f"""# Colab GPU Studio fixed trusted account-migration relay bootstrap; zero secrets embedded.
import base64 as _base64
import json as _json
import os as _os
from pathlib import Path as _Path
import subprocess as _subprocess
import sys as _sys

def _cgs_migration_relay_launch():
    import gc as _gc
    import getpass as _getpass

    _execution_id = {exec_id!r}
    _root = _Path("/content/ai-studio/account-migration")
    _root.mkdir(mode=0o700, parents=True, exist_ok=True)
    _os.chmod(_root, 0o700)
    _dir = _root / _execution_id
    _dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    _os.chmod(_dir, 0o700)
    _lock = _dir / ".worker.lock"
    _marker = _dir / "marker.json"
    _status = _dir / "status.json"
    _worker = _dir / "drive_account_migration_worker.py"
    _crypto = _dir / "drive_crypto.py"
    _payload = _dir / "payload.json"
    _log = _dir / "worker.log"
    _result = {{"execution_id": _execution_id, "directory": str(_dir), "started": False, "existing": False}}

    def _fail_closed(_code, _msg):
        try:
            _status.write_text(
                _json.dumps({{"execution_id": _execution_id, "state": "failed", "error_code": _code, "error_message": _msg}}, sort_keys=True),
                encoding="utf-8",
            )
        except OSError:
            pass
        _result.update({{"started": False, "error_code": _code, "error_message": _msg}})
        return _result

    if _marker.exists() or _status.exists() or _lock.exists():
        _result["existing"] = True
        return _result

    try:
        _lock.open("x").close()
    except FileExistsError:
        _result["existing"] = True
        return _result

    _crypto.write_bytes(_base64.b64decode({crypto_b64!r}))
    _worker.write_bytes(_base64.b64decode({worker_b64!r}))
    _payload.touch(mode=0o600)
    _payload.chmod(0o600)
    _payload.write_bytes(_base64.b64decode({payload_b64!r}))

    if {requires_crypto!r}:
        try:
            from cryptography.hazmat.primitives import hashes as _hashes
            from cryptography.hazmat.primitives.ciphers.aead import AESGCM as _AESGCM
            from cryptography.hazmat.primitives.kdf.hkdf import HKDF as _HKDF

            _pk = _HKDF(algorithm=_hashes.SHA256(), length=32, salt=b"\\x00" * 12, info=b"CGSENC/v1/probe").derive(b"\\x01" * 32)
            _ct = _AESGCM(_pk).encrypt(b"\\x00" * 12, b"ok", b"probe")
            if _AESGCM(_pk).decrypt(b"\\x00" * 12, _ct, b"probe") != b"ok":
                raise RuntimeError("AESGCM probe mismatch")
        except Exception as _exc:
            return _fail_closed("COLAB_CRYPTOGRAPHY_UNAVAILABLE", f"云端 Python 缺少兼容的 cryptography 依赖：{{type(_exc).__name__}}")

    _secret_raw = _getpass.getpass({secret_delivery_prompt!r})
    if not isinstance(_secret_raw, str) or not _secret_raw:
        _secret_raw = None
        return _fail_closed("SECRET_DELIVERY_FAILED", "受控保密通道未返回有效凭据或密钥载荷，已中止启动")
    _secret_bytes = _secret_raw.encode("utf-8")
    del _secret_raw

    _marker.write_text(_json.dumps({{"execution_id": _execution_id, "state": "reserved", "kind": "account_migration_relay"}}, sort_keys=True), encoding="utf-8")
    _kr, _kw = _os.pipe()
    _log_handle = _log.open("ab")
    try:
        _proc = _subprocess.Popen(
            [_sys.executable, str(_worker), "--secrets-fd", str(_kr), str(_payload)],
            cwd=str(_dir),
            stdin=_subprocess.DEVNULL,
            stdout=_log_handle,
            stderr=_subprocess.STDOUT,
            pass_fds=(_kr,),
            close_fds=True,
            shell=False,
            start_new_session=True,
        )
    except Exception:
        _os.close(_kw)
        raise
    finally:
        _os.close(_kr)
        _log_handle.close()

    _marker.write_text(_json.dumps({{"execution_id": _execution_id, "state": "launched", "kind": "account_migration_relay", "pid": _proc.pid}}, sort_keys=True), encoding="utf-8")
    try:
        with _os.fdopen(_kw, "wb") as _sf:
            _sf.write(_secret_bytes)
    finally:
        del _secret_bytes
        _gc.collect()
    _result.update({{"started": True, "pid": _proc.pid}})
    return _result

_cgs_relay_out = _cgs_migration_relay_launch()
del _cgs_migration_relay_launch
print(_json.dumps(_cgs_relay_out, separators=(",", ":")))
del _cgs_relay_out
"""


def build_account_migration_relay_token_refresh_code(
    target_execution_id: str,
    *,
    refresh_execution_id: str,
    secret_delivery_prompt: str,
) -> str:
    """Deliver a refreshed Source A access token via ``getpass`` directly into ``.token.fifo`` in RAM (§3.3)."""
    tgt_id = _validate_uuid4(target_execution_id)
    ref_id = _validate_uuid4(refresh_execution_id)
    if not isinstance(secret_delivery_prompt, str) or not secret_delivery_prompt.startswith(
        f"{STDIN_SECRET_PROMPT_PREFIX}:"
    ):
        raise MCPError("补发访问令牌缺少合法的一次性 stdin 挑战提示")

    return f"""# Colab GPU Studio controlled in-memory token refresh delivery; never writes to disk.
import gc as _gc
import getpass as _getpass
import json as _json
import os as _os
import stat as _stat
from pathlib import Path as _Path

def _cgs_deliver_refreshed_token():
    _tgt = {tgt_id!r}
    _ref = {ref_id!r}
    _fifo = _Path("/content/ai-studio/account-migration") / _tgt / ".token.fifo"
    _res = {{"execution_id": _ref, "target_execution_id": _tgt, "delivered": False}}
    if not _fifo.exists():
        _res["error_code"] = "FIFO_MISSING"
        return _res
    _st = _os.lstat(_fifo)
    if not _stat.S_ISFIFO(_st.st_mode):
        _res["error_code"] = "NOT_A_FIFO"
        return _res
    _raw = _getpass.getpass({secret_delivery_prompt!r})
    if not isinstance(_raw, str) or not _raw:
        _raw = None
        _res["error_code"] = "EMPTY_SECRET"
        return _res
    _data = _raw.encode("utf-8")
    del _raw
    _fd = -1
    try:
        _fd = _os.open(_fifo, _os.O_WRONLY | _os.O_NONBLOCK | getattr(_os, "O_NOFOLLOW", 0))
        _os.write(_fd, _data)
        _res["delivered"] = True
        return _res
    except OSError as _exc:
        _res["error_code"] = f"FIFO_WRITE_{{_exc.errno}}"
        return _res
    finally:
        if _fd >= 0:
            try:
                _os.close(_fd)
            except OSError:
                pass
        del _data
        _gc.collect()

_out = _cgs_deliver_refreshed_token()
del _cgs_deliver_refreshed_token
print(_json.dumps(_out, separators=(",", ":")))
del _out
"""


def build_account_migration_relay_poll_code(execution_id: str) -> str:
    """Read-only status probe for a Colab CPU migration relay execution."""
    exec_id = _validate_uuid4(execution_id)
    encoded = base64.b64encode(exec_id.encode("ascii")).decode("ascii")
    allowed_tuple = tuple(_POLL_SAFE_STATUS_FIELDS)
    return f"""# Colab GPU Studio read-only account-migration relay status probe.
import base64 as _base64
import json as _json
import os as _os
from pathlib import Path as _Path

_execution_id = _base64.b64decode({encoded!r}).decode("ascii")
_dir = _Path("/content/ai-studio/account-migration") / _execution_id
_status_path = _dir / "status.json"
_result = {{"execution_id": _execution_id, "state": "running"}}
if not _status_path.exists():
    _result["marker"] = (_dir / "marker.json").exists()
else:
    try:
        _status = _json.loads(_status_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        _status = None
    if isinstance(_status, dict):
        for _k in {allowed_tuple!r}:
            if _k in _status:
                _result[_k] = _status[_k]
if _result.get("state") in ("running", "starting", "reserved", "awaiting_token_refresh"):
    _marker_path = _dir / "marker.json"
    if _marker_path.is_file():
        try:
            _marker_data = _json.loads(_marker_path.read_text(encoding="utf-8"))
            _pid = _marker_data.get("pid")
        except (OSError, ValueError):
            _pid = None
        if type(_pid) is int and _pid > 0:
            try:
                _os.kill(_pid, 0)
                _proc_stat = _Path("/proc") / str(_pid) / "stat"
                _dead = _proc_stat.is_file() and _proc_stat.read_text().rsplit(")", 1)[1].split()[0] == "Z"
            except ProcessLookupError:
                _dead = True
            except PermissionError:
                _dead = False
            if _dead and not _status_path.exists():
                _result.update({{"state": "failed", "error_code": "COLAB_WORKER_EXITED", "error_message": "Colab CPU 迁移中转进程意外退出"}})
            elif _dead and _result.get("state") in ("running", "starting", "reserved", "awaiting_token_refresh"):
                _result.update({{"state": "failed", "error_code": "COLAB_WORKER_EXITED", "error_message": "Colab CPU 迁移中转进程意外退出"}})
print(_json.dumps(_result, separators=(",", ":")))
"""


def build_account_migration_relay_cancel_code(execution_id: str) -> str:
    """Signal a Colab CPU migration relay worker to cancel and clean up its temp files."""
    exec_id = _validate_uuid4(execution_id)
    encoded = base64.b64encode(exec_id.encode("ascii")).decode("ascii")
    return f"""# Colab GPU Studio account-migration relay cancel trigger.
import base64 as _base64
import json as _json
import os as _os
import signal as _signal
from pathlib import Path as _Path

_execution_id = _base64.b64decode({encoded!r}).decode("ascii")
_dir = _Path("/content/ai-studio/account-migration") / _execution_id
_cancelled = False
if _dir.is_dir():
    (_dir / "cancel.flag").write_text("1", encoding="utf-8")
    _cancelled = True
    _marker = _dir / "marker.json"
    if _marker.is_file():
        try:
            _pid = _json.loads(_marker.read_text(encoding="utf-8")).get("pid")
            if type(_pid) is int and _pid > 0:
                _os.kill(_pid, _signal.SIGTERM)
        except Exception:
            pass
print(_json.dumps({{"execution_id": _execution_id, "cancelled": _cancelled}}, separators=(",", ":")))
"""


def build_account_migration_relay_cleanup_code(execution_id: str) -> str:
    """Remove a UUID4-fenced Colab CPU migration relay scratch directory."""
    exec_id = _validate_uuid4(execution_id)
    encoded = base64.b64encode(exec_id.encode("ascii")).decode("ascii")
    return f"""# Colab GPU Studio account-migration relay scratch cleanup.
import base64 as _base64
import json as _json
import shutil as _shutil
from pathlib import Path as _Path

_execution_id = _base64.b64decode({encoded!r}).decode("ascii")
_root = _Path("/content/ai-studio/account-migration").resolve()
_dir = (_root / _execution_id).resolve()
_cleaned = False
if _root in _dir.parents and _dir.exists():
    _shutil.rmtree(_dir, ignore_errors=True)
    _cleaned = True
print(_json.dumps({{"execution_id": _execution_id, "cleaned": _cleaned}}, separators=(",", ":")))
"""


# ---------------------------------------------------------------------------
# Eligibility, Account Qualification, and Trust-Boundary Inspection (§2.3, §3.3, §6.1)
# ---------------------------------------------------------------------------


def inspect_source_drive_token_disclosure(
    repo: Repository,
    owner_id: str,
    source_account_id: str,
    *,
    now_epoch: float | None = None,
) -> dict[str, Any]:
    """Return actual OAuth scope and remaining access-token TTL for Source Account A (§3.3)."""
    now_ts = float(now_epoch if now_epoch is not None else time.time())
    creds = repo.list("credentials", owner_id)
    cred = next(
        (
            c
            for c in creds
            if c.get("purpose") == "drive"
            and c.get("provider", "google") == "google"
            and not c.get("revoked")
            and str(c.get("account_id") or "") == source_account_id
        ),
        None,
    )
    raw_scope = str((cred or {}).get("scope") or "https://www.googleapis.com/auth/drive.file").strip()
    expires_at = (cred or {}).get("expires_at")
    ttl_seconds: int | None = None
    if isinstance(expires_at, (int, float)) and not isinstance(expires_at, bool):
        rem = int(round(float(expires_at) - now_ts))
        # Google OAuth2 access tokens live up to 3600s; report bounded actual or refreshed TTL
        ttl_seconds = max(0, min(3600, rem)) if rem <= 3600 else 3600
    return {
        "source_account_id": source_account_id,
        "oauth_scope": raw_scope,
        "access_token_ttl_seconds": ttl_seconds if ttl_seconds is not None else 3600,
        "single_file_readonly_guaranteed": False,
        "scope_risk_notice": (
            "直接读取源盘需向独占 Colab CPU 实例下发源账号短期 Access Token；"
            "drive.file 作用域在令牌有效期内可读写本应用获权的其他文件，仅按文件 ID 读取属于受信 worker 行为约束，"
            "Google Drive API 不提供单文件只读令牌保证。"
        ),
    }


def build_colab_trust_boundary_disclosure(
    repo: Repository,
    owner_id: str,
    *,
    source_account_id: str,
    effective_colab_account_id: str | None,
    effective_colab_account_alias: str | None,
    encryption_mode: str,
    colab_item_count: int,
    has_seal_plaintext_on_colab: bool,
    has_reencrypt_on_colab: bool,
    now_epoch: float | None = None,
) -> dict[str, Any]:
    """Construct the mandatory §3.3 trust-boundary & secret-delivery disclosure object."""
    token_info = inspect_source_drive_token_disclosure(
        repo, owner_id, source_account_id, now_epoch=now_epoch
    )
    if encryption_mode == "preserve" or (not has_seal_plaintext_on_colab and not has_reencrypt_on_colab):
        key_policy = "none"
        key_notice = "当前配置不会向 Colab CPU 实例下发任何客户端加密主密钥（preserve / 密文透传 / 普通文件）。"
    elif encryption_mode == "encrypt_plaintext_only" and not has_reencrypt_on_colab:
        key_policy = "target_active_key_on_seal_only"
        key_notice = (
            "仅在处理需加密的历史明文文件时向独占实例下发目标账号活动主密钥；"
            "密文透传、普通模型、插件与数据集不下发任何主密钥。"
        )
    else:
        key_policy = "per_file_source_read_and_target_active_keys"
        key_notice = (
            "重加密文件按单文件最小范围下发该文件所需的源历史读钥与目标活动主密钥；"
            "普通模型、插件与数据集不下发任何主密钥。"
        )

    return {
        "transport": "colab_cpu",
        "requires_explicit_consent": True,
        "requires_recent_reauth": True,
        "effective_colab_account_id": effective_colab_account_id,
        "effective_colab_account_alias": effective_colab_account_alias,
        "exclusive_instance_only": True,
        "forbids_idle_instance_reuse": True,
        "forbids_external_adopted": True,
        "forbids_multi_account_rotation": True,
        "confidential_channel": "jupyter_wss_stdin_pipe",
        "refresh_tokens_delivered": False,
        "target_access_token_delivered": False,
        "source_access_token_delivered": colab_item_count > 0,
        "source_oauth_scope": token_info["oauth_scope"],
        "source_access_token_ttl_seconds": token_info["access_token_ttl_seconds"],
        "single_file_readonly_guaranteed": False,
        "target_upload_session_uri_delivered": colab_item_count > 0,
        "target_upload_session_max_lifetime_seconds": DEFAULT_UPLOAD_SESSION_LIFETIME_SECONDS,
        "master_key_delivery_policy": key_policy,
        "master_key_notice": key_notice,
        "plaintext_and_key_exposure_notice": (
            "所有模式均须知悉：云端中转实例在传输或重加密期间可能接触文件明文；"
            "实例持有主密钥期间在技术上具备解密同一密钥版本保护的其他密文的能力；"
            "目标端单文件可续传会话 URI 有效期最长可达一周，销毁实例不等于立即撤销未完成会话 URI。"
        ),
        "source_token_notice": token_info["scope_risk_notice"],
    }


def evaluate_colab_cpu_accounts(
    repo: Repository,
    owner_id: str,
    *,
    source_account_id: str | None = None,
    target_account_id: str | None = None,
    requested_colab_account_id: str | None = None,
    colab_cpu_capability_enabled: bool = True,
    allow_custom_provider: bool = False,
    clock: Callable[[], float] = time.time,
) -> dict[str, Any]:
    """Evaluate Colab CPU runtime gates, CuGuard, confidential tunnel capability, and account selection."""
    runtime_ok = is_real_colab_runtime_available(allow_custom_provider=allow_custom_provider)
    accounts = repo.list("accounts", owner_id)
    credentials = repo.list("credentials", owner_id)

    guard_svc = CuGuardService(repo, clock)
    cu_guard_error: str | None = None
    cu_eligible_ids: set[str] = set()
    all_ids = [
        str(a.get("account_id") or a.get("id") or "")
        for a in accounts
        if not a.get("archived") and str(a.get("account_id") or a.get("id") or "")
    ]
    if all_ids:
        try:
            guard_state = guard_svc.state(owner_id, fail_closed_on_sample_error=True)
            cu_eligible_ids = set(guard_svc.filter_accounts(guard_state, all_ids))
        except APIError as exc:
            cu_guard_error = exc.message

    cpu_accounts: list[dict[str, Any]] = []
    by_id: dict[str, dict[str, Any]] = {}
    for acct in accounts:
        if acct.get("archived"):
            continue
        aid = str(acct.get("account_id") or acct.get("id") or "").strip()
        if not aid:
            continue
        alias = str(acct.get("alias") or aid)
        enabled = bool(ccu.enabled_account(acct))
        allow_alloc = acct.get("allow_allocation") is not False
        allows_cpu = bool(account_allows_allocation_spec(acct, "CPU"))
        colab_ok, colab_reason = colab_account_eligibility(acct, credentials)
        if acct.get("colab_auth_state") in {"reauth_required", "client_misconfigured"}:
            colab_ok = False
        cli_ok = bool(native_admission.cli_authorized(repo, owner_id, aid, credentials=credentials))
        cu_ok = (cu_guard_error is None) and (aid in cu_eligible_ids)

        reasons: list[str] = []
        if not enabled:
            reasons.append("ACCOUNT_DISABLED")
        if not allow_alloc:
            reasons.append("ALLOCATION_DISABLED")
        if not allows_cpu:
            reasons.append("CPU_SPEC_DISABLED")
        if not colab_ok:
            reasons.append("COLAB_AUTH_REQUIRED")
        if not cli_ok:
            reasons.append("CONFIDENTIAL_CHANNEL_UNAVAILABLE")
        if not cu_ok:
            reasons.append("CU_GUARD_BLOCKED")

        qualified = len(reasons) == 0
        entry = {
            "account_id": aid,
            "alias": alias,
            "qualified": qualified,
            "enabled": enabled,
            "allow_allocation": allow_alloc,
            "allows_cpu_spec": allows_cpu,
            "colab_connected": colab_ok,
            "colab_reason": colab_reason,
            "confidential_channel_supported": cli_ok,
            "cu_guard_eligible": cu_ok,
            "excluded_from_auto_select": bool(source_account_id and aid == source_account_id),
            "preferred_target": bool(target_account_id and aid == target_account_id),
            "ineligible_reasons": reasons,
        }
        cpu_accounts.append(entry)
        by_id[aid] = entry

    # Auto-selection order (§2.3): prefer qualified Target B, exclude Source A, deterministic no-rotation order
    auto_candidates = [
        entry
        for entry in cpu_accounts
        if entry["qualified"] and (not source_account_id or entry["account_id"] != source_account_id)
    ]
    auto_candidates.sort(
        key=lambda e: (0 if (target_account_id and e["account_id"] == target_account_id) else 1, e["account_id"])
    )
    recommended_id = auto_candidates[0]["account_id"] if auto_candidates else None

    selected_id: str | None = None
    selected_alias: str | None = None
    selection_blocker: dict[str, Any] | None = None
    selection_warnings: list[dict[str, Any]] = []

    if not colab_cpu_capability_enabled:
        selection_blocker = {
            "code": "MIGRATION_PHASE_DISABLED",
            "message": "当前环境未开放 Colab CPU 云端中转通道，仅开放本机直传（local）",
        }
    elif not runtime_ok:
        selection_blocker = {
            "code": "COLAB_RUNTIME_UNAVAILABLE",
            "message": "当前运行环境未启用真实 Colab 运行时，无法确认云端中转适用条件，仅开放本机直传（local）",
        }
    elif requested_colab_account_id:
        req = requested_colab_account_id.strip()
        cand = by_id.get(req)
        if cand is None:
            selection_blocker = {
                "code": "COLAB_CPU_ACCOUNT_NOT_FOUND",
                "message": f"指定的 Colab CPU 中转账号「{req}」不存在或已归档",
            }
        elif not cand["qualified"]:
            first_reason = cand["ineligible_reasons"][0]
            msg_map = {
                "CONFIDENTIAL_CHANNEL_UNAVAILABLE": (
                    f"账号「{cand['alias']}」未完成支持受控 Jupyter stdin 保密通道的 Colab CLI 授权，禁止下发凭据与密钥"
                ),
                "COLAB_AUTH_REQUIRED": f"账号「{cand['alias']}」尚未完成或需重新完成 Colab 授权",
                "CPU_SPEC_DISABLED": f"账号「{cand['alias']}」未允许分配 CPU 规格实例",
                "CU_GUARD_BLOCKED": cu_guard_error or f"账号「{cand['alias']}」已触发 CU 护栏限制，禁止拉起 CPU 实例",
                "ALLOCATION_DISABLED": f"账号「{cand['alias']}」已关闭算力分配许可",
                "ACCOUNT_DISABLED": f"账号「{cand['alias']}」已停用",
            }
            selection_blocker = {
                "code": first_reason,
                "account_id": req,
                "message": msg_map.get(first_reason, f"账号「{cand['alias']}」不满足 Colab CPU 中转资格"),
            }
        else:
            selected_id = cand["account_id"]
            selected_alias = cand["alias"]
            if source_account_id and selected_id == source_account_id:
                selection_warnings.append(
                    {
                        "code": "COLAB_CPU_USES_SOURCE_ACCOUNT",
                        "account_id": selected_id,
                        "message": "当前手动选择了源账号 A 作为 Colab CPU 中转运行账号；隐私隔离场景建议改选目标账号 B 或独立算力账号",
                    }
                )
    else:
        if recommended_id is not None:
            selected_id = recommended_id
            selected_alias = by_id[recommended_id]["alias"]
        else:
            if cu_guard_error:
                selection_blocker = {
                    "code": "CU_GUARD_BLOCKED",
                    "message": cu_guard_error,
                }
            elif any(
                not e["confidential_channel_supported"] and e["colab_connected"]
                for e in cpu_accounts
                if not source_account_id or e["account_id"] != source_account_id
            ):
                selection_blocker = {
                    "code": "CONFIDENTIAL_CHANNEL_UNAVAILABLE",
                    "message": "可用账号缺少支持受控 Jupyter WSS stdin 保密通道的 Colab CLI 授权，仅开放本机直传（local）",
                }
            else:
                selection_blocker = {
                    "code": "COLAB_CPU_NO_ELIGIBLE_ACCOUNT",
                    "message": "当前没有符合条件的非源端 Colab CPU 账号（需启用 CPU 分配、完成 Colab CLI 授权且通过 CU 护栏）",
                }

    available_any = bool(
        colab_cpu_capability_enabled
        and runtime_ok
        and (any(e["qualified"] for e in auto_candidates) if source_account_id else any(e["qualified"] for e in cpu_accounts))
    )
    unavailability_reasons: list[str] = []
    if not colab_cpu_capability_enabled:
        unavailability_reasons.append("MIGRATION_PHASE_DISABLED")
    if not runtime_ok:
        unavailability_reasons.append("COLAB_RUNTIME_UNAVAILABLE")
    if not any(e["qualified"] for e in cpu_accounts):
        unavailability_reasons.append("NO_QUALIFIED_CPU_ACCOUNT")

    return {
        "available": available_any,
        "runtime_enabled": runtime_ok,
        "capability_enabled": colab_cpu_capability_enabled,
        "recommended_account_id": recommended_id,
        "selected_account_id": selected_id,
        "selected_account_alias": selected_alias,
        "selection_blocker": selection_blocker,
        "selection_warnings": selection_warnings,
        "unavailability_reasons": unavailability_reasons,
        "accounts": cpu_accounts,
    }


def resolve_item_effective_transport(
    *,
    transport: str,
    small_file_local_threshold_mb: int,
    source_size: int | None,
    target_origin: str,
) -> str:
    """Resolve per-item frozen ``effective_transport`` (§2.3, §6.1).

    - ``reused`` / ``metadata_only`` require zero byte transfer -> ``"none"``.
    - ``transport == "local"`` -> ``"local"``.
    - ``transport == "colab_cpu"``:
      * ``small_file_local_threshold_mb <= 0`` disables splitting -> ``"colab_cpu"``.
      * ``0 <= source_size <= threshold_mb * MiB`` -> ``"local"``.
      * ``source_size > threshold_mb * MiB`` (or unknown size) -> ``"colab_cpu"``.
    """
    if target_origin in {"reused", "metadata_only"}:
        return "none"
    if transport != "colab_cpu":
        return "local"
    threshold_mb = max(0, int(small_file_local_threshold_mb or 0))
    if threshold_mb > 0 and source_size is not None and not isinstance(source_size, bool):
        threshold_bytes = threshold_mb * 1024 * 1024
        if 0 <= int(source_size) <= threshold_bytes:
            return "local"
    return "colab_cpu"


def compute_item_peak_staging_bytes(
    *,
    crypto_op: str,
    source_size: int,
    target_size: int,
    plain_size: int | None = None,
) -> int:
    """Compute peak simultaneous local/VM staging bytes for a single item (§6.1)."""
    src_sz = max(0, int(source_size or 0))
    tgt_sz = max(0, int(target_size or src_sz))
    pln_sz = max(0, int(plain_size if plain_size is not None else src_sz))
    if crypto_op == "reencrypt_ciphertext":
        return src_sz + pln_sz + tgt_sz
    if crypto_op == "seal_plaintext":
        return src_sz + tgt_sz
    return max(src_sz, tgt_sz)


# ---------------------------------------------------------------------------
# Exclusive CPU Runtime Allocation, Active Teardown & Reconciliation (§3.3, §6.3, T10)
# ---------------------------------------------------------------------------


def _pseudo_migration_cpu_job(
    owner_id: str,
    *,
    instance_id: str,
    account_id: str,
    migration_job_id: str,
    lease_epoch: int,
    owner_job_id: str | None = None,
) -> dict[str, Any]:
    resolved_owner_job = owner_job_id or f"drive-migration-{migration_job_id}-e{lease_epoch}-{instance_id[:8]}"
    return {
        "id": resolved_owner_job,
        "owner_id": owner_id,
        "provider": "colab",
        "account_id": account_id,
        "requested_account_id": account_id,
        "instance_id": instance_id,
        "instance_pool": POOL_CPU_TRANSFER,
        "model_transfer": False,
        "migration_relay": True,
        "migration_job_id": migration_job_id,
        "migration_lease_epoch": int(lease_epoch),
        "requested_spec": {"key": dict(PREP_SPEC_KEY)},
    }


def _default_provider_for_relay(repo: Repository, pjob: Mapping[str, Any]):
    if not is_real_colab_runtime_available():
        raise ColabError(
            "当前运行环境未启用真实 Colab 运行时，禁止拉起跨账号搬家中转实例",
            error_code="colab_provider_disabled",
            remote_state_unknown=False,
        )
    cfg = GpuConfig.from_env()
    return default_provider_factory(dict(pjob), cfg, store=repo, owner_id=str(pjob["owner_id"]))


def _default_executor_for_relay(repo: Repository, pjob: Mapping[str, Any]):
    return MCPGPUExecutor.from_environment(
        store=repo,
        owner_id=str(pjob["owner_id"]),
        account_id=str(pjob.get("account_id") or ""),
    )


def _select_eligible_cpu_spec(provider: Any) -> dict[str, Any]:
    if hasattr(provider, "list_specs"):
        specs = provider.list_specs()
        for sp in specs or []:
            if not isinstance(sp, dict) or sp.get("eligible") is not True:
                continue
            try:
                if spec_key(sp) == PREP_SPEC_KEY:
                    return sp
            except ValueError:
                continue
        raise ColabError(
            "当前 Colab 账号未返回可用的标准 CPU 运行时规格",
            error_code="gpu_spec_invalid",
            remote_state_unknown=False,
        )
    return {"key": dict(PREP_SPEC_KEY), "eligible": True}


def find_migration_relay_instances(
    repo: Repository,
    owner_id: str,
    *,
    job_id: str | None = None,
    include_deleted: bool = False,
) -> list[tuple[dict[str, Any], dict[str, Any] | None]]:
    """Return ``(instance, lease)`` pairs created exclusively for cross-account migration relay."""
    out: list[tuple[dict[str, Any], dict[str, Any] | None]] = []
    for inst in repo.list("instances", owner_id):
        if inst.get("migration_relay") is not True:
            continue
        if job_id is not None and str(inst.get("migration_job_id") or "") != job_id:
            continue
        lease_id = inst.get("lease_id")
        lease = repo.get("leases", lease_id, owner_id) if lease_id else None
        inst_deleted = inst.get("state") == "deleted" and bool(inst.get("runtime_deleted"))
        lease_deleted = lease is None or lease.get("state") == "deleted"
        if not include_deleted and inst_deleted and lease_deleted:
            continue
        out.append((inst, lease))
    return out


def mark_migration_relay_instances_stopping(
    repo: Repository,
    owner_id: str,
    *,
    job_id: str | None = None,
    account_id: str | None = None,
    clock: Callable[[], float] = time.time,
) -> list[str]:
    """Immediately fence active migration relay instances/leases in DB so secret delivery halts (§3.3)."""
    now = float(clock())
    marked: list[str] = []
    for inst, lease in find_migration_relay_instances(repo, owner_id, job_id=job_id, include_deleted=False):
        if account_id is not None and str(inst.get("account_id") or "") != account_id:
            continue
        iid = str(inst["id"])
        marked.append(iid)
        if inst.get("state") != "deleted":
            repo.update(
                "instances",
                iid,
                {
                    "state": "releasing",
                    "manual_stop_requested": True,
                    "force_stop": True,
                    "idle_deadline_at": None,
                    "last_seen_at": now,
                },
                owner_id,
            )
        if lease and lease.get("state") != "deleted":
            repo.update(
                "leases",
                str(lease["id"]),
                {
                    "state": "cleanup_pending",
                    "force_stop": True,
                    "idle_deadline_at": None,
                    "deadline_epoch": now,
                    "last_seen": now,
                },
                owner_id,
            )
    return marked


def destroy_single_relay_instance(
    repo: Repository,
    owner_id: str,
    inst: Mapping[str, Any],
    lease: Mapping[str, Any] | None,
    *,
    provider_factory: Callable[[dict[str, Any]], Any] | None = None,
    clock: Callable[[], float] = time.time,
    reason: str = "migration_relay_teardown",
) -> tuple[bool, str | None]:
    """Actively stop and destroy one migration CPU relay runtime, returning ``(confirmed, error)`` (§3.3).

    Never treats uncertain provider errors as confirmed deletion: when ``confirmed`` is False,
    leaves ``instance`` in ``releasing`` (``remote_delete_unconfirmed=True``) and ``lease`` in
    ``cleanup_pending`` (``force_stop=True``) so Watchdog and job reconciliation fence new workers.
    """
    now = float(clock())
    instance_id = str(inst["id"])
    lease_id = str(lease["id"]) if lease and lease.get("id") else None
    account_id = str(inst.get("account_id") or (lease or {}).get("account_id") or "")
    mig_job_id = str(inst.get("migration_job_id") or (lease or {}).get("migration_job_id") or "unknown")
    mig_epoch = int(inst.get("migration_lease_epoch") or (lease or {}).get("migration_lease_epoch") or 0)

    # 1. Immediately mark force_stop in DB before network call so no concurrent path can issue secrets!
    if inst.get("state") != "deleted":
        repo.update(
            "instances",
            instance_id,
            {
                "state": "releasing",
                "manual_stop_requested": True,
                "force_stop": True,
                "idle_deadline_at": None,
                "last_seen_at": now,
            },
            owner_id,
        )
    if lease_id and lease and lease.get("state") != "deleted":
        repo.update(
            "leases",
            lease_id,
            {
                "force_stop": True,
                "idle_deadline_at": None,
                "deadline_epoch": now,
                "last_seen": now,
            },
            owner_id,
        )

    fresh_lease = repo.get("leases", lease_id, owner_id) if lease_id else None
    handle = (fresh_lease or lease or {}).get("handle")
    if not handle and not (fresh_lease or {}).get("tunnel_endpoint") and not (fresh_lease or {}).get("operation_name"):
        # Never allocated remotely
        if lease_id:
            repo.update(
                "leases",
                lease_id,
                {
                    "state": "deleted",
                    "remote_deleted": True,
                    "remote_delete_source": "unallocated_local_reservation",
                    "last_seen": now,
                },
                owner_id,
            )
        repo.update(
            "instances",
            instance_id,
            {
                "state": "deleted",
                "runtime_deleted": True,
                "remote_delete_unconfirmed": False,
                "deletion_confirmed_at": now,
                "remote_delete_source": "unallocated_local_reservation",
                "last_seen_at": now,
            },
            owner_id,
        )
        return True, None

    pjob = _pseudo_migration_cpu_job(
        owner_id,
        instance_id=instance_id,
        account_id=account_id,
        migration_job_id=mig_job_id,
        lease_epoch=mig_epoch,
        owner_job_id=str((fresh_lease or lease or {}).get("owner_job_id") or ""),
    )
    if not isinstance(handle, dict):
        handle = {
            "runtime_id": (fresh_lease or {}).get("runtime_id"),
            "request_id": (fresh_lease or {}).get("request_id"),
            "owner_job_id": pjob["id"],
            "owner_id": owner_id,
        }

    provider = None
    confirmed = False
    err_msg: str | None = None
    try:
        provider = provider_factory(pjob) if provider_factory is not None else _default_provider_for_relay(repo, pjob)
        if hasattr(provider, "recover_handle"):
            handle = provider.recover_handle(handle)
        resp = provider.delete(handle)
        if resp is True or (isinstance(resp, dict) and resp.get("deleted") is True):
            confirmed = True
        elif hasattr(provider, "inspect"):
            st = provider.inspect(handle)
            obs = runtime_status(st)
            if obs == "missing" or (isinstance(st, dict) and st.get("deleted") is True):
                confirmed = True
            else:
                err_msg = "远端实例删除响应未确认"
        else:
            err_msg = "远端实例删除结果未知"
    except Exception as exc:  # noqa: BLE001
        err_msg = f"销毁 Colab CPU 实例未确认（{type(exc).__name__}）"
        log.warning("destroy migration relay instance=%s unconfirmed: %s", instance_id, type(exc).__name__)
    finally:
        if provider is not None and hasattr(provider, "close"):
            with contextlib.suppress(Exception):
                provider.close()

    fin_now = float(clock())
    if confirmed:
        if lease_id:
            repo.update(
                "leases",
                lease_id,
                {
                    "state": "deleted",
                    "force_stop": True,
                    "remote_deleted": True,
                    "remote_delete_source": "cleanup_provider_confirmation",
                    "last_seen": fin_now,
                },
                owner_id,
            )
        repo.update(
            "instances",
            instance_id,
            {
                "state": "deleted",
                "runtime_deleted": True,
                "remote_delete_unconfirmed": False,
                "deletion_confirmed_at": fin_now,
                "remote_delete_source": "cleanup_provider_confirmation",
                "last_seen_at": fin_now,
            },
            owner_id,
        )
        if provider_factory is None:
            with contextlib.suppress(Exception):
                ccu.close_instance_session(repo, owner_id, instance_id, fin_now, reason)
        return True, None

    # Unconfirmed destruction: keep durable reconciliation markers so Watchdog + migration guard fence workers!
    attempts = int((fresh_lease or {}).get("delete_attempts") or 0) + 1
    if lease_id:
        repo.update(
            "leases",
            lease_id,
            {
                "state": "cleanup_pending",
                "force_stop": True,
                "delete_attempts": attempts,
                "last_error": err_msg or "delete_unconfirmed",
                "deadline_epoch": fin_now,
                "last_seen": fin_now,
            },
            owner_id,
        )
    repo.update(
        "instances",
        instance_id,
        {
            "state": "releasing",
            "force_stop": True,
            "runtime_deleted": False,
            "remote_delete_unconfirmed": True,
            "last_seen_at": fin_now,
        },
        owner_id,
    )
    return False, err_msg or "销毁实例结果未确认"


def reconcile_job_relay_instances(
    repo: Repository,
    owner_id: str,
    job_id: str,
    *,
    provider_factory: Callable[[dict[str, Any]], Any] | None = None,
    clock: Callable[[], float] = time.time,
) -> list[dict[str, Any]]:
    """Attempt to tear down and confirm deletion of all non-deleted relay instances for ``job_id``.

    Returns a list of unconfirmed instance records (empty when all prior instances are confirmed gone).
    """
    unconfirmed: list[dict[str, Any]] = []
    for inst, lease in find_migration_relay_instances(repo, owner_id, job_id=job_id, include_deleted=False):
        ok_del, err = destroy_single_relay_instance(
            repo,
            owner_id,
            inst,
            lease,
            provider_factory=provider_factory,
            clock=clock,
            reason="migration_relay_reconcile",
        )
        if not ok_del:
            unconfirmed.append(
                {
                    "instance_id": str(inst["id"]),
                    "lease_id": str(lease["id"]) if lease else None,
                    "account_id": str(inst.get("account_id") or ""),
                    "error": err,
                }
            )
    return unconfirmed


class _ColabPreemptedRetryable(Exception):
    """Internal signal that a confirmed-destroyed preempted CPU VM should be reallocated."""


class MigrationColabRelayManager:
    """Manages an exclusive Colab CPU instance and confidential Stage 1 / Stage 2 execution for one job run."""

    def __init__(
        self,
        repo: Repository,
        *,
        owner_id: str,
        job_id: str,
        lease_epoch: int,
        colab_account_id: str,
        provider_factory: Callable[[dict[str, Any]], Any] | None = None,
        executor_factory: Callable[[dict[str, Any]], Any] | None = None,
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
        poll_interval: float = MIGRATION_RELAY_POLL_INTERVAL_SECONDS,
        initial_consecutive_alloc_failures: int = 0,
    ) -> None:
        self.repo = repo
        self.owner_id = owner_id
        self.job_id = job_id
        self.lease_epoch = int(lease_epoch)
        self.colab_account_id = colab_account_id
        self.provider_factory = provider_factory
        self.executor_factory = executor_factory
        self.clock = clock
        self.sleep = sleep
        self.poll_interval = float(poll_interval)
        self.consecutive_alloc_failures = max(0, int(initial_consecutive_alloc_failures))
        self.total_allocations = 0
        self.preemption_count = 0
        self.peak_colab_staging_bytes = 0

        self.current_instance: dict[str, Any] | None = None
        self.current_lease: dict[str, Any] | None = None
        self._executor: Any | None = None
        self.unconfirmed_teardowns: list[dict[str, Any]] = []

    @property
    def active_instance_id(self) -> str | None:
        return str(self.current_instance["id"]) if self.current_instance else None

    @property
    def active_lease_id(self) -> str | None:
        return str(self.current_lease["id"]) if self.current_lease else None

    def _close_executor(self) -> None:
        if self._executor is not None and hasattr(self._executor, "close"):
            with contextlib.suppress(Exception):
                self._executor.close()
        self._executor = None

    def teardown_current(self, *, reason: str = "migration_relay_teardown") -> tuple[bool, str | None]:
        """Stop issuing secrets immediately and destroy the active CPU instance if present (§3.3)."""
        self._close_executor()
        inst = self.current_instance
        lease = self.current_lease
        self.current_instance = None
        self.current_lease = None
        if inst is None:
            return True, None
        fresh_inst = self.repo.get("instances", str(inst["id"]), self.owner_id) or inst
        fresh_lease = (
            self.repo.get("leases", str(lease["id"]), self.owner_id)
            if lease and lease.get("id")
            else lease
        )
        ok_del, err = destroy_single_relay_instance(
            self.repo,
            self.owner_id,
            fresh_inst,
            fresh_lease,
            provider_factory=self.provider_factory,
            clock=self.clock,
            reason=reason,
        )
        if not ok_del:
            rec = {
                "instance_id": str(fresh_inst["id"]),
                "lease_id": str(fresh_lease["id"]) if fresh_lease else None,
                "account_id": str(fresh_inst.get("account_id") or ""),
                "error": err,
            }
            self.unconfirmed_teardowns.append(rec)
        return ok_del, err

    def ensure_exclusive_instance(self, *, assert_alive_fn: Callable[[], None]) -> tuple[dict[str, Any], dict[str, Any], Any]:
        """Return the job's current healthy exclusive CPU instance, or allocate a brand-new one.

        Enforces:
        - Zero reuse of ``model_transfer`` or foreign instances (§3.3).
        - Reconciles any prior unconfirmed relay instances before creating a new worker (§3.3, T10).
        - Re-validates pinned ``colab_account_id`` eligibility, CLI confidential channel, and CuGuard (no account rotation!).
        - Pauses after ``MIGRATION_RELAY_MAX_CONSECUTIVE_ALLOC_FAILURES`` (3) consecutive allocation failures (§6.3, T10).
        """
        from .drive_account_migration_staging import _PauseAccountJobSignal

        if self.current_instance is not None and self.current_lease is not None and self._executor is not None:
            if not self._is_current_stopping():
                return self.current_instance, self.current_lease, self._executor
            # Instance was externally stopped / CuGuard-tripped / expired -> tear down before reallocating!
            self.preemption_count += 1
            ok_del, err = self.teardown_current(reason="migration_relay_preempted")
            if not ok_del:
                raise _PauseAccountJobSignal(
                    "COLAB_INSTANCE_DESTROY_UNCONFIRMED",
                    f"旧 Colab CPU 实例销毁结果未确认（{err}），已停止分配并发 worker 并记录待对账",
                    target_state="paused",
                )

        # Reconcile any leftover relay instances from previous epochs/runs of this job
        unconfirmed = reconcile_job_relay_instances(
            self.repo,
            self.owner_id,
            self.job_id,
            provider_factory=self.provider_factory,
            clock=self.clock,
        )
        if unconfirmed:
            self.unconfirmed_teardowns = list(unconfirmed)
            raise _PauseAccountJobSignal(
                "COLAB_INSTANCE_DESTROY_UNCONFIRMED",
                "存在尚未确认销毁的旧 Colab CPU 中转实例，禁止并发拉起新 worker，请待 Watchdog 对账完成后恢复",
                target_state="paused",
            )

        # Verify pinned Colab CPU account is still eligible (NO multi-account rotation!)
        eval_res = evaluate_colab_cpu_accounts(
            self.repo,
            self.owner_id,
            requested_colab_account_id=self.colab_account_id,
            colab_cpu_capability_enabled=is_colab_cpu_feature_toggle_enabled(),
            allow_custom_provider=self.provider_factory is not None,
            clock=self.clock,
        )
        if eval_res["selection_blocker"] is not None:
            blk = eval_res["selection_blocker"]
            raise _PauseAccountJobSignal(
                str(blk["code"]),
                str(blk["message"]),
                target_state="paused",
            )

        account_alias = str(eval_res["selected_account_alias"] or self.colab_account_id)

        while self.consecutive_alloc_failures < MIGRATION_RELAY_MAX_CONSECUTIVE_ALLOC_FAILURES:
            assert_alive_fn()
            now = float(self.clock())
            instance_id = uuid.uuid4().hex
            lease_id = uuid.uuid4().hex
            request_id = str(uuid.uuid4())
            runtime_id = f"studio-mig-{uuid.uuid4().hex[:24]}"
            pjob = _pseudo_migration_cpu_job(
                self.owner_id,
                instance_id=instance_id,
                account_id=self.colab_account_id,
                migration_job_id=self.job_id,
                lease_epoch=self.lease_epoch,
            )
            owner_job_id = str(pjob["id"])
            active_deadline = now + MIGRATION_RELAY_ACTIVE_LEASE_SECONDS

            inst = self.repo.create(
                "instances",
                self.owner_id,
                {
                    "state": "allocating",
                    "provider": "colab",
                    "account_id": self.colab_account_id,
                    "account_alias_snapshot": account_alias,
                    "instance_pool": POOL_CPU_TRANSFER,
                    "instance_label": "Drive 跨账号搬家中转 (CPU)",
                    "model_transfer": False,
                    "migration_relay": True,
                    "migration_job_id": self.job_id,
                    "migration_lease_epoch": self.lease_epoch,
                    "runtime_spec_requested": {"key": dict(PREP_SPEC_KEY)},
                    "gpu_reported": "CPU",
                    "retention_mode": "save",
                    "lease_id": lease_id,
                    "allocation_requested_at": now,
                    "last_seen_at": now,
                    "runtime_deleted": False,
                },
                record_id=instance_id,
            )
            lease = self.repo.create(
                "leases",
                self.owner_id,
                {
                    "state": "creating",
                    "provider": "colab",
                    "owner_job_id": owner_job_id,
                    "instance_id": instance_id,
                    "account_id": self.colab_account_id,
                    "model_transfer": False,
                    "migration_relay": True,
                    "migration_job_id": self.job_id,
                    "migration_lease_epoch": self.lease_epoch,
                    "request_id": request_id,
                    "runtime_id": runtime_id,
                    "requested_spec": {"key": dict(PREP_SPEC_KEY)},
                    "deadline_epoch": active_deadline,
                    "create_attempts": 1,
                    "last_seen": now,
                },
                record_id=lease_id,
            )

            provider = None
            handle = None
            create_called = False
            try:
                provider = (
                    self.provider_factory(pjob)
                    if self.provider_factory is not None
                    else _default_provider_for_relay(self.repo, pjob)
                )
                cpu_spec = _select_eligible_cpu_spec(provider)
                create_called = True
                handle = provider.create(cpu_spec, request_id, owner_job_id, runtime_id)
                if isinstance(handle, dict):
                    handle = {
                        **handle,
                        "runtime_id": handle.get("runtime_id") or runtime_id,
                        "request_id": handle.get("request_id") or request_id,
                        "job_id": handle.get("job_id") or owner_job_id,
                        "owner_job_id": handle.get("owner_job_id") or owner_job_id,
                        "owner_id": handle.get("owner_id") or self.owner_id,
                    }
                if isinstance(handle, dict) and handle.get("ready") is False and hasattr(provider, "inspect"):
                    self.repo.update("leases", lease_id, {"handle": handle, "last_seen": float(self.clock())}, self.owner_id)
                    wait_deadline = float(self.clock()) + 180.0
                    while float(self.clock()) < wait_deadline:
                        assert_alive_fn()
                        info = provider.inspect(handle)
                        st = runtime_status(info)
                        if isinstance(info, dict) and (
                            info.get("ready") is True or (st == "present" and not info.get("operation_pending"))
                        ):
                            handle = {**handle, "ready": True}
                            break
                        if st == "missing" or (isinstance(info, dict) and info.get("deleted") is True):
                            raise ColabError("Colab CPU 运行时在启动阶段被回收", remote_state_unknown=False)
                        self.sleep(min(1.0, max(0.05, self.poll_interval)))
                    else:
                        raise ColabError("等待 Colab CPU 运行时就绪超时", remote_state_unknown=True)
            except _PauseAccountJobSignal:
                destroy_single_relay_instance(
                    self.repo,
                    self.owner_id,
                    inst,
                    self.repo.get("leases", lease_id, self.owner_id) or lease,
                    provider_factory=self.provider_factory,
                    clock=self.clock,
                    reason="migration_relay_aborted_during_create",
                )
                raise
            except Exception as exc:  # noqa: BLE001
                self.consecutive_alloc_failures += 1
                fresh_lease = self.repo.get("leases", lease_id, self.owner_id) or lease
                explicit_no_remote = (
                    not create_called
                    or (
                        isinstance(exc, ColabError)
                        and exc.remote_state_unknown is False
                        and not handle
                        and not fresh_lease.get("handle")
                        and not fresh_lease.get("tunnel_endpoint")
                        and not fresh_lease.get("operation_name")
                    )
                )
                if explicit_no_remote:
                    ts_fail = float(self.clock())
                    self.repo.update("leases", lease_id, {"state": "deleted", "last_seen": ts_fail}, self.owner_id)
                    self.repo.update(
                        "instances",
                        instance_id,
                        {"state": "deleted", "runtime_deleted": True, "last_seen_at": ts_fail},
                        self.owner_id,
                    )
                else:
                    if handle and not fresh_lease.get("handle"):
                        self.repo.update("leases", lease_id, {"handle": handle, "last_seen": float(self.clock())}, self.owner_id)
                        fresh_lease = self.repo.get("leases", lease_id, self.owner_id) or fresh_lease
                    ok_del, err_del = destroy_single_relay_instance(
                        self.repo,
                        self.owner_id,
                        inst,
                        fresh_lease,
                        provider_factory=self.provider_factory,
                        clock=self.clock,
                        reason="migration_relay_failed_create",
                    )
                    if not ok_del:
                        self.unconfirmed_teardowns.append(
                            {
                                "instance_id": instance_id,
                                "lease_id": lease_id,
                                "account_id": self.colab_account_id,
                                "error": err_del,
                            }
                        )
                        raise _PauseAccountJobSignal(
                            "COLAB_INSTANCE_DESTROY_UNCONFIRMED",
                            f"分配异常后销毁实例未确认（{err_del}），已记录待对账并暂停",
                            target_state="paused",
                        ) from exc

                if isinstance(exc, ColabError) and exc.error_code == "colab_auth_failed":
                    raise _PauseAccountJobSignal(
                        "COLAB_AUTH_REQUIRED",
                        "Colab CPU 账号凭据已失效或被撤销，已立即停止中转分配",
                        target_state="paused",
                    ) from exc

                if self.consecutive_alloc_failures >= MIGRATION_RELAY_MAX_CONSECUTIVE_ALLOC_FAILURES:
                    break
                self.sleep(min(1.0, max(0.05, self.poll_interval)))
                continue
            finally:
                if provider is not None and hasattr(provider, "close"):
                    with contextlib.suppress(Exception):
                        provider.close()

            # Reject external_adopted or shared runtimes fail-closed BEFORE secret delivery (§3.3)
            fresh_lease = self.repo.get("leases", lease_id, self.owner_id) or lease
            if is_external_adopted(handle if isinstance(handle, Mapping) else None) or is_external_adopted(fresh_lease):
                destroy_single_relay_instance(
                    self.repo,
                    self.owner_id,
                    inst,
                    fresh_lease,
                    provider_factory=self.provider_factory,
                    clock=self.clock,
                    reason="rejected_external_adopted",
                )
                raise _PauseAccountJobSignal(
                    "EXTERNAL_ADOPTED_FORBIDDEN",
                    "跨账号搬家中转严禁使用外部接管（external_adopted）实例，已阻断凭据下发",
                    target_state="paused",
                )

            alloc_ts = float(self.clock())
            lease = self.repo.update(
                "leases",
                lease_id,
                {
                    "state": "active",
                    "handle": handle,
                    "allocation_confirmed": True,
                    "vm_allocated_at": alloc_ts,
                    "deadline_epoch": alloc_ts + MIGRATION_RELAY_ACTIVE_LEASE_SECONDS,
                    "last_seen": alloc_ts,
                },
                self.owner_id,
            )
            inst = self.repo.update(
                "instances",
                instance_id,
                {
                    "state": "busy",
                    "vm_allocated_at": alloc_ts,
                    "runtime_spec_reported": {"key": dict(PREP_SPEC_KEY)},
                    "gpu_reported": "CPU",
                    "last_seen_at": alloc_ts,
                },
                self.owner_id,
            )
            if self.provider_factory is None:
                with contextlib.suppress(Exception):
                    ccu.open_instance_session(self.repo, pjob, lease, alloc_ts)

            executor = (
                self.executor_factory(pjob)
                if self.executor_factory is not None
                else _default_executor_for_relay(self.repo, pjob)
            )
            # Verify confidential Jupyter WSS stdin channel support BEFORE issuing any secrets (§3.3)
            supports_stdin = (
                executor.supports_confidential_stdin(handle)
                if hasattr(executor, "supports_confidential_stdin")
                else True
            )
            if not supports_stdin:
                if hasattr(executor, "close"):
                    with contextlib.suppress(Exception):
                        executor.close()
                ok_del, err_del = destroy_single_relay_instance(
                    self.repo,
                    self.owner_id,
                    inst,
                    lease,
                    provider_factory=self.provider_factory,
                    clock=self.clock,
                    reason="incompatible_confidential_backend",
                )
                if not ok_del:
                    self.unconfirmed_teardowns.append(
                        {"instance_id": instance_id, "lease_id": lease_id, "account_id": self.colab_account_id, "error": err_del}
                    )
                raise _PauseAccountJobSignal(
                    "CONFIDENTIAL_CHANNEL_UNAVAILABLE",
                    "当前 Colab 运行时缺少受控 Jupyter WSS stdin 保密通道（仅 execute_code），已拒绝下发凭据并销毁实例",
                    target_state="paused",
                )

            self.consecutive_alloc_failures = 0
            self.total_allocations += 1
            self.current_instance = inst
            self.current_lease = lease
            self._executor = executor
            return inst, lease, executor

        raise _PauseAccountJobSignal(
            "COLAB_ALLOCATION_FAILED",
            f"Colab CPU 独占实例连续 {MIGRATION_RELAY_MAX_CONSECUTIVE_ALLOC_FAILURES} 次分配失败，已安全暂停；可恢复重试或切换为本机直传",
            target_state="paused",
        )

    def _is_current_stopping(self) -> bool:
        if self.current_instance is None or self.current_lease is None:
            return True
        inst = self.repo.get("instances", str(self.current_instance["id"]), self.owner_id)
        lease = self.repo.get("leases", str(self.current_lease["id"]), self.owner_id)
        if not inst or inst.get("state") in {"releasing", "cleanup_pending", "deleted", "quarantined"}:
            return True
        if inst.get("manual_stop_requested") or inst.get("force_stop") or inst.get("cu_fuse") == "hard_balance_floor":
            return True
        if not lease or lease.get("state") in {"deleted", "cleanup_pending", "releasing", "quarantined"} or lease.get("force_stop"):
            return True
        if float(lease.get("deadline_epoch") or 0) <= float(self.clock()):
            return True
        return False

    def _touch_heartbeat(self) -> None:
        if self.current_instance is None or self.current_lease is None:
            return
        now = float(self.clock())
        self.repo.update("instances", str(self.current_instance["id"]), {"last_seen_at": now}, self.owner_id)
        self.repo.update(
            "leases",
            str(self.current_lease["id"]),
            {"last_seen": now, "deadline_epoch": now + MIGRATION_RELAY_ACTIVE_LEASE_SECONDS},
            self.owner_id,
        )

    def run_remote_execution(
        self,
        *,
        payload: dict[str, Any],
        secret_bundle: RelaySecretBundle,
        terminal_states: frozenset[str],
        assert_alive_fn: Callable[[], None],
        refresh_source_token_fn: Callable[[str | None], str] | None = None,
        on_offset_fn: Callable[[int], None] | None = None,
    ) -> dict[str, Any]:
        """Start and poll one confidential remote worker stage on the exclusive CPU instance."""
        from .drive_account_migration_staging import _PauseAccountJobSignal

        assert_alive_fn()
        inst, lease, executor = self.ensure_exclusive_instance(assert_alive_fn=assert_alive_fn)
        instance_id = str(inst["id"])
        lease_id = str(lease["id"])
        handle = lease["handle"]
        pjob = _pseudo_migration_cpu_job(
            self.owner_id,
            instance_id=instance_id,
            account_id=self.colab_account_id,
            migration_job_id=self.job_id,
            lease_epoch=self.lease_epoch,
            owner_job_id=str(lease.get("owner_job_id") or ""),
        )

        execution_id = secret_bundle.execution_id
        if secret_bundle.lease_id != lease_id:
            raise APIError("SECRET_BINDING_MISMATCH", "保密载荷租约 ID 与当前独占实例租约不一致", 409)

        last_source_token = secret_bundle.source_access_token
        try:
            executor.start_account_migration_relay(
                handle,
                pjob,
                execution_id,
                payload,
                secret_bundle=secret_bundle,
                check_allowed=assert_alive_fn,
            )
            deadline = float(self.clock()) + MIGRATION_RELAY_STAGE_TIMEOUT_SECONDS
            last_confirmed_offset = -1

            while True:
                # 1. Verify migration job lease + workspace lock BEFORE any poll or token refresh!
                assert_alive_fn()

                # 2. Check if CPU instance was preempted, stopped, or CuGuard-tripped
                if self._is_current_stopping():
                    with contextlib.suppress(Exception):
                        executor.cancel_account_migration_relay(handle, pjob, execution_id)
                    self.preemption_count += 1
                    ok_del, err_del = self.teardown_current(reason="migration_relay_preempted")
                    if not ok_del:
                        raise _PauseAccountJobSignal(
                            "COLAB_INSTANCE_DESTROY_UNCONFIRMED",
                            f"Colab CPU 实例中断后销毁结果未确认（{err_del}），已记录待对账并暂停",
                            target_state="paused",
                        )
                    raise _ColabPreemptedRetryable("Colab CPU 实例已停止或被抢占回收")

                if float(self.clock()) > deadline:
                    with contextlib.suppress(Exception):
                        executor.cancel_account_migration_relay(handle, pjob, execution_id)
                    ok_del, err_del = self.teardown_current(reason="migration_relay_stage_timeout")
                    if not ok_del:
                        raise _PauseAccountJobSignal(
                            "COLAB_INSTANCE_DESTROY_UNCONFIRMED",
                            f"Colab CPU 阶段超时后销毁结果未确认（{err_del}），已暂停待对账",
                            target_state="paused",
                        )
                    raise _ColabPreemptedRetryable("Colab CPU 单文件阶段执行超时")

                status = executor.poll_account_migration_relay(handle, pjob, execution_id)
                self._touch_heartbeat()

                peak_vm = status.get("peak_colab_staging_bytes")
                if isinstance(peak_vm, int) and peak_vm > self.peak_colab_staging_bytes:
                    self.peak_colab_staging_bytes = peak_vm

                conf_off = status.get("confirmed_offset")
                if on_offset_fn is not None and isinstance(conf_off, int) and conf_off > last_confirmed_offset:
                    last_confirmed_offset = conf_off
                    on_offset_fn(conf_off)

                state = str(status.get("state") or "running")
                if state == "awaiting_token_refresh":
                    # Re-verify BOTH migration job lease AND CPU instance lease BEFORE re-delivering token (§3.3, T10)!
                    assert_alive_fn()
                    if self._is_current_stopping() or refresh_source_token_fn is None:
                        with contextlib.suppress(Exception):
                            executor.cancel_account_migration_relay(handle, pjob, execution_id)
                        self.teardown_current(reason="token_refresh_denied_lease_lost")
                        raise _PauseAccountJobSignal(
                            "LEASE_LOST",
                            "实例租约已失效，已拒绝补发源盘访问令牌并销毁实例",
                            target_state="paused",
                        )
                    refreshed_tok = refresh_source_token_fn(last_source_token)
                    last_source_token = refreshed_tok
                    executor.reauth_account_migration_relay(
                        handle,
                        pjob,
                        execution_id,
                        lease_id=lease_id,
                        source_access_token=refreshed_tok,
                        check_allowed=assert_alive_fn,
                    )
                    if self.poll_interval > 0:
                        self.sleep(self.poll_interval)
                    continue

                if state in terminal_states:
                    return status

                if state in {"failed", "cancelled"}:
                    return status

                if self.poll_interval > 0:
                    self.sleep(self.poll_interval)

        except _PauseAccountJobSignal:
            with contextlib.suppress(Exception):
                executor.cancel_account_migration_relay(handle, pjob, execution_id)
            self.teardown_current(reason="migration_job_paused_or_fenced")
            raise
        except StdinSecretDeliveryError as exc:
            with contextlib.suppress(Exception):
                executor.cancel_account_migration_relay(handle, pjob, execution_id)
            self.teardown_current(reason="stdin_secret_delivery_rejected")
            raise _PauseAccountJobSignal(
                "SECRET_DELIVERY_REJECTED",
                f"受控保密通道拒绝交付凭据或密钥（{exc.reason}），已立即销毁实例并暂停迁移",
                target_state="paused",
            ) from exc
        except (MCPError, ColabError) as exc:
            if isinstance(exc.__cause__, StdinSecretDeliveryError):
                cause = exc.__cause__
                with contextlib.suppress(Exception):
                    executor.cancel_account_migration_relay(handle, pjob, execution_id)
                self.teardown_current(reason="stdin_secret_delivery_rejected")
                raise _PauseAccountJobSignal(
                    "SECRET_DELIVERY_REJECTED",
                    f"受控保密通道拒绝交付凭据或密钥（{cause.reason}），已立即销毁实例并暂停迁移",
                    target_state="paused",
                ) from exc
            # Communication / runtime preemption failure -> tear down instance and let caller reconcile & retry!
            self.preemption_count += 1
            ok_del, err_del = self.teardown_current(reason="migration_relay_comm_lost")
            if not ok_del:
                raise _PauseAccountJobSignal(
                    "COLAB_INSTANCE_DESTROY_UNCONFIRMED",
                    f"Colab CPU 实例失联后销毁结果未确认（{err_del}），已记录待对账并暂停",
                    target_state="paused",
                ) from exc
            raise _ColabPreemptedRetryable(f"Colab CPU 实例连接中断或被回收：{exc}") from exc

    def cleanup_remote_execution_best_effort(self, execution_id: str | None) -> None:
        if not execution_id or self.current_instance is None or self.current_lease is None or self._executor is None:
            return
        if self._is_current_stopping():
            return
        lease = self.current_lease
        pjob = _pseudo_migration_cpu_job(
            self.owner_id,
            instance_id=str(self.current_instance["id"]),
            account_id=self.colab_account_id,
            migration_job_id=self.job_id,
            lease_epoch=self.lease_epoch,
            owner_job_id=str(lease.get("owner_job_id") or ""),
        )
        with contextlib.suppress(Exception):
            self._executor.cleanup_account_migration_relay(lease["handle"], pjob, execution_id)


# ---------------------------------------------------------------------------
# Zero-Disk Streaming Decryption & Verification Helper on VPS (§6.2 rule 5, T11)
# ---------------------------------------------------------------------------


class _DriveHttpByteStream(io.RawIOBase):
    """Streaming adapter turning a Drive ``alt=media`` httpx stream into a ``BinaryIO`` reader
    while simultaneously computing container byte length, SHA-256, and MD5 in bounded 64 KiB RAM.
    """

    def __init__(self, byte_iter: Iterable[bytes]) -> None:
        self._iter = iter(byte_iter)
        self._buf = bytearray()
        self._eof = False
        self.bytes_read = 0
        self.sha256 = hashlib.sha256()
        self.md5 = hashlib.md5(usedforsecurity=False)

    def readable(self) -> bool:
        return True

    def readinto(self, b: bytearray | memoryview) -> int:  # type: ignore[override]
        target_len = len(b)
        if target_len == 0:
            return 0
        while len(self._buf) < target_len and not self._eof:
            try:
                chunk = next(self._iter)
            except StopIteration:
                self._eof = True
                break
            if not chunk:
                continue
            self.bytes_read += len(chunk)
            self.sha256.update(chunk)
            self.md5.update(chunk)
            self._buf.extend(chunk)
        take = min(target_len, len(self._buf))
        if take == 0:
            return 0
        b[:take] = self._buf[:take]
        del self._buf[:take]
        return take


def stream_decrypt_verify_drive_container(
    storage: DriveStorage,
    file_id: str,
    keyring: Mapping[bytes | str, bytes],
    *,
    expected_container_size: int | None,
    metrics: Any,
    chunk_size: int = 64 * 1024,
) -> tuple[drive_crypto.OpenedContainer, int, str, str]:
    """Stream-download a ``.cgsenc`` v1 container from Drive and verify every AEAD chunk in memory
    without writing a single byte to VPS local disk (§1.3 rule 5, §6.2 rule 5, T11).

    Returns ``(opened_container, container_size, container_sha256, container_md5)``.
    """
    from urllib.parse import quote as _url_quote

    from .drive_account_migration_staging import _ItemTransferFailure, _PauseAccountJobSignal

    url = f"{storage.base_url}/files/{_url_quote(file_id, safe='')}"
    token = storage._access_token()
    headers = {"Authorization": f"Bearer {token}", "Accept-Encoding": "identity"}
    recovered = False
    max_tries = max(1, int(storage.max_retries))

    for try_idx in range(max_tries):
        if try_idx > 0:
            metrics.retry_count += 1
        with storage.client.stream("GET", url, params={"alt": "media"}, headers=headers) as resp:
            if resp.status_code == 401 and not recovered:
                recovered = True
                token = storage._access_token(failed_token=token)
                headers["Authorization"] = f"Bearer {token}"
                continue
            if resp.status_code in {401, 403}:
                raise _PauseAccountJobSignal(
                    "DRIVE_ACCOUNT_REAUTH_REQUIRED",
                    f"物理 Drive 凭据在流式复核期间失效（HTTP {resp.status_code}）",
                    target_state="paused",
                )
            if resp.status_code in {429, 500, 502, 503, 504} and try_idx + 1 < max_tries:
                storage.sleeper(min(2**try_idx, 4))
                continue
            if resp.status_code < 200 or resp.status_code >= 300:
                raise _ItemTransferFailure(
                    f"READBACK_HTTP_{resp.status_code}",
                    f"独立流式回读校验失败（HTTP {resp.status_code}）",
                )

            raw_reader = _DriveHttpByteStream(resp.iter_bytes(chunk_size=chunk_size))
            buffered = io.BufferedReader(raw_reader, buffer_size=chunk_size)
            try:
                opened = drive_crypto.open_stream_header(
                    buffered,
                    keyring,
                    total_file_size=expected_container_size,
                )
                for _plain_chunk in drive_crypto.iter_decrypt_chunks(buffered, opened):
                    pass
            except drive_crypto.MissingKeyError as exc:
                metrics.readback_bytes += raw_reader.bytes_read
                raise _ItemTransferFailure(
                    "MISSING_KEY",
                    f"独立复核缺少解密密钥（{exc.key_id_hex}）",
                ) from exc
            except drive_crypto.DriveCryptoError as exc:
                metrics.readback_bytes += raw_reader.bytes_read
                raise _ItemTransferFailure(
                    "VERIFY_CIPHERTEXT_INTEGRITY_FAILED",
                    f"独立流式回读密文验解未通过：{exc}",
                ) from exc

            metrics.readback_bytes += raw_reader.bytes_read
            if expected_container_size is not None and raw_reader.bytes_read != int(expected_container_size):
                raise _ItemTransferFailure("VERIFY_SIZE_MISMATCH", "独立流式回读字节数与预期大小不符")
            return (
                opened,
                raw_reader.bytes_read,
                raw_reader.sha256.hexdigest(),
                raw_reader.md5.hexdigest(),
            )

    raise _ItemTransferFailure("READBACK_EXHAUSTED", "独立流式回读重试耗尽")
